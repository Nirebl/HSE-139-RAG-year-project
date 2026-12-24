import argparse
import concurrent.futures
import csv
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

from code_benchmark_cases import CASES
from code_controls_v2 import controls
from code_extraction_v2 import extract_code

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "scripts/code_benchmark_v2_worker.py"
FINAL = ROOT / "results/final"


def profile(job_dir):
    paths = [Path(sys.prefix), Path(sys.base_prefix), job_dir, WORKER.parent]
    exclusions = ' '.join(f'(require-not (subpath {json.dumps(str(p))}))' for p in paths)
    return f'''(version 1)
(allow default)
(deny network*)
(deny process-fork)
(deny file-write* (require-not (subpath {json.dumps(str(job_dir))})))
(deny file-read-data (require-all (subpath {json.dumps(str(Path.home()))}) {exclusions}))
'''


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def run_job(job, cache):
    if job.get("code") is None:
        return {**job, "status": job["extraction_status"], "execution_pass": None, "task_pass": None}
    with tempfile.TemporaryDirectory(prefix="rag-code-eval-", dir="/private/tmp") as directory:
        folder = Path(directory).resolve()
        shutil.copytree(cache, folder / "mpl")
        write_json(folder / "job.json", job)
        env = {"PATH": "/usr/bin:/bin", "HOME": str(folder), "TMPDIR": str(folder),
               "MPLCONFIGDIR": str(folder / "mpl"), "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}
        command = ["/usr/bin/sandbox-exec", "-p", profile(folder), sys.executable, "-I", "-B", str(WORKER), str(folder / "job.json")]
        started = time.monotonic()
        try:
            process = subprocess.run(command, cwd=folder, env=env, text=True, capture_output=True, timeout=30)
        except subprocess.TimeoutExpired:
            return {**job, "status": "timeout", "execution_pass": False, "task_pass": False, "seconds": time.monotonic() - started}
        marker = "CODE_EVAL_RESULT="
        lines = [line[len(marker):] for line in process.stdout.splitlines() if line.startswith(marker)]
        if process.returncode or len(lines) != 1:
            result = {"status": "harness_error", "returncode": process.returncode,
                      "stdout": process.stdout[-8000:], "stderr": process.stderr[-8000:]}
        else:
            result = json.loads(lines[0])
        return {**job, **result, "seconds": time.monotonic() - started}


def run_batch(jobs, cache, target):
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor, target.open("w") as stream:
        futures = {executor.submit(run_job, job, cache): job for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            if len(results) % 25 == 0:
                print(f"{len(results)}/{len(jobs)} {result.get('model', 'control')} {result['case']} {result.get('method', '')}: {result['status']}", flush=True)
    return results



def jobs(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            answer = json.loads(line)
            number = int(answer["question_id"].split(":")[1])
            yield dict(question_number=number, case=CASES[number]["name"],
                       request_id=answer["request_id"], question_id=answer["question_id"],
                       method=answer["method"], **extract_code(answer["answer"]))


def main():
    parser = argparse.ArgumentParser(description="Run Matplotlib checks in macOS sandbox-exec")
    parser.add_argument("--answers", type=Path, nargs="?", const=FINAL / "answers.jsonl.gz",
                        help="Also evaluate saved answers or a local JSONL file")
    args = parser.parse_args()
    if sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").is_file() or sys.prefix == sys.base_prefix:
        raise SystemExit("Requires macOS, sandbox-exec and a dedicated Python environment.")
    for package in (ROOT / "requirements-code-benchmark.lock").read_text().splitlines():
        name, expected = package.split("==")
        if version(name) != expected:
            raise SystemExit(f"Expected {name}=={expected}")
    with tempfile.TemporaryDirectory(prefix="rag-controls-", dir="/private/tmp") as tmp:
        cache = Path(tmp) / "mpl"
        os.environ["MPLCONFIGDIR"] = str(cache)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.set_title("Cache")
        fig.canvas.draw()
        plt.close("all")
        rows = run_batch(controls(), cache, Path(tmp) / "controls.jsonl")
        bad = [r for r in rows if r.get("task_pass") != r["expected_task_pass"]
               or r.get("execution_pass") != r["expected_execution_pass"]]
        if len(rows) != 130 or bad:
            raise SystemExit(f"Unexpected controls: {len(bad)}. First: {bad[:1]}")
        print("130/130 controls passed")
        if args.answers is None:
            return
        (ROOT / "runs").mkdir(exist_ok=True)
        target = Path(tempfile.mkdtemp(prefix="checks-", dir=ROOT / "runs")) / "results.jsonl"
        batch = list(jobs(args.answers))
        if not batch or len({j["request_id"] for j in batch}) != len(batch):
            raise ValueError("Empty input or duplicate request IDs")
        results = run_batch(batch, cache, target)
        print(target)
        if any(r["status"] == "harness_error" for r in results):
            raise RuntimeError("Worker error, see results")
        if args.answers.resolve() == (FINAL / "answers.jsonl.gz").resolve():
            with (FINAL / "per-answer.csv").open() as stream:
                expected = {r["request_id"]: r["status"] for r in csv.DictReader(stream)}
            actual = {r["request_id"]: r["status"] for r in results}
            if actual != expected:
                raise RuntimeError("Replayed statuses differ from the original run")
            print("All saved statuses reproduced")


if __name__ == "__main__":
    main()
