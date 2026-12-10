"""Freeze the final model set, then run one held-out retrieval comparison."""

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import mean, stdev

import torch
from transformers import AutoModel, AutoTokenizer

from .baselines import METHODS, _source_hashes, run_baselines
from .data import CONFIG_PATH, ROOT, Snapshot, load_snapshot
from .learning_curve import _read_report, _write_json
from .metrics import select_metrics
from .splits import MANIFEST_PATH
from .training import _read_manifest, evaluate_bge


PLAN_PATH = MANIFEST_PATH.with_name("final-evaluation-plan.json")
RESULT_PATH = PLAN_PATH.with_name("test-final.json")
FROZEN = "BGE frozen"
CATEGORIES = {
    (True, True): "both_hit",
    (True, False): "trained_only",
    (False, True): "frozen_only",
    (False, False): "both_miss",
}


def _file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def model_name(seed: int) -> str:
    return f"BGE seed {seed}"


def build_plan(config: dict, split: dict) -> dict:
    """Bind the final model list to the already saved validation runs and local weights."""
    baseline = config["baselines"]
    report, digest = _read_report(MANIFEST_PATH.with_name("validation-baselines.json"))
    if report["data"] != split["snapshot"] or report["question_ids"] != split["splits"]["validation"]:
        raise ValueError("The baseline validation report belongs to another data split")
    if report["settings"] != baseline or tuple(report["methods"]) != METHODS:
        raise ValueError("The frozen baseline settings differ from the recorded validation run")
    models = {
        method: {"validation_report": "validation-baselines.json", "validation_report_sha256_lf": digest}
        for method in METHODS
    }
    for seed in config["training"]["seeds"]:
        name = f"bge-full-seed{seed}-v1.json"
        report, digest = _read_report(MANIFEST_PATH.with_name(name))
        checkpoint = report["checkpoint"]
        if (
            report["seed"] != seed or report["condition"] != "full"
            or report["data"] != split["snapshot"] or report["split_sha256"] != baseline["manifest_sha256"]
            or report["bge"] != baseline["bge"] or report["metric_selection"] != config["metric_selection"]
            or list(report["validation"]["queries"]) != split["splits"]["validation"]
        ):
            raise ValueError(f"{name} is incompatible with the frozen protocol")
        if _file_sha256(ROOT / checkpoint["directory"] / "model.safetensors") != checkpoint["weights_sha256"]:
            raise ValueError(f"Local weights differ for {name}")
        models[model_name(seed)] = {
            "validation_report": name, "validation_report_sha256_lf": digest,
            "seed": seed, "checkpoint": checkpoint,
        }
    settings = config["final_evaluation"]
    return {
        "split": "test", "split_sha256": baseline["manifest_sha256"], "data": split["snapshot"],
        "question_count": split["summary"]["test"]["questions"], "models": models,
        "metric_selection": config["metric_selection"], "baseline_settings": baseline,
        "condition_selection": "three required baselines and three main seeds; subsets and augmentation stay on validation",
        "error_sample": {
            "trained": model_name(settings["analysis_seed"]), "frozen": FROZEN,
            "seed": settings["analysis_seed"], "examples_per_domain": settings["examples_per_domain"],
            "order": "one per hit pattern at top 10 per domain, then fill by SHA-256(seed:question_id)",
        },
    }


def select_error_cases(snapshot: Snapshot, ids: list[str], methods: dict, policy: dict) -> list[dict]:
    """Select cases by a fixed, outcome-stratified rule without looking at question text."""
    trained = methods[policy["trained"]]["queries"]
    frozen = methods[policy["frozen"]]["queries"]
    limit = policy["examples_per_domain"]
    cases = []
    for domain in sorted(snapshot.chunks):
        order = sorted(
            (qid for qid in ids if snapshot.questions[qid].domain == domain),
            key=lambda qid: hashlib.sha256(f"{policy['seed']}:{qid}".encode()).digest(),
        )
        categories = {
            qid: CATEGORIES[
                trained[qid]["first_relevant_rank_at_10"] is not None,
                frozen[qid]["first_relevant_rank_at_10"] is not None,
            ] for qid in order
        }
        selected = {}
        for qid in order:
            selected.setdefault(categories[qid], qid)
        shortlist = [selected[category] for category in CATEGORIES.values() if category in selected][:limit]
        shortlist.extend([qid for qid in order if qid not in shortlist][:limit - len(shortlist)])
        for qid in shortlist:
            cases.append({
                "question_id": qid, "domain": domain, "category": categories[qid],
                "targets": snapshot.questions[qid].targets,
                "trained_top3": trained[qid]["top_pages"][:3],
                "trained_rank_at_10": trained[qid]["first_relevant_rank_at_10"],
                "frozen_top3": frozen[qid]["top_pages"][:3],
                "frozen_rank_at_10": frozen[qid]["first_relevant_rank_at_10"],
            })
    return cases


def run_final(snapshot: Snapshot, split: dict, plan: dict, device: torch.device) -> dict:
    """Evaluate the predeclared methods on the same held-out queries and candidate pages."""
    ids = split["splits"]["test"]
    settings = plan["baseline_settings"]
    selection = plan["metric_selection"]
    metrics = select_metrics(selection["primary"], selection["secondary"])
    start = time.perf_counter()
    baseline = run_baselines(snapshot, ids, settings, device, metrics=metrics)
    methods = baseline["methods"]
    timings = {"baselines_total": round(time.perf_counter() - start, 3), **baseline["seconds"]}
    tokenizer = AutoTokenizer.from_pretrained(ROOT / settings["bge"]["local_directory"], local_files_only=True)
    for name, spec in plan["models"].items():
        if "checkpoint" not in spec:
            continue
        print(f"Evaluating {name}", flush=True)
        start = time.perf_counter()
        model = AutoModel.from_pretrained(
            ROOT / spec["checkpoint"]["directory"], local_files_only=True,
            use_safetensors=True, add_pooling_layer=False, dtype=torch.float32,
        ).to(device)
        methods[name] = evaluate_bge(model, tokenizer, snapshot, ids, settings["bge"], device, selection)
        timings[name] = round(time.perf_counter() - start, 3)
        del model
    if tuple(methods) != tuple(plan["models"]):
        raise ValueError("The evaluation methods differ from the frozen plan")
    for outcome in methods.values():
        if list(outcome["queries"]) != ids:
            raise ValueError("Some methods have different test queries")
    trained = [methods[name]["metrics"] for name, spec in plan["models"].items() if "seed" in spec]
    statistics = {}
    for metric in metrics:
        values = [row[metric] for row in trained]
        statistics[metric] = {"mean": mean(values), "std": stdev(values)}
    return {
        "question_ids": ids, "candidate_counts": baseline["candidate_counts"], "seconds": timings,
        "methods": methods, "seed_statistics": statistics, "std_ddof": 1,
        "error_sample": select_error_cases(snapshot, ids, methods, plan["error_sample"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if RESULT_PATH.exists() or (args.action == "freeze" and PLAN_PATH.exists()):
        parser.error("The final artifacts are already present")
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    snapshot = load_snapshot(config)
    split = _read_manifest(MANIFEST_PATH, config["baselines"]["manifest_sha256"], snapshot)
    expected = build_plan(config, split)
    if args.action == "freeze":
        _write_json(PLAN_PATH, {"frozen_utc": datetime.now(timezone.utc).isoformat(), **expected})
        print("Frozen:", ", ".join(expected["models"]))
        return
    plan, plan_digest = _read_report(PLAN_PATH)
    if {key: value for key, value in plan.items() if key != "frozen_utc"} != expected:
        parser.error("The current inputs differ from the final evaluation plan")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    sources = _source_hashes()
    for name in ("final_evaluation.py", "training.py"):
        source = Path(__file__).with_name(name)
        sources[source.relative_to(ROOT).as_posix()] = hashlib.sha256(
            source.read_text(encoding="utf-8").encode()
        ).hexdigest()
    result = {
        "run_id": "checkpoint-3-final-test-v1", "started_utc": datetime.now(timezone.utc).isoformat(),
        "command": ["python", "-B", "-m", "src.dl_retrieval.final_evaluation", "evaluate", "--device", args.device],
        "plan_sha256_lf": plan_digest, "split": "test", "split_sha256": plan["split_sha256"],
        "data": plan["data"], "metric_selection": plan["metric_selection"], "source_sha256_lf": sources,
        "environment": {
            "python": platform.python_version(), "device": str(device), "platform": platform.platform(),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cuda": torch.version.cuda if device.type == "cuda" else None,
            "packages": {name: version(name) for name in ("torch", "transformers", "scikit-learn", "numpy")},
        },
        **run_final(snapshot, split, plan, device),
    }
    _write_json(RESULT_PATH, result)
    for name, method in result["methods"].items():
        print(name, json.dumps(method["metrics"]), flush=True)


if __name__ == "__main__":
    main()
