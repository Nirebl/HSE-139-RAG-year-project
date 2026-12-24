import argparse
import gc
import json
import platform
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from transformers import AutoTokenizer

from src.dl_retrieval.data import ROOT
from .context import citation_audit, messages, pack_context, render_context, token_count, truncate_question
from .data import digest, file_hash, load_inputs, read_json, write_json
from .generation import Generator
from .retrieval import Retriever


CONFIG = Path(__file__).resolve().parents[1] / "config/text_rag.json"


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()] if Path(path).exists() else []


def append_row(path, row):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()


def round_robin(ids, snapshot):
    domains = defaultdict(list)
    for qid in sorted(ids):
        domains[snapshot.questions[qid].domain].append(qid)
    result = []
    for i in range(max(map(len, domains.values()))):
        result.extend(domains[domain][i] for domain in sorted(domains) if i < len(domains[domain]))
    return result


def prepare(config, output, limit=None):
    if (output / "plan.json").exists():
        raise ValueError(f"Run already prepared: {output}. Use a new output directory.")
    retrieval_config, snapshot, manifest, fragments = load_inputs()
    split = config["experiment"]["split"]
    ids = round_robin(manifest["splits"][split], snapshot)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        ids = ids[:limit]
    methods = config["experiment"]["methods"]
    tokenizer = AutoTokenizer.from_pretrained(ROOT / config["generator"]["directory"], local_files_only=True)
    retriever = Retriever(snapshot, retrieval_config, config["retrieval"], dense=bool({"bge", "hybrid"} & set(methods)))
    requests = []
    for index, qid in enumerate(ids, 1):
        question = snapshot.questions[qid]
        rankings, elapsed = retriever.search(question.query, question.domain, methods)
        query, truncated = truncate_question(tokenizer, question.query, config["context"]["question_max_tokens"])
        for method in methods:
            ranking = rankings[method]
            sources = pack_context(ranking, fragments, tokenizer, config["context"], config["retrieval"]["top_pages"])
            request = {
                "question_id": qid, "domain": question.domain, "method": method,
                "question": query, "question_truncated": truncated,
                "sources": sources, "ranked_pages": ranking["pages"],
                "messages": messages(query, sources, no_retrieval=method == "no_retrieval"),
                "context_tokens": token_count(tokenizer, render_context(sources)),
                "retrieval_bundle_seconds": elapsed,
                "seed": (config["generator"]["seed"] + int(digest(qid)[:8], 16)) % (2**32),
            }
            request["request_id"] = digest(request)
            requests.append(request)
        print(f"Prepared {index}/{len(ids)}: {qid}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    requests_path = output / "requests.jsonl"
    with requests_path.open("x", encoding="utf-8") as stream:
        for request in requests:
            stream.write(json.dumps(request, ensure_ascii=False, allow_nan=False) + "\n")
    source_files = sorted(Path(__file__).resolve().parent.glob("*.py"))
    source_files += [ROOT / f"src/dl_retrieval/{name}.py" for name in ("data", "bge", "hybrid", "hybrid_extended")]
    plan = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "config": config,
        "split": split, "question_ids": ids, "request_count": len(requests),
        "snapshot_revision": snapshot.revision, "snapshot_hashes": snapshot.sha256,
        "split_sha256": retrieval_config["baselines"]["manifest_sha256"],
        "retriever": retriever.identity,
        "generator": read_json(ROOT / config["generator"]["directory"] / "download.json"),
        "requests_sha256": file_hash(requests_path),
        "source_hashes": {str(path.relative_to(ROOT)): file_hash(path) for path in source_files},
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: version(name) for name in ("mlx", "mlx-lm", "torch", "transformers", "numpy", "scikit-learn")},
        },
        "notes": [
            "Known domain; fixed historical candidate pool; validation pilot, not an independent test.",
            "The accepted answer and relevance labels are excluded from generator messages.",
            "Hybrid alpha=0.8 is inherited from colleagues' fine-tuned validation experiment; not optimized for frozen BGE.",
        ],
    }
    write_json(output / "plan.json", plan)
    print(f"Prepared {len(requests)} requests in {output}", flush=True)


def generate(output):
    plan = read_json(output / "plan.json")
    for package, expected in plan["environment"]["packages"].items():
        if version(package) != expected:
            raise ValueError(f"Environment changed since preparation: {package}")
    if file_hash(output / "requests.jsonl") != plan["requests_sha256"]:
        raise ValueError("Prepared requests have changed")
    for relative, expected in plan["source_hashes"].items():
        if file_hash(ROOT / relative) != expected:
            raise ValueError(f"Source changed since preparation: {relative}. Prepare a new run.")
    requests = read_rows(output / "requests.jsonl")
    existing = read_rows(output / "answers.jsonl")
    completed = {row["request_id"] for row in existing}
    if len(completed) != len(existing) or not completed <= {row["request_id"] for row in requests}:
        raise ValueError("Unexpected or duplicate saved answers")
    pending = [row for row in requests if row["request_id"] not in completed]
    if not pending:
        print("All answers already saved", flush=True)
        return
    generator = Generator(plan["config"]["generator"])
    if generator.identity != plan["generator"]:
        raise ValueError("Generator changed since preparation")
    for index, request in enumerate(pending, len(completed) + 1):
        result = generator.generate(request["messages"], request["seed"])
        row = {
            "request_id": request["request_id"], "question_id": request["question_id"],
            "domain": request["domain"], "method": request["method"], **result,
            **citation_audit(result["answer"], request["sources"]),
        }
        append_row(output / "answers.jsonl", row)
        print(f"Generated {index}/{len(requests)}: {row['question_id']} {row['method']} ({row['seconds']:.1f}s, {row['finish_reason']})", flush=True)


def ask(config, question, domain, method):
    retrieval_config, snapshot, _, fragments = load_inputs()
    tokenizer = AutoTokenizer.from_pretrained(ROOT / config["generator"]["directory"], local_files_only=True)
    retriever = Retriever(snapshot, retrieval_config, config["retrieval"], dense=method in {"bge", "hybrid"})
    rankings, _ = retriever.search(question, domain, [method])
    sources = pack_context(rankings[method], fragments, tokenizer, config["context"], config["retrieval"]["top_pages"])
    query, truncated = truncate_question(tokenizer, question, config["context"]["question_max_tokens"])
    del retriever
    gc.collect()
    import torch
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    generator = Generator(config["generator"])
    result = generator.generate(messages(query, sources, no_retrieval=method == "no_retrieval"), config["generator"]["seed"])
    print(result["answer"])
    audit = citation_audit(result["answer"], sources)
    if audit["cited_sources"]:
        print("\nИсточники:")
        for source in audit["cited_sources"]:
            print(f"[{source['id']}] {source['url']}")
    if audit["invalid_citations"]:
        print("\nНеизвестные ссылки в ответе: " + ", ".join(audit["invalid_citations"]))
    if truncated:
        print("\nВопрос сокращён до установленного лимита входа.")
    if result["finish_reason"] == "length":
        print("\nОтвет достиг установленного лимита длины.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "generate"):
        command = commands.add_parser(name)
        command.add_argument("--output", type=Path)
        if name == "prepare":
            command.add_argument("--limit", type=int)
    command = commands.add_parser("ask")
    command.add_argument("--domain", required=True, choices=("matplotlib", "blender", "qgis"))
    command.add_argument("--question", required=True)
    command.add_argument("--method", choices=("bm25", "bge", "hybrid", "no_retrieval"), default="hybrid")
    args = parser.parse_args()
    config = read_json(args.config)
    if args.command == "ask":
        ask(config, args.question, args.domain, args.method)
    else:
        output = args.output or Path(__file__).resolve().parents[1] / config["experiment"]["output"]
        if args.command == "prepare":
            prepare(config, output, args.limit)
        else:
            generate(output)


if __name__ == "__main__":
    main()
