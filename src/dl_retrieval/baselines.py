"""Run TF-IDF, BM25 and frozen PyTorch BGE on the frozen validation split."""

import argparse
import hashlib
import json
import platform
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from .bge import frozen_embeddings, load_bge
from .data import CONFIG_PATH, ROOT, Snapshot, load_snapshot
from .evaluation import evaluate
from .metrics import DEFAULT_METRICS, RankingMetric, select_metrics
from .splits import MANIFEST_PATH


RUN_ID = "checkpoint-3-validation-baselines-v1"
OUTPUT = MANIFEST_PATH.with_name("validation-baselines.json")
METHODS = ("TF-IDF", "BM25", "BGE frozen")


def lexical_scores(
    documents: Sequence[str], queries: Sequence[str], settings: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Score queries against one full domain index, using the same lexical tokens."""
    tfidf = TfidfVectorizer(token_pattern=settings["token_pattern"], dtype=np.float64)
    document_vectors = tfidf.fit_transform(documents)
    cosine = (tfidf.transform(queries) @ document_vectors.T).toarray()

    tokenize = tfidf.build_analyzer()
    bm25 = BM25Okapi([tokenize(document) for document in documents], **settings["bm25"])
    # Treat a repeated query term as one term, while keeping document term frequencies.
    okapi = np.stack([bm25.get_scores(sorted(set(tokenize(query)))) for query in queries])
    return cosine, okapi


def validation_ids(path: Path, expected_digest: str, snapshot: Snapshot) -> list[str]:
    """Verify the frozen manifest and expose just its validation ID list for scoring."""
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_digest:
        raise ValueError(f"Unexpected frozen split SHA-256: {path}")
    manifest = json.loads(payload)
    if manifest["snapshot"] != {"revision": snapshot.revision, "sha256": snapshot.sha256}:
        raise ValueError("Frozen split belongs to another data snapshot")
    ids = manifest["splits"]["validation"]
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= snapshot.questions.keys():
        raise ValueError("Invalid validation IDs in frozen split")
    return ids


def _chunk_scores(
    ids: Sequence[str], chunk_ids: Sequence[str], matrix: np.ndarray,
) -> dict[str, dict[str, float]]:
    return {
        question_id: dict(zip(chunk_ids, values.tolist(), strict=True))
        for question_id, values in zip(ids, matrix, strict=True)
    }


def run_baselines(
    snapshot: Snapshot, ids: list[str], settings: dict, device: torch.device,
    *, metrics: Mapping[str, RankingMetric] = DEFAULT_METRICS,
) -> dict:
    """Score and evaluate exactly the same known-domain candidates for every method."""
    bge = settings["bge"]
    tokenizer, model = load_bge(bge, device)
    scores = {method: {} for method in METHODS}
    domain_counts = {}
    timings = {"lexical": 0.0, "bge_encoding_and_cosine": 0.0}
    for domain, chunks in snapshot.chunks.items():
        domain_ids = [qid for qid in ids if snapshot.questions[qid].domain == domain]
        if not domain_ids:
            continue
        queries = [snapshot.questions[qid].query for qid in domain_ids]
        documents = [chunk.text for chunk in chunks]
        chunk_ids = [chunk.id for chunk in chunks]
        domain_counts[domain] = {
            "queries": len(queries),
            "pages": len({chunk.page_id for chunk in chunks}),
            "chunks": len(chunks),
        }
        start = time.perf_counter()
        tfidf, bm25 = lexical_scores(documents, queries, settings)
        timings["lexical"] += time.perf_counter() - start

        start = time.perf_counter()
        passages = frozen_embeddings(model, tokenizer, documents, bge, device, queries=False)
        questions = frozen_embeddings(model, tokenizer, queries, bge, device, queries=True)
        bge_scores = questions @ passages.T
        timings["bge_encoding_and_cosine"] += time.perf_counter() - start
        for method, matrix in zip(METHODS, (tfidf, bm25, bge_scores), strict=True):
            scores[method].update(_chunk_scores(domain_ids, chunk_ids, matrix))
    return {
        "candidate_counts": domain_counts,
        "seconds": {name: round(seconds, 3) for name, seconds in timings.items()},
        "methods": {
            method: asdict(evaluate(snapshot, ids, method_scores, metrics=metrics))
            for method, method_scores in scores.items()
        },
    }


def _source_hashes() -> dict[str, str]:
    directory = Path(__file__).resolve().parent
    names = ("baselines.py", "bge.py", "data.py", "evaluation.py", "metrics.py")
    return {
        (directory / name).relative_to(ROOT).as_posix(): hashlib.sha256(
            (directory / name).read_text(encoding="utf-8").encode()
        ).hexdigest()
        for name in names
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    snapshot = load_snapshot(config)
    settings = config["baselines"]
    ids = validation_ids(MANIFEST_PATH, settings["manifest_sha256"], snapshot)
    selection = config["metric_selection"]
    metrics = select_metrics(selection["primary"], selection["secondary"])
    report = {
        "run_id": RUN_ID,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "command": ["python", "-B", "-m", "src.dl_retrieval.baselines", *sys.argv[1:]],
        "split": "validation",
        "split_seed": config["split"]["seed"],
        "question_ids": ids,
        "data": {"revision": snapshot.revision, "sha256": snapshot.sha256},
        "evaluation": config["evaluation"],
        "metric_selection": selection,
        "settings": settings,
        "source_sha256_lf": _source_hashes(),
        "optimizer_steps": 0,
        "bge_inference": {"dtype": "float32", "pooling": "CLS", "normalization": "L2"},
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {name: version(name) for name in (
                "torch", "transformers", "tokenizers", "safetensors",
                "scikit-learn", "numpy", "scipy", "rank-bm25",
            )},
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cuda": torch.version.cuda if device.type == "cuda" else None,
        },
        **run_baselines(snapshot, ids, settings, device, metrics=metrics),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    for method, result in report["methods"].items():
        print(method, json.dumps(result["metrics"], sort_keys=True))
    print(f"{RUN_ID}: {len(ids)} validation questions, {args.output}")


if __name__ == "__main__":
    main()
