"""Evaluate frozen hybrid configurations on the held-out test split."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from .data import CONFIG_PATH, ROOT, load_snapshot
from .splits import MANIFEST_PATH
from .baselines import lexical_scores, _chunk_scores
from .bge import frozen_embeddings
from .evaluation import evaluate
from .hybrid import weighted_fusion, reciprocal_rank_fusion, scores_to_ranks
from .hybrid_extended import aggregate_pages
from .hybrid_validation import cached_scores, file_hash, REPORT_DIR, METRICS

# Selected ONLY on validation. Do not change after seeing test results.
PLAN = {
    "chunk_weighted": {"alpha": 0.85},
    "chunk_rrf": {"k": 100},
    "chunk_weighted_rrf": {"alpha": 0.95, "k": 100},
    "page_weighted": {"alpha": 0.80},
    "page_weighted_rrf": {"alpha": 0.90, "k": 40},
}
PRIMARY = "page_weighted"


def weighted_rrf(bm25, bge, alpha, k):
    return (1 - alpha) / (k + scores_to_ranks(bm25)) + alpha / (k + scores_to_ranks(bge))


def fuse(bm25, bge, inverse, n_pages):
    """Return chunk-shaped matrices, including broadcast page scores."""
    pb = aggregate_pages(bm25, inverse, n_pages)
    pdense = aggregate_pages(bge, inverse, n_pages)
    return {
        "BGE": bge,
        "chunk_weighted": weighted_fusion(bm25, bge, **PLAN["chunk_weighted"]),
        "chunk_rrf": reciprocal_rank_fusion(bm25, bge, **PLAN["chunk_rrf"]),
        "chunk_weighted_rrf": weighted_rrf(bm25, bge, **PLAN["chunk_weighted_rrf"]),
        "page_weighted": weighted_fusion(pb, pdense, **PLAN["page_weighted"])[:, inverse],
        "page_weighted_rrf": weighted_rrf(pb, pdense, **PLAN["page_weighted_rrf"])[:, inverse],
    }


def main():
    config = json.loads(CONFIG_PATH.read_text())
    settings = config["baselines"]
    bge = {**settings["bge"], "batch_size": 16}
    snapshot = load_snapshot(config)
    if file_hash(MANIFEST_PATH) != settings["manifest_sha256"]:
        raise ValueError("Split checksum mismatch")
    manifest = json.loads(MANIFEST_PATH.read_text())
    if manifest["snapshot"] != {"revision": snapshot.revision, "sha256": snapshot.sha256}:
        raise ValueError("Split belongs to another snapshot")
    ids = manifest["splits"]["test"]
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= snapshot.questions.keys():
        raise ValueError("Invalid test IDs")
    if set(ids) & (set(manifest["splits"]["train"]) | set(manifest["splits"]["validation"])):
        raise ValueError("Split overlap")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    frozen_dir = ROOT / bge["local_directory"]
    for name, digest in bge["sha256"].items():
        if file_hash(frozen_dir / name) != digest:
            raise ValueError(f"Checksum mismatch: {name}")
    tokenizer = AutoTokenizer.from_pretrained(frozen_dir, local_files_only=True)
    models = {"frozen": frozen_dir}
    for seed in config["training"]["seeds"]:
        report = json.loads(MANIFEST_PATH.with_name(f"bge-full-seed{seed}-v1.json").read_text())
        checkpoint = report["checkpoint"]
        directory = ROOT / checkpoint["directory"]
        if file_hash(directory / "model.safetensors") != checkpoint["weights_sha256"]:
            raise ValueError(f"Checksum mismatch: seed {seed}")
        models[f"seed{seed}"] = directory

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    plan_path = REPORT_DIR / "test-plan.json"
    plan = {
        "split": "test", "primary_method": PRIMARY, "primary_metric": "MRR@10",
        "configurations": PLAN, "split_sha256": settings["manifest_sha256"],
        "models": {name: file_hash(path / "model.safetensors") for name, path in models.items()},
        "validation_sha256": {name: file_hash(REPORT_DIR / name) for name in (
            "validation-mean.csv", "rrf-validation-mean.csv", "extended-validation-best.csv")},
    }
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != plan:
            raise ValueError("Existing test plan differs; do not retune on test")
    else:
        plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Device: {device}; test questions: {len(ids)}", flush=True)

    domains = {}
    lexical = {"TF-IDF": {}, "BM25": {}}
    for domain, chunks in snapshot.chunks.items():
        qids = [qid for qid in ids if snapshot.questions[qid].domain == domain]
        if not qids:
            continue
        queries = [snapshot.questions[qid].query for qid in qids]
        documents = [chunk.text for chunk in chunks]
        chunk_ids = [chunk.id for chunk in chunks]
        tfidf, bm25 = lexical_scores(documents, queries, settings)
        lexical["TF-IDF"].update(_chunk_scores(qids, chunk_ids, tfidf))
        lexical["BM25"].update(_chunk_scores(qids, chunk_ids, bm25))
        pages, inverse = np.unique([chunk.page_id for chunk in chunks], return_inverse=True)
        domains[domain] = (qids, queries, documents, chunk_ids, bm25, inverse, len(pages))

    rows, query_rows = [], []

    def record(model_name, method, scores):
        result = evaluate(snapshot, ids, scores)
        rows.append({"model": model_name, "method": method, **result.metrics})
        for qid, metrics in result.metrics_by_question.items():
            query_rows.append({"model": model_name, "method": method, "question_id": qid,
                               "domain": snapshot.questions[qid].domain, **metrics})

    for method, scores in lexical.items():
        record("lexical", method, scores)

    for name, directory in models.items():
        print(f"\n===== {name} =====", flush=True)
        model = None
        combined = {}
        for domain, (qids, queries, documents, chunk_ids, bm25, inverse, n_pages) in domains.items():
            def compute():
                nonlocal model
                if model is None:
                    model = AutoModel.from_pretrained(
                        directory, local_files_only=True, use_safetensors=True,
                        add_pooling_layer=False, dtype=torch.float32,
                    ).to(device)
                passages = frozen_embeddings(model, tokenizer, documents, bge, device, queries=False)
                questions = frozen_embeddings(model, tokenizer, queries, bge, device, queries=True)
                return questions @ passages.T

            dense = cached_scores(
                f"test-{name}-{domain}",
                {"split": "test", "revision": snapshot.revision, "data": snapshot.sha256,
                 "manifest": settings["manifest_sha256"], "questions": qids, "chunks": chunk_ids,
                 "weights": plan["models"][name], "model_config": file_hash(directory / "config.json"),
                 "bge": bge, "device": str(device), "torch": str(torch.__version__),
                 "numpy": np.__version__, "encoder": file_hash(Path(__file__).with_name("bge.py"))},
                (len(qids), len(chunk_ids)), compute,
            )
            # Frozen BGE is a baseline; hybrid parameters were selected across fine-tuned seeds.
            matrices = {"BGE": dense} if name == "frozen" else fuse(bm25, dense, inverse, n_pages)
            for method, matrix in matrices.items():
                combined.setdefault(method, {}).update(_chunk_scores(qids, chunk_ids, matrix))
        del model
        if device.type == "mps":
            torch.mps.empty_cache()
        for method, scores in combined.items():
            record(name, method, scores)

    df = pd.DataFrame(rows)
    df.to_csv(REPORT_DIR / "test-per-model.csv", index=False)
    pd.DataFrame(query_rows).to_csv(REPORT_DIR / "test-per-question.csv", index=False)
    trained = df[df["model"].str.startswith("seed")]
    mean = trained.groupby("method")[METRICS].mean()
    std = trained.groupby("method")[METRICS].std()
    std.to_csv(REPORT_DIR / "test-std.csv")
    comparison = pd.concat([
        df[df["model"] == "lexical"].set_index("method")[METRICS],
        df[df["model"] == "frozen"].set_index("method")[METRICS].rename(index={"BGE": "Frozen BGE"}),
        mean.rename(index={"BGE": "Fine-tuned BGE (mean)"}),
    ])
    comparison["MRR improvement (%)"] = (comparison["MRR@10"] / mean.loc["BGE", "MRR@10"] - 1) * 100
    comparison.to_csv(REPORT_DIR / "test-comparison.csv")
    print("\n===== FINAL TEST COMPARISON =====")
    print(comparison.to_string(float_format="%.4f"))
    print(f"\nPreselected primary method: {PRIMARY}")
    print(f"Results saved to: {REPORT_DIR}")


if __name__ == "__main__":
    main()
