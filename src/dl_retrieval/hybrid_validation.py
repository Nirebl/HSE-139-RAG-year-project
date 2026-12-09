import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from transformers import AutoModel, AutoTokenizer

from .data import CONFIG_PATH, ROOT, load_snapshot
from .splits import MANIFEST_PATH
from .baselines import lexical_scores, validation_ids, _chunk_scores
from .bge import frozen_embeddings
from .evaluation import evaluate
from .hybrid import weighted_fusion, reciprocal_rank_fusion
from .hybrid_extended import extended_grid, save_extended


CACHE_DIR = ROOT / "data/cache/hybrid"
REPORT_DIR = MANIFEST_PATH.parent / "hybrid"

METRICS = [
    "MRR@10",
    "Hit@5",
    "Recall@5",
    "Recall@10",
]

ALPHAS = np.linspace(0, 1, 21).round(2).tolist()
K_VALUES = [1, 5, 10, 20, 40, 60, 100]


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cache_key(metadata):
    payload = json.dumps(metadata, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def cached_scores(name, metadata, shape, compute):
    """Load cached scores or calculate and save them."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    key = cache_key(metadata)
    path = CACHE_DIR / f"{name}-{key}.npy"

    if path.exists():
        scores = np.load(path, allow_pickle=False)

        if scores.shape == shape and np.isfinite(scores).all():
            print(f"Cache HIT: {name}", flush=True)
            return scores

    print(f"Cache MISS: {name}", flush=True)

    scores = compute()

    if scores.shape != shape or not np.isfinite(scores).all():
        raise ValueError(f"Invalid scores: {name}")

    np.save(path, scores)

    return scores


def evaluate_fusion(snapshot, ids, domains, dense_scores, fusion):
    """Evaluate a fusion method across all domains."""
    scores_by_question = {}

    for domain, data in domains.items():
        scores = fusion(
            data["bm25"],
            dense_scores[domain],
        )

        scores_by_question.update(
            _chunk_scores(
                data["ids"],
                data["chunk_ids"],
                scores,
            )
        )

    evaluation = evaluate(
        snapshot,
        ids,
        scores_by_question,
    )

    return evaluation.metrics


def save_results(df, name, parameter):
    """Save grid search results and select best parameters."""
    df.to_csv(
        REPORT_DIR / f"{name}-grid.csv",
        index=False,
    )

    # Best configuration for each checkpoint.
    best = df.loc[
        df.groupby("model")["MRR@10"].idxmax()
    ].copy()

    best.to_csv(
        REPORT_DIR / f"{name}-best.csv",
        index=False,
    )

    print(f"\n===== {name}: best configurations =====")
    print(best.to_string(
        index=False,
        float_format="%.4f",
    ))

    # Mean and standard deviation across fine-tuned seeds.
    fine_tuned = df[df["model"] != "frozen"]

    mean = (
        fine_tuned
        .groupby(parameter)[METRICS]
        .mean()
        .reset_index()
    )

    std = (
        fine_tuned
        .groupby(parameter)[METRICS]
        .std()
        .reset_index()
    )

    mean.to_csv(
        REPORT_DIR / f"{name}-mean.csv",
        index=False,
    )

    std.to_csv(
        REPORT_DIR / f"{name}-std.csv",
        index=False,
    )

    print(f"\n===== {name}: mean across seeds =====")
    print(mean.to_string(
        index=False,
        float_format="%.4f",
    ))

    # Select one common parameter across all seeds.
    best_common = mean.loc[mean["MRR@10"].idxmax()]

    print(f"\nBest common {parameter}:")
    print(best_common.to_string(float_format="%.4f"))

    return best_common


def main():
    config = json.loads(CONFIG_PATH.read_text())
    settings = config["baselines"]
    bge = {**settings["bge"], "batch_size": 16}

    snapshot = load_snapshot(config)

    ids = validation_ids(
        MANIFEST_PATH,
        settings["manifest_sha256"],
        snapshot,
    )

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    print("Device:", device)
    print("Validation questions:", len(ids))

    # Load and verify the shared tokenizer.
    frozen_dir = ROOT / bge["local_directory"]

    for name, expected in bge["sha256"].items():
        if file_hash(frozen_dir / name) != expected:
            raise ValueError(f"Checksum mismatch: {name}")

    tokenizer = AutoTokenizer.from_pretrained(
        frozen_dir,
        local_files_only=True,
    )

    # Register all BGE checkpoints.
    models = {
        "frozen": (
            frozen_dir,
            bge["sha256"]["model.safetensors"],
        )
    }

    for seed in config["training"]["seeds"]:
        report_path = MANIFEST_PATH.with_name(
            f"bge-full-seed{seed}-v1.json"
        )

        report = json.loads(report_path.read_text())
        checkpoint = report["checkpoint"]

        directory = ROOT / checkpoint["directory"]

        digest = file_hash(
            directory / "model.safetensors"
        )

        if digest != checkpoint["weights_sha256"]:
            raise ValueError(
                f"Checksum mismatch: seed {seed}"
            )

        models[f"seed{seed}"] = (directory, digest)

    # Metadata used to validate cached scores.
    common = {
        "revision": snapshot.revision,
        "data_sha256": snapshot.sha256,
        "manifest_sha256": settings["manifest_sha256"],
        "numpy": np.__version__,
        "sources": {
            name: file_hash(
                Path(__file__).with_name(name)
            )
            for name in (
                "data.py",
                "baselines.py",
                "bge.py",
            )
        },
    }

    # Prepare lexical retrieval scores.
    domains = {}

    for domain, chunks in snapshot.chunks.items():
        domain_ids = [
            qid for qid in ids
            if snapshot.questions[qid].domain == domain
        ]

        if not domain_ids:
            continue

        queries = [
            snapshot.questions[qid].query
            for qid in domain_ids
        ]

        documents = [chunk.text for chunk in chunks]
        chunk_ids = [chunk.id for chunk in chunks]

        shape = (len(queries), len(documents))

        metadata = {
            **common,
            "domain": domain,
            "question_ids": domain_ids,
            "chunk_ids": chunk_ids,
        }

        bm25_scores = cached_scores(
            f"bm25-{domain}",
            {
                **metadata,
                "bm25": settings["bm25"],
                "token_pattern": settings["token_pattern"],
            },
            shape,
            lambda: lexical_scores(
                documents,
                queries,
                settings,
            )[1],
        )

        domains[domain] = {
            "ids": domain_ids,
            "queries": queries,
            "documents": documents,
            "chunk_ids": chunk_ids,
            "shape": shape,
            "metadata": metadata,
            "bm25": bm25_scores,
        }

    weighted_summary = []
    rrf_summary = []
    extended_summary = []

    # Evaluate each BGE checkpoint independently.
    for model_name, (directory, digest) in models.items():
        print(f"\n===== {model_name} =====", flush=True)

        model = None
        dense_scores = {}

        def compute_dense(data):
            nonlocal model

            # Only load BGE if cached scores are missing.
            if model is None:
                model = AutoModel.from_pretrained(
                    directory,
                    local_files_only=True,
                    use_safetensors=True,
                    add_pooling_layer=False,
                    dtype=torch.float32,
                ).to(device)

            passages = frozen_embeddings(
                model,
                tokenizer,
                data["documents"],
                bge,
                device,
                queries=False,
            )

            questions = frozen_embeddings(
                model,
                tokenizer,
                data["queries"],
                bge,
                device,
                queries=True,
            )

            return questions @ passages.T

        # Load or calculate dense retrieval scores.
        for domain, data in domains.items():
            dense_scores[domain] = cached_scores(
                f"{model_name}-{domain}",
                {
                    **data["metadata"],
                    "weights_sha256": digest,
                    "model_config": file_hash(
                        directory / "config.json"
                    ),
                    "bge": bge,
                    "device": str(device),
                    "torch": str(torch.__version__),
                },
                data["shape"],
                lambda: compute_dense(data),
            )

        del model

        if device.type == "mps":
            torch.mps.empty_cache()

        # Experiment 1: Weighted Score Fusion.
        print("\nWeighted Fusion grid search...", flush=True)

        for alpha in ALPHAS:
            metrics = evaluate_fusion(
                snapshot,
                ids,
                domains,
                dense_scores,
                lambda bm25, dense: weighted_fusion(
                    bm25,
                    dense,
                    alpha=alpha,
                ),
            )

            weighted_summary.append({
                "model": model_name,
                "alpha": alpha,
                **metrics,
            })

        # Experiment 2: Reciprocal Rank Fusion.
        print("\nRRF grid search...", flush=True)

        for k in K_VALUES:
            metrics = evaluate_fusion(
                snapshot,
                ids,
                domains,
                dense_scores,
                lambda bm25, dense: reciprocal_rank_fusion(
                    bm25,
                    dense,
                    k=k,
                ),
            )

            rrf_summary.append({
                "model": model_name,
                "k": k,
                **metrics,
            })
        extended_summary.extend(
            extended_grid(
                snapshot,
                ids,
                domains,
                dense_scores,
                model_name,
            )
        )
        print(f"Finished: {model_name}", flush=True)

    # Save experimental results.
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    weighted_df = pd.DataFrame(weighted_summary)
    rrf_df = pd.DataFrame(rrf_summary)

    best_weighted = save_results(
        weighted_df,
        name="validation",
        parameter="alpha",
    )

    best_rrf = save_results(
        rrf_df,
        name="rrf-validation",
        parameter="k",
    )

    # Calculate original baselines.
    bm25_baseline = weighted_df[
        (weighted_df["model"] == "frozen")
        & (weighted_df["alpha"] == 0.0)
    ].iloc[0]

    frozen_baseline = weighted_df[
        (weighted_df["model"] == "frozen")
        & (weighted_df["alpha"] == 1.0)
    ].iloc[0]

    fine_tuned_baseline = weighted_df[
        (weighted_df["model"] != "frozen")
        & (weighted_df["alpha"] == 1.0)
    ][METRICS].mean()

    # Compare retrieval methods.
    comparison = pd.DataFrame([
        {
            "method": "BM25",
            **bm25_baseline[METRICS].to_dict(),
        },
        {
            "method": "Frozen BGE",
            **frozen_baseline[METRICS].to_dict(),
        },
        {
            "method": "Fine-tuned BGE (mean)",
            **fine_tuned_baseline.to_dict(),
        },
        {
            "method": (
                f"Weighted Fusion "
                f"(alpha={best_weighted['alpha']:.2f})"
            ),
            **best_weighted[METRICS].to_dict(),
        },
        {
            "method": (
                f"RRF (k={int(best_rrf['k'])})"
            ),
            **best_rrf[METRICS].to_dict(),
        },
    ])

    baseline_mrr = fine_tuned_baseline["MRR@10"]

    comparison["MRR improvement (%)"] = (
        (comparison["MRR@10"] / baseline_mrr - 1) * 100
    )

    comparison.to_csv(
        REPORT_DIR / "validation-comparison.csv",
        index=False,
    )

    print("\n===== FINAL VALIDATION COMPARISON =====")
    print(comparison.to_string(
        index=False,
        float_format="%.4f",
    ))

    print(f"\nResults saved to: {REPORT_DIR}")
    save_extended(extended_summary, REPORT_DIR)


if __name__ == "__main__":
    main()
