from itertools import product

import numpy as np
import pandas as pd

from .hybrid import weighted_fusion, scores_to_ranks
from .baselines import _chunk_scores
from .evaluation import evaluate


ALPHAS = np.linspace(0, 1, 21).round(2).tolist()

RRF_ALPHAS = [0.5, 0.65, 0.75, 0.85, 0.9, 0.95, 1.0]
K_VALUES = [1, 5, 10, 20, 40, 60, 100]

METRICS = ["MRR@10", "Hit@5", "Recall@5", "Recall@10"]


def aggregate_pages(scores, inverse, n_pages):
    """Aggregate chunk scores to page scores using max."""
    result = np.full(
        (scores.shape[0], n_pages),
        -np.inf,
        dtype=float,
    )

    np.maximum.at(result.T, inverse, scores.T)

    return result


def extended_grid(
    snapshot,
    ids,
    domains,
    dense_scores,
    model_name,
):
    prepared = {}

    # Prepare chunk-level and page-level scores.
    for domain, data in domains.items():
        bm25 = data["bm25"]
        bge = dense_scores[domain]

        page_ids = [
            chunk.page_id
            for chunk in snapshot.chunks[domain]
        ]

        pages, inverse = np.unique(
            page_ids,
            return_inverse=True,
        )

        page_bm25 = aggregate_pages(
            bm25, inverse, len(pages)
        )

        page_bge = aggregate_pages(
            bge, inverse, len(pages)
        )

        prepared[domain] = {
            "inverse": inverse,
            "page_bm25": page_bm25,
            "page_bge": page_bge,
            "chunk_bm25_ranks": scores_to_ranks(bm25),
            "chunk_bge_ranks": scores_to_ranks(bge),
            "page_bm25_ranks": scores_to_ranks(page_bm25),
            "page_bge_ranks": scores_to_ranks(page_bge),
        }

    # Define experiment configurations.
    configurations = [
        ("page_weighted", alpha, None)
        for alpha in ALPHAS
    ]

    configurations += [
        (method, alpha, k)
        for method, alpha, k in product(
            ["chunk_weighted_rrf", "page_weighted_rrf"],
            RRF_ALPHAS,
            K_VALUES,
        )
    ]

    summary = []

    for method, alpha, k in configurations:
        scores_by_question = {}

        for domain, data in domains.items():
            p = prepared[domain]

            if method == "page_weighted":
                scores = weighted_fusion(
                    p["page_bm25"],
                    p["page_bge"],
                    alpha=alpha,
                )

            elif method == "chunk_weighted_rrf":
                scores = (
                    (1 - alpha)
                    / (k + p["chunk_bm25_ranks"])
                    + alpha
                    / (k + p["chunk_bge_ranks"])
                )

            elif method == "page_weighted_rrf":
                scores = (
                    (1 - alpha)
                    / (k + p["page_bm25_ranks"])
                    + alpha
                    / (k + p["page_bge_ranks"])
                )

            # Map page scores back to chunks to reuse
            # the original evaluation pipeline.
            if method.startswith("page_"):
                scores = scores[:, p["inverse"]]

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

        summary.append({
            "model": model_name,
            "method": method,
            "alpha": alpha,
            "k": k,
            **evaluation.metrics,
        })

    print(f"Extended experiments ready: {model_name}")

    return summary


def save_extended(summary, report_dir):
    report_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(summary)

    df.to_csv(
        report_dir / "extended-validation-grid.csv",
        index=False,
    )

    # Select common parameters across fine-tuned seeds.
    fine_tuned = df[df["model"] != "frozen"]

    mean = (
        fine_tuned
        .groupby(
            ["method", "alpha", "k"],
            dropna=False,
        )[METRICS]
        .mean()
        .reset_index()
    )

    mean.to_csv(
        report_dir / "extended-validation-mean.csv",
        index=False,
    )

    best = mean.loc[
        mean.groupby("method")["MRR@10"].idxmax()
    ].copy()

    best = best.sort_values(
        "MRR@10", ascending=False
    )

    best.to_csv(
        report_dir / "extended-validation-best.csv",
        index=False,
    )

    print("\n===== EXTENDED VALIDATION COMPARISON =====")

    print(
        best.to_string(
            index=False,
            float_format="%.4f",
        )
    )

    return best
