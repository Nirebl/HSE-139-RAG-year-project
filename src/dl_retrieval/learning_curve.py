"""Freeze learning-curve subsets or summarize completed validation runs."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

from .data import CONFIG_PATH, Snapshot, load_snapshot
from .metrics import select_metrics
from .splits import MANIFEST_PATH
from .subsets import SUBSETS_PATH, read_subsets, subset_manifest
from .training import _read_manifest


SUMMARY_PATH = MANIFEST_PATH.with_name("learning-curve-summary.json")
FIGURE_PATH = SUMMARY_PATH.with_name("learning-curve.png")


def _read_report(path: Path) -> tuple[dict, str]:
    text = path.read_text(encoding="utf-8")
    return json.loads(text), hashlib.sha256(text.encode()).hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def validate_run(
    report: dict, subset: dict, full_pairs: dict, snapshot: Snapshot, split: dict, config: dict,
    *, seed: int,
) -> None:
    """Verify supervised examples, training budget and metrics against saved rankings."""
    training = config["training"]
    baseline = config["baselines"]
    selection = config["metric_selection"]
    if (
        report["seed"] != seed
        or report["data"] != split["snapshot"]
        or report["split_sha256"] != baseline["manifest_sha256"]
        or report["bge"] != baseline["bge"]
        or report["positive_token_pattern"] != baseline["token_pattern"]
        or report["metric_selection"] != selection
        or any(report["training"][key] != value for key, value in training.items())
    ):
        raise ValueError(f"Incompatible run settings for {report['run_id']}")

    ids = set(subset["question_ids"])
    expected = {key: chunk for key, chunk in full_pairs.items() if key[0] in ids}
    pairs = report["used_positive_pairs"]
    actual = {(pair["question_id"], pair["page_id"]): pair["chunk_id"] for pair in pairs}
    logs = report["training"]["log"]
    epochs = range(1, training["epochs"] + 1)
    observed_pairs = Counter()
    for row in logs:
        observed_pairs[row["epoch"]] += row["pairs"]
    if (
        len(pairs) != subset["positive_pairs"] or actual != expected
        or report["available_train_pairs"] != subset["positive_pairs"]
        or report["training"]["actual_steps"] != len(logs)
        or len(logs) != subset["steps"]
        or Counter(row["epoch"] for row in logs) != {epoch: subset["steps_per_epoch"] for epoch in epochs}
        or observed_pairs != {epoch: subset["positive_pairs"] for epoch in epochs}
        or any(not math.isfinite(row["loss"]) or not math.isfinite(row["grad_norm_before_clipping"])
               for row in logs)
    ):
        raise ValueError(f"Training pairs or budget differ for {report['run_id']}")

    validation = report["validation"]
    validation_ids = split["splits"]["validation"]
    if list(validation["queries"]) != validation_ids:
        raise ValueError(f"Validation IDs differ for {report['run_id']}")
    pages = {
        domain: {chunk.page_id for chunk in chunks} for domain, chunks in snapshot.chunks.items()
    }
    metrics = select_metrics(selection["primary"], selection["secondary"])
    cutoff = max(10, *(metric.cutoff for metric in metrics.values()))
    values = {name: [] for name in metrics}
    for qid, row in validation["queries"].items():
        question = snapshot.questions[qid]
        targets = frozenset(question.targets)
        ranking = tuple(row["top_pages"])
        corpus = pages[question.domain]
        if len(set(ranking)) != len(ranking) or not set(ranking) <= corpus or len(ranking) != min(cutoff, len(corpus)):
            raise ValueError(f"Invalid validation ranking for {qid}")
        for name, metric in metrics.items():
            score = metric.score(ranking[:metric.cutoff], targets) if not targets.isdisjoint(corpus) else 0.0
            if not math.isclose(score, validation["metrics_by_question"][qid][name], abs_tol=1e-12):
                raise ValueError(f"Per-question score differs for {qid}")
            values[name].append(score)
    if any(not math.isclose(mean(scores), validation["metrics"][name], abs_tol=1e-12)
           for name, scores in values.items()):
        raise ValueError(f"Validation aggregates differ for {report['run_id']}")


def summarize(snapshot: Snapshot, split: dict, config: dict) -> dict:
    """Verify all four points and assemble a table tied to run reports."""
    settings = config["learning_curve"]
    seed = settings["seed"]
    subsets, digest = read_subsets(SUBSETS_PATH, snapshot, split, config)
    folder = MANIFEST_PATH.parent
    full_id = settings["full_run"]
    full_report, full_digest = _read_report(folder / f"{full_id}.json")
    full_pairs = {
        (pair["question_id"], pair["page_id"]): pair["chunk_id"]
        for pair in full_report["used_positive_pairs"]
    }
    if set(full_pairs) != {
        (qid, page) for qid in split["splits"]["train"] for page in snapshot.questions[qid].targets
    } or full_report["run_id"] != full_id or full_report["condition"] != "full":
        raise ValueError("The reference run does not cover the frozen train split")
    points = []
    for percent in settings["percentages"]:
        subset = subsets[str(percent)]
        if percent == 100:
            report, report_digest = full_report, full_digest
        else:
            run_id = f"bge-curve-{percent}pct-seed{seed}-v1"
            report, report_digest = _read_report(folder / f"{run_id}.json")
            if (
                report["run_id"] != run_id or report["condition"] != "learning_curve"
                or report["train_percent"] != percent
                or report["train_question_ids"] != subset["question_ids"]
                or report["subset_manifest_sha256_lf"] != digest
            ):
                raise ValueError(f"Run is not bound to subset {percent}%")
        validate_run(report, subset, full_pairs, snapshot, split, config, seed=seed)
        points.append({
            "train_percent": percent, "run_id": report["run_id"], "report_sha256_lf": report_digest,
            "question_count": subset["question_count"], "questions_by_domain": subset["questions_by_domain"],
            "positive_pairs": subset["positive_pairs"], "epochs": config["training"]["epochs"],
            "steps_per_epoch": subset["steps_per_epoch"], "training_steps": subset["steps"],
            "metrics": report["validation"]["metrics"],
        })
    return {
        "split": "validation", "validation_question_count": len(split["splits"]["validation"]),
        "split_sha256": config["baselines"]["manifest_sha256"], "subset_manifest_sha256_lf": digest,
        "seed": seed, "metric_selection": config["metric_selection"], "points": points,
    }


def _plot(summary: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metric = summary["metric_selection"]["primary"]
    points = summary["points"]
    counts = [point["question_count"] for point in points]
    values = [point["metrics"][metric] for point in points]
    fig, axis = plt.subplots(figsize=(7.1, 4.1), layout="constrained")
    axis.plot(counts, values, color="#164d72", marker="o", linewidth=2)
    axis.set_xticks(counts, [f"{p['train_percent']}%\n{n}" for p, n in zip(points, counts, strict=True)])
    axis.set_xlabel("Доля train и число вопросов")
    axis.set_ylabel(f"{metric} на validation")
    axis.set_title(f"Кривая обучения BGE · seed {summary['seed']}", loc="left")
    axis.grid(axis="y", alpha=0.25)
    axis.margins(x=0.1, y=0.35)
    for count, value in zip(counts, values, strict=True):
        axis.annotate(f"{value:.4f}".replace(".", ","), (count, value), xytext=(0, 18),
                      textcoords="offset points", ha="center", color="#164d72")
    with path.open("xb") as file:
        fig.savefig(file, format="png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "summarize"))
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    snapshot = load_snapshot(config)
    split = _read_manifest(MANIFEST_PATH, config["baselines"]["manifest_sha256"], snapshot)
    if args.action == "prepare":
        payload = subset_manifest(snapshot, split, config)
        _write_json(SUBSETS_PATH, payload)
        for percent, subset in payload["subsets"].items():
            print(f"{percent}%: {subset['question_count']} questions, "
                  f"{subset['positive_pairs']} pairs, {subset['steps']} steps")
    else:
        if SUMMARY_PATH.exists() or FIGURE_PATH.exists():
            parser.error("Learning-curve summary or figure already exists")
        summary = summarize(snapshot, split, config)
        _plot(summary, FIGURE_PATH)
        _write_json(SUMMARY_PATH, summary)
        for point in summary["points"]:
            print(point["run_id"], json.dumps(point["metrics"]))


if __name__ == "__main__":
    main()
