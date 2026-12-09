"""Audit train-only edits and compare augmented models on the frozen validation split."""

import argparse
import hashlib
import json
from collections import Counter

from .augmentation import AUDIT_PATH, build_audit
from .data import CONFIG_PATH, Snapshot, load_snapshot
from .learning_curve import _read_report, _write_json, validate_run
from .splits import MANIFEST_PATH
from .training import _read_manifest


SUMMARY_PATH = MANIFEST_PATH.with_name("augmentation-summary.json")


def _batch_signature(report: dict) -> list[tuple]:
    fields = ("step", "epoch", "domain", "pairs", "masked_off_diagonal")
    return [tuple(step[field] for field in fields) for step in report["training"]["log"]]


def summarize(snapshot: Snapshot, split: dict, config: dict, audit: dict) -> dict:
    """Verify all four conditions and collect the measured validation scores."""
    settings = config["augmentation"]
    seed = settings["seed"]
    folder = MANIFEST_PATH.parent
    audit_text = AUDIT_PATH.read_text(encoding="utf-8").encode()
    if json.loads(audit_text) != audit:
        raise ValueError("Augmentation audit differs from the frozen train inputs or rules")
    audit_digest = hashlib.sha256(audit_text).hexdigest()

    reference, reference_digest = _read_report(folder / f"{settings['reference_run']}.json")
    train_ids = split["splits"]["train"]
    full_pairs = {
        (pair["question_id"], pair["page_id"]): pair["chunk_id"]
        for pair in reference["used_positive_pairs"]
    }
    if reference["condition"] != "full" or set(full_pairs) != {
        (qid, page) for qid in train_ids for page in snapshot.questions[qid].targets
    }:
        raise ValueError("Augmentation reference does not cover the frozen train split")
    pair_counts = Counter(snapshot.questions[qid].domain for qid, _ in full_pairs)
    batch_size = config["training"]["batch_size"]
    steps = sum((count + batch_size - 1) // batch_size for count in pair_counts.values())
    budget = {
        "question_ids": train_ids, "positive_pairs": len(full_pairs), "steps_per_epoch": steps,
        "steps": steps * config["training"]["epochs"],
    }
    reference_metrics = reference["validation"]["metrics"]
    results = []
    for mode in ("original", *settings["variants"]):
        if mode == "original":
            report, digest = reference, reference_digest
        else:
            run_id = f"bge-aug-{mode}-seed{seed}-v1"
            report, digest = _read_report(folder / f"{run_id}.json")
            if (
                report["run_id"] != run_id or report["condition"] != "augmentation"
                or report["augmentation"] != mode
                or report["augmentation_audit_sha256_lf"] != audit_digest
                or report["used_positive_pairs"] != reference["used_positive_pairs"]
                or _batch_signature(report) != _batch_signature(reference)
                or report["environment"] != reference["environment"]
            ):
                raise ValueError(f"{run_id} differs in more than the query transform")
        validate_run(report, budget, full_pairs, snapshot, split, config, seed=seed)
        metrics = report["validation"]["metrics"]
        results.append({
            "mode": mode, "run_id": report["run_id"], "report_sha256_lf": digest,
            "coverage": audit["coverage"].get(mode), "metrics": metrics,
            "delta_from_original": {name: score - reference_metrics[name] for name, score in metrics.items()},
        })
    return {
        "split": "validation", "validation_question_count": len(split["splits"]["validation"]),
        "split_sha256": audit["split_sha256"], "augmentation_audit_sha256_lf": audit_digest,
        "seed": seed, "metric_selection": config["metric_selection"], "train_question_count": len(train_ids),
        "positive_pairs": len(full_pairs), "epochs": config["training"]["epochs"], "training_steps": budget["steps"],
        "both_edits_questions": audit["both_edits_questions"], "conditions": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "summarize"))
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    snapshot = load_snapshot(config)
    split = _read_manifest(MANIFEST_PATH, config["baselines"]["manifest_sha256"], snapshot)
    audit, _ = build_audit(snapshot, split, config)
    if args.action == "prepare":
        _write_json(AUDIT_PATH, audit)
        print(json.dumps(audit["coverage"], indent=2))
        print("Questions with both edits:", audit["both_edits_questions"])
    else:
        summary = summarize(snapshot, split, config, audit)
        _write_json(SUMMARY_PATH, summary)
        for condition in summary["conditions"]:
            print(condition["mode"], json.dumps(condition["metrics"]))


if __name__ == "__main__":
    main()
