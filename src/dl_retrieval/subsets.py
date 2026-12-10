"""Reproducible, group-preserving subsets of the frozen training set."""

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from .data import Snapshot
from .splits import MANIFEST_PATH


SUBSETS_PATH = MANIFEST_PATH.with_name("learning-curve-subsets.json")


def nested_train_ids(
    snapshot: Snapshot, train_ids: Sequence[str], groups: dict[str, list[str]],
    percentages: Sequence[int], seed: int,
) -> dict[int, list[str]]:
    """Take seeded group prefixes up to per-domain quotas, retaining earlier selections."""
    train = set(train_ids)
    if not train or len(train) != len(train_ids) or not train <= snapshot.questions.keys():
        raise ValueError("Invalid train IDs")
    if not percentages or percentages[-1] != 100 or any(
        not 0 < percent <= 100 for percent in percentages
    ) or list(percentages) != sorted(set(percentages)):
        raise ValueError("Percentages must increase and end at 100")

    assigned = set()
    units = []
    for members in groups.values():
        unit = set(members)
        if unit.isdisjoint(train):
            continue
        if not unit <= train or not unit.isdisjoint(assigned):
            raise ValueError("Invalid group at the training boundary")
        units.append(sorted(unit))
        assigned.update(unit)
    units.extend([qid] for qid in train - assigned)
    units.sort(key=lambda unit: hashlib.sha256(f"curve:{seed}:{unit[0]}".encode()).digest())

    domains = {qid: snapshot.questions[qid].domain for qid in train}
    totals = Counter(domains.values())
    counts = Counter()
    selected = set()
    subsets = {}
    for percent in percentages:
        quotas = {domain: max(1, (size * percent + 50) // 100) for domain, size in totals.items()}
        for unit in units:
            if unit[0] not in selected and any(counts[domains[qid]] < quotas[domains[qid]] for qid in unit):
                selected.update(unit)
                counts.update(domains[qid] for qid in unit)
        subsets[percent] = sorted(selected)
    return subsets


def subset_manifest(snapshot: Snapshot, split: dict, config: dict) -> dict:
    """Record the question IDs and planned training budget before any curve run."""
    settings = config["learning_curve"]
    training = config["training"]
    size = training["batch_size"]
    subsets = {}
    for percent, ids in nested_train_ids(
        snapshot, split["splits"]["train"], split["groups"], settings["percentages"], settings["seed"],
    ).items():
        questions = [snapshot.questions[qid] for qid in ids]
        question_counts = Counter(q.domain for q in questions)
        pair_counts = Counter()
        for question in questions:
            pair_counts[question.domain] += len(question.targets)
        steps_per_epoch = sum((count + size - 1) // size for count in pair_counts.values())
        subsets[str(percent)] = {
            "question_ids": ids,
            "question_count": len(ids),
            "questions_by_domain": dict(question_counts),
            "positive_pairs": pair_counts.total(),
            "steps_per_epoch": steps_per_epoch,
            "steps": steps_per_epoch * training["epochs"],
        }
    return {
        "selection_policy": "sha256_seeded_groups_per_domain_half_up_quotas",
        "split_sha256": config["baselines"]["manifest_sha256"],
        "settings": settings,
        "subsets": subsets,
    }


def read_subsets(path: Path, snapshot: Snapshot, split: dict, config: dict) -> tuple[dict, str]:
    """Verify the saved subset manifest before using any IDs or publishing metrics."""
    payload = path.read_text(encoding="utf-8").encode()
    stored = json.loads(payload)
    if stored != subset_manifest(snapshot, split, config):
        raise ValueError("Saved learning-curve subsets differ from the frozen inputs or settings")
    return stored["subsets"], hashlib.sha256(payload).hexdigest()
