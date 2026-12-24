"""Build and verify the frozen checkpoint-3 question split."""

import argparse
import hashlib
import itertools
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer

from .data import CONFIG_PATH, ROOT, Question, Snapshot, load_snapshot


SPLITS = ("train", "validation", "test")
MANIFEST_PATH = ROOT / "reports" / "checkpoint-3-dl-retrieval" / "split.json"


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _group_questions(questions: dict[str, Question], settings: dict) -> dict[str, list[str]]:
    ids = sorted(questions)
    parents = {question_id: question_id for question_id in ids}

    def root(question_id: str) -> str:
        while parents[question_id] != question_id:
            question_id = parents[question_id]
        return question_id

    def join(left: str, right: str) -> None:
        first, second = sorted((root(left), root(right)))
        parents[second] = first

    for field, threshold in (("query", settings["query_similarity"]), ("title", settings["title_similarity"])):
        texts = [_normalized(getattr(questions[question_id], field)) for question_id in ids]
        first_id = {}
        for question_id, text in zip(ids, texts, strict=True):
            join(first_id.setdefault(text, question_id), question_id)
        if len(set(texts)) > 1:
            vectors = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
            ).fit_transform(texts)
            similarities = (vectors @ vectors.T).tocoo()
            for left, right, score in zip(
                similarities.row, similarities.col, similarities.data, strict=True
            ):
                if left < right and score >= threshold:
                    join(ids[left], ids[right])

    for left, right in settings["linked_questions"]:
        if left not in questions or right not in questions:
            raise ValueError(f"Unknown linked questions: {left}, {right}")
        join(left, right)

    groups = defaultdict(list)
    for question_id in ids:
        groups[root(question_id)].append(question_id)
    return dict(sorted(groups.items()))


def _domain_quotas(size: int, weights: dict[str, int]) -> dict[str, int]:
    total = sum(weights.values())
    quotas = {split: size * weights[split] // total for split in SPLITS}
    largest_remainders = sorted(SPLITS, key=lambda split: -(size * weights[split] % total))
    for split in largest_remainders[:size - sum(quotas.values())]:
        quotas[split] += 1
    return quotas


def _assign_groups(
    questions: dict[str, Question], groups: dict[str, list[str]], settings: dict
) -> dict[str, list[str]]:
    totals = Counter(question.domain for question in questions.values())
    remaining = {
        domain: _domain_quotas(size, settings["weights"]) for domain, size in totals.items()
    }
    assigned: dict[str, list[str]] = {split: [] for split in SPLITS}

    def priority(group_id: str) -> tuple[int, str]:
        digest = hashlib.sha256(f"{settings['seed']}:{group_id}".encode()).hexdigest()
        return -len(groups[group_id]), digest

    for group_id in sorted(groups, key=priority):
        counts = Counter(questions[qid].domain for qid in groups[group_id])
        # Choose the split with the smallest increase in squared deviation from domain quotas.
        split = min(SPLITS, key=lambda split: sum(
            (remaining[domain][split] - count) ** 2 - remaining[domain][split] ** 2
            for domain, count in counts.items()
        ))
        for domain, count in counts.items():
            remaining[domain][split] -= count
        assigned[split].extend(groups[group_id])
    return {split: sorted(assigned[split]) for split in SPLITS}


def build_manifest(snapshot: Snapshot, config: dict[str, Any]) -> dict[str, Any]:
    """Build the deterministic split, including measured overlap and label coverage."""
    settings = config["split"]
    groups = _group_questions(snapshot.questions, settings)
    assigned = _assign_groups(snapshot.questions, groups, settings)
    group_by_question = {qid: group for group, members in groups.items() for qid in members}
    pages = {chunk.page_id for chunks in snapshot.chunks.values() for chunk in chunks}
    split_groups = {}
    split_targets = {}
    summary = {}
    for split, ids in assigned.items():
        questions = [snapshot.questions[qid] for qid in ids]
        split_groups[split] = {group_by_question[qid] for qid in ids}
        split_targets[split] = {page for question in questions for page in question.targets}
        counts = Counter(question.domain for question in questions)
        summary[split] = {
            "questions": len(ids),
            "domain_questions": {domain: counts[domain] for domain in snapshot.chunks},
            "groups": len(split_groups[split]),
            "target_links": sum(len(question.targets) for question in questions),
            "missing_target_links": sum(
                page not in pages for question in questions for page in question.targets
            ),
            "questions_without_available_target": sum(
                pages.isdisjoint(question.targets) for question in questions
            ),
        }
    overlaps = {
        f"{left}:{right}": {
            "questions": len(set(assigned[left]).intersection(assigned[right])),
            "groups": len(split_groups[left] & split_groups[right]),
            "target_pages": len(split_targets[left] & split_targets[right]),
        }
        for left, right in itertools.combinations(SPLITS, 2)
    }
    if any(pair["questions"] or pair["groups"] for pair in overlaps.values()):
        raise ValueError("Question or group crossed the split boundary")

    return {
        "schema_version": 1,
        "snapshot": {"revision": snapshot.revision, "sha256": snapshot.sha256},
        "split_settings": settings,
        "evaluation": config["evaluation"],
        "groups": {group: members for group, members in groups.items() if len(members) > 1},
        "splits": assigned,
        "summary": summary,
        "overlaps": overlaps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--output", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--check", action="store_true", help="Compare with the frozen manifest")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    manifest = build_manifest(load_snapshot(config), config)
    payload = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    if args.check:
        if args.output.read_bytes() != payload:
            raise SystemExit(f"Frozen manifest differs: {args.output}")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as file:
            file.write(payload)
    print(json.dumps(manifest["summary"], sort_keys=True))
    print(json.dumps(manifest["overlaps"], sort_keys=True))
    print(f"Manifest SHA-256 {hashlib.sha256(payload).hexdigest()}")


if __name__ == "__main__":
    main()
