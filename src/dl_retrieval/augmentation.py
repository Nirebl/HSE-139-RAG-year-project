"""Deterministic train-only prose edits with protected code and technical spans."""

import hashlib
import json
import random
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from html.parser import HTMLParser
from pathlib import Path

from .data import ROOT, Question, Snapshot, _read_blob, _URL
from .splits import MANIFEST_PATH


AUDIT_PATH = MANIFEST_PATH.with_name("augmentation-audit.json")
VARIANTS = {"paraphrase": {"paraphrase"}, "typo": {"typo"}, "combined": {"paraphrase", "typo"}}
_PHRASES = {
    "is there any way to": "is it possible to",
    "is there a way to": "is it possible to",
    "i am trying to": "I am attempting to",
    "i'm trying to": "I am attempting to",
    "i would like to": "I want to",
    "i am not sure how to": "I do not know how to",
    "i don't know how to": "I am not sure how to",
    "how do i": "How can I",
    "could someone explain": "Could someone clarify",
}
_PARAPHRASE = re.compile(r"\b(?:" + "|".join(map(re.escape, _PHRASES)) + r")\b", re.IGNORECASE)
_TYPO_WORDS = frozenset({
    "actually", "already", "another", "anyway", "because", "before", "could", "instead", "little",
    "perhaps", "please", "really", "should", "something", "sometimes", "still", "thanks", "though",
    "together", "usually", "whether", "where", "which", "while", "would",
})
_PROTECTED = re.compile(
    r"""(?s:\x60{3}.*?\x60{3})|\x60[^\x60\n]+\x60|"[^"\n]+"|(?<!\w)'[^'\n]+'(?!\w)"""
    r"""|\[[^\]\n]*\]|\{[^{}\n]*\}|\b\w+(?:\.\w+)*\s*\([^()\n]*\)"""
    r"""|\b\w+(?:[./_:+-]\w+)+\b|\b\w*\d\w*\b|\b[A-Z]{2,}\w*\b|\b\w+(?=\()"""
    r"""|(?:^|(?<=\s))--?[\w-]+|\b(?:Matplotlib|Blender|QGIS|Python|Geometry Nodes)\b"""
)


class _BodyMarkup(HTMLParser):
    """Reconstruct the original collector's body and locate embedded code."""

    def __init__(self) -> None:
        super().__init__()
        self.pre = 0
        self.inline = 0
        self.segments: list[tuple[str, bool]] = []

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag == "pre":
            self.pre += 1
        if tag in {"code", "kbd", "samp", "var"}:
            self.inline += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "pre":
            self.pre = max(0, self.pre - 1)
        if tag in {"code", "kbd", "samp", "var"}:
            self.inline = max(0, self.inline - 1)

    def handle_data(self, data: str) -> None:
        if not self.pre:
            self.segments.append((data, self.inline > 0))


@dataclass(frozen=True)
class Edit:
    kind: str
    field: str
    start: int
    end: int
    before: str
    after: str


def _inline_spans(body_html: str, body_text: str) -> list[tuple[int, int]]:
    parser = _BodyMarkup()
    parser.feed(body_html)
    parser.close()
    reconstructed = " ".join(text for text, _ in parser.segments)
    if reconstructed.strip() != body_text:
        raise ValueError("Body HTML did not reconstruct the frozen body_text")
    offset = -len(reconstructed) + len(reconstructed.lstrip())
    spans = []
    for text, protected in parser.segments:
        end = offset + len(text)
        if protected and end > 0 and offset < len(body_text):
            spans.append((max(0, offset), min(end, len(body_text))))
        offset = end + 1
    return spans


def _overlaps(start: int, end: int, spans: Sequence[tuple[int, int]]) -> bool:
    return any(start < protected_end and protected_start < end for protected_start, protected_end in spans)


def plan_edits(question: Question, body_html: str, seed: int) -> list[Edit]:
    """Select at most one paraphrase and one compatible typo from the original text."""
    texts = {"title": question.title, "body_text": question.body_text}
    spans = {
        field: [match.span() for pattern in (_PROTECTED, _URL) for match in pattern.finditer(text)]
        for field, text in texts.items()
    }
    spans["body_text"].extend(_inline_spans(body_html, question.body_text))
    edits = []
    for field, text in texts.items():
        match = next(
            (m for m in _PARAPHRASE.finditer(text) if not _overlaps(*m.span(), spans[field])), None,
        )
        if match is not None:
            before = match.group()
            after = _PHRASES[before.lower()]
            if before[0].isupper():
                after = after[0].upper() + after[1:]
            edits.append(Edit("paraphrase", field, *match.span(), before, after))
            spans[field].append(match.span())
            break

    body = question.body_text
    prose_words = [
        match for match in re.finditer(r"\b[a-z]+\b", body)
        if match.group() in _TYPO_WORDS and not _overlaps(*match.span(), spans["body_text"])
    ]
    if prose_words:
        salt = hashlib.sha256(f"typo:{seed}:{question.id}".encode()).digest()
        rng = random.Random(int.from_bytes(salt, "big"))
        match = rng.choice(prose_words)
        before = match.group()
        positions = [i for i in range(1, len(before) - 2) if before[i] != before[i + 1]]
        index = rng.choice(positions)
        after = before[:index] + before[index + 1] + before[index] + before[index + 2:]
        edits.append(Edit("typo", "body_text", *match.span(), before, after))
    return edits


def apply_variant(question: Question, edits: Sequence[Edit], mode: str) -> Question:
    """Apply the selected edits while preserving question identity, labels and code."""
    kinds = VARIANTS[mode]
    changed = {}
    for field in ("title", "body_text"):
        text = getattr(question, field)
        boundary = len(text)
        for edit in sorted(
            (edit for edit in edits if edit.kind in kinds and edit.field == field),
            key=lambda edit: edit.start, reverse=True,
        ):
            if not 0 <= edit.start < edit.end <= boundary or text[edit.start:edit.end] != edit.before:
                raise ValueError(f"Invalid edit for {question.id}")
            text = text[:edit.start] + edit.after + text[edit.end:]
            boundary = edit.start
        changed[field] = text
    return replace(question, **changed)


def build_audit(snapshot: Snapshot, split: dict, config: dict, root: Path = ROOT) -> tuple[dict, dict[str, list[Edit]]]:
    """Use only the frozen train HTML to plan and record reproducible edit spans."""
    settings = config["augmentation"]
    train_ids = split["splits"]["train"]
    remaining = set(train_ids)
    path = f"{config['data_directory']}/questions.jsonl"
    blob = _read_blob(root, snapshot.revision, path, snapshot.sha256[path])
    plans = {}
    for line in blob.splitlines():
        row = json.loads(line)
        qid = f"{row['site']}:{row['id']}"
        if qid in remaining:
            plans[qid] = plan_edits(snapshot.questions[qid], row["body_html"], settings["seed"])
            remaining.remove(qid)
    if remaining:
        raise ValueError("Missing HTML for a frozen training question")

    coverage = {}
    for mode in settings["variants"]:
        changed = sum(
            apply_variant(snapshot.questions[qid], plans[qid], mode).query != snapshot.questions[qid].query
            for qid in train_ids
        )
        coverage[mode] = {
            "changed_questions": changed, "fallback_questions": len(train_ids) - changed,
            "changed_fraction": changed / len(train_ids),
        }
    return {
        "split_sha256": config["baselines"]["manifest_sha256"],
        "data": split["snapshot"], "settings": settings, "source_split": "train",
        "question_count": len(train_ids), "coverage": coverage,
        "both_edits_questions": sum(len(edits) == 2 for edits in plans.values()),
        "edits": {qid: [asdict(edit) for edit in plans[qid]] for qid in train_ids if plans[qid]},
    }, plans


def verified_variants(
    snapshot: Snapshot, split: dict, config: dict, mode: str,
) -> tuple[dict[str, Question], str]:
    """Reject stale audit artifacts and return replacements for train questions only."""
    audit, plans = build_audit(snapshot, split, config)
    payload = AUDIT_PATH.read_text(encoding="utf-8").encode()
    if json.loads(payload) != audit:
        raise ValueError("Augmentation audit differs from the frozen train inputs or rules")
    return (
        {qid: apply_variant(snapshot.questions[qid], edits, mode) for qid, edits in plans.items()},
        hashlib.sha256(payload).hexdigest(),
    )
