"""Read and validate the immutable checkpoint-3 inputs."""

import gzip
import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "dl_retrieval.json"
_URL = re.compile(r"""(?:[a-z][a-z0-9+.-]*://|www\.)[^\s<>"'`\])}]+""", re.IGNORECASE)


@dataclass(frozen=True)
class Question:
    id: str
    domain: str
    title: str
    body_text: str
    code: str
    targets: tuple[str, ...]

    @property
    def query(self) -> str:
        """Return the text that a retrieval model is allowed to see."""
        return _URL.sub(" ", "\n".join((self.title, self.body_text, self.code))).strip()


@dataclass(frozen=True)
class Chunk:
    id: str
    page_id: str
    text: str


@dataclass(frozen=True)
class Snapshot:
    revision: str
    sha256: dict[str, str]
    questions: dict[str, Question]
    chunks: dict[str, tuple[Chunk, ...]]


def _read_blob(root: Path, revision: str, path: str, expected: str) -> bytes:
    object_name = f"{revision}:{path}"
    result = subprocess.run(
        ["git", "show", object_name], cwd=root, capture_output=True, check=False
    )
    if result.returncode:
        detail = result.stderr.decode(errors="replace").strip()
        raise ValueError(f"Cannot read pinned Git object {object_name}: {detail}")
    actual = hashlib.sha256(result.stdout).hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")
    return result.stdout


def _text(record: dict, key: str, *, optional_content: bool = False) -> str:
    value = record[key]
    if not isinstance(value, str) or (not optional_content and not value.strip()):
        raise ValueError(f"Invalid text field {key}: {value!r}")
    return value


def _questions(blob: bytes, domains: set[str]) -> dict[str, Question]:
    questions = {}
    for line_number, line in enumerate(blob.splitlines(), start=1):
        try:
            row = json.loads(line)
            domain = _text(row, "domain")
            if domain not in domains or type(row["id"]) is not int or row["id"] <= 0:
                raise ValueError("Invalid domain or question number")
            question_id = f"{_text(row, 'site')}:{row['id']}"
            if question_id in questions:
                raise ValueError(f"Duplicate question ID {question_id}")
            targets = row["targets"]
            if not isinstance(targets, list) or not targets or any(
                not isinstance(target, str) or not target.strip() for target in targets
            ):
                raise ValueError("A question needs at least one labeled page")
            if len(set(targets)) != len(targets):
                raise ValueError(f"Duplicate target for {question_id}")
            question = Question(
                question_id, domain, _text(row, "title"),
                _text(row, "body_text", optional_content=True),
                _text(row, "code", optional_content=True),
                tuple(sorted(f"{domain}:{target}" for target in targets)),
            )
            if not question.query:
                raise ValueError(f"Empty retrieval input for {question_id}")
            questions[question_id] = question
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid question at line {line_number}: {error}") from error
    if {question.domain for question in questions.values()} != domains:
        raise ValueError("Every configured domain must have questions")
    return questions


def _chunks(blob: bytes, domain: str) -> tuple[Chunk, ...]:
    corpus = json.loads(gzip.decompress(blob))
    pages = corpus["pages"]
    if not isinstance(pages, list) or not pages:
        raise ValueError(f"No pages for {domain}")
    chunks = []
    seen = set()
    for page in pages:
        page_id = f"{domain}:{_text(page, 'slug')}"
        if page_id in seen:
            raise ValueError(f"Duplicate page ID {page_id}")
        seen.add(page_id)
        title = _text(page, "title")
        _text(page, "url")
        fragments = page["chunks"]
        if not isinstance(fragments, list) or not fragments:
            raise ValueError(f"No chunks for {page_id}")
        for index, fragment in enumerate(fragments):
            section = _text(fragment, "section")
            text = _text(fragment, "text", optional_content=True)
            heading = " ".join(dict.fromkeys((title, section)))
            chunks.append(Chunk(f"{page_id}#{index}", page_id, f"{heading}. {text}".rstrip()))
    return tuple(sorted(chunks, key=lambda chunk: chunk.id))


def load_snapshot(config: dict[str, Any], root: Path = ROOT) -> Snapshot:
    """Load verified Git blobs without depending on worktree contents or filters."""
    revision = config["revision"]
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Snapshot requires a full Git commit hash")
    directory = config["data_directory"]
    question_path = f"{directory}/questions.jsonl"
    hashes = {question_path: config["questions_sha256"]}
    domains = config["corpora_sha256"]
    questions = _questions(_read_blob(root, revision, question_path, hashes[question_path]), set(domains))
    chunks = {}
    for domain, digest in sorted(domains.items()):
        path = f"{directory}/{domain}-corpus.json.gz"
        hashes[path] = digest
        chunks[domain] = _chunks(_read_blob(root, revision, path, digest), domain)
    return Snapshot(revision, hashes, questions, chunks)
