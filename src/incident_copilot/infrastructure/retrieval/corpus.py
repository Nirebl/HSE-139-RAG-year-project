import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class Chunk:
    id: str
    page_id: str
    title: str
    url: str
    text: str
    content: str


def load_config(root: Path) -> dict[str, Any]:
    config = json.loads((root / "config/dl_retrieval.json").read_bytes())
    if (
        not isinstance(config, dict)
        or not isinstance(config.get("revision"), str)
        or not config["revision"].strip()
        or not isinstance(config.get("corpora_sha256"), dict)
        or not isinstance(config.get("baselines"), dict)
    ):
        raise ValueError("Invalid CP3 configuration")
    return config


def load_chunks(root: Path, config: dict[str, Any], domain: str) -> tuple[Chunk, ...]:
    """Read the exact CP3 snapshot without a Git checkout or question labels."""
    expected = config["corpora_sha256"][domain]
    path = root / config["data_directory"] / f"{domain}-corpus.json.gz"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Corpus checksum mismatch for {domain}")

    chunks = []
    seen = set()
    for page in json.loads(gzip.decompress(data))["pages"]:
        page_id = f"{domain}:{page['slug']}"
        if page_id in seen or not page["chunks"]:
            raise ValueError(f"Duplicate or empty page {page_id}")
        seen.add(page_id)
        title = page["title"]
        for index, part in enumerate(page["chunks"]):
            heading = " ".join(dict.fromkeys((title, part["section"])))
            content = part["text"]
            chunks.append(
                Chunk(
                    id=f"{page_id}#{index}",
                    page_id=page_id,
                    title=title,
                    url=page["url"],
                    text=f"{heading}. {content}".rstrip(),
                    content=content,
                )
            )
    if not chunks:
        raise ValueError(f"Empty corpus for {domain}")
    return tuple(sorted(chunks, key=lambda chunk: chunk.id))
