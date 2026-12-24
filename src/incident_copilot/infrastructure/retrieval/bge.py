"""Frozen CP3 BGE encoder and a content-addressed CPU index per domain."""

import hashlib
import json
import logging
import zlib
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any, cast
from zipfile import BadZipFile

import numpy as np
from numpy.typing import NDArray

from incident_copilot.domain.exceptions import SearchUnavailable
from incident_copilot.infrastructure.retrieval.corpus import (
    Chunk,
    load_chunks,
    load_config,
)

ROOT = Path(__file__).resolve().parents[4]
logger = logging.getLogger(__name__)
type Matrix = NDArray[np.float32]


def _validate_vectors(matrix: Matrix, shape: tuple[int, int]) -> None:
    if (
        not isinstance(matrix, np.ndarray)
        or matrix.shape != shape
        or matrix.dtype != np.float32
        or not np.isfinite(matrix).all()
        or not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-4)
    ):
        raise ValueError("Invalid BGE embeddings")


class FrozenBGE:
    def __init__(self, root: Path, config: dict[str, Any]) -> None:
        # The lightweight API/test environment can run BM25 without the ML extras.
        self.settings = config["baselines"]["bge"]
        if (
            not isinstance(self.settings, dict)
            or not isinstance(self.settings.get("query_prefix"), str)
            or not isinstance(self.settings.get("sha256"), dict)
            or "model.safetensors" not in self.settings["sha256"]
            or type(self.settings.get("batch_size")) is not int
            or self.settings["batch_size"] < 1
        ):
            raise ValueError("Invalid BGE configuration")
        cp3 = import_module("dl_retrieval.bge")
        self.device = import_module("torch").device("cpu")
        self.tokenizer, self.model = cp3.load_bge(self.settings, self.device, root)
        self.dimension = int(self.model.config.hidden_size)
        self._encode = cp3.frozen_embeddings
        self._lock = Lock()
        self._cache = root / "data/cache/cp4"
        self._identity = {
            "snapshot": config["revision"],
            "bge": self.settings,
            "encoder": "cp3-cls-normalized-fp32-cpu-v1",
            "versions": {
                name: version(name) for name in ("torch", "transformers", "tokenizers")
            },
        }

    def _vectors(self, texts: list[str], *, queries: bool) -> Matrix:
        with self._lock:
            return cast(
                Matrix,
                self._encode(
                    self.model,
                    self.tokenizer,
                    texts,
                    self.settings,
                    self.device,
                    queries=queries,
                ),
            )

    def encode_query(self, query: str) -> Matrix:
        try:
            vectors = self._vectors([query], queries=True)
            _validate_vectors(vectors, (1, self.dimension))
            return cast(Matrix, vectors[0])
        except (RuntimeError, ValueError) as exc:
            raise SearchUnavailable("BGE encoding failed") from exc

    def index(self, domain: str, chunks: tuple[Chunk, ...]) -> Matrix:
        identity = dict(
            self._identity, domain=domain, chunks=[(c.id, c.text) for c in chunks]
        )
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        path = self._cache / f"{domain}-{key}.npz"
        shape = (len(chunks), self.dimension)
        if path.is_file():
            try:
                with np.load(path, allow_pickle=False) as archive:
                    if not np.array_equal(archive["key"], key):
                        raise ValueError("BGE cache key mismatch")
                    matrix = archive["embeddings"]
                    _validate_vectors(matrix, shape)
                    logger.info("Loaded BGE index for %s", domain)
                    return cast(Matrix, matrix)
            except (
                BadZipFile,
                EOFError,
                KeyError,
                OSError,
                TypeError,
                ValueError,
                zlib.error,
            ):
                logger.warning("Rebuilding damaged BGE index for %s", domain)

        logger.info("Encoding %d chunks for %s", len(chunks), domain)
        order = sorted(range(len(chunks)), key=lambda i: len(chunks[i].text))
        vectors = self._vectors([chunks[i].text for i in order], queries=False)
        _validate_vectors(vectors, shape)
        matrix = vectors[np.argsort(order)]
        self._cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self._cache) as tmp:
            output = Path(tmp) / path.name
            np.savez(output, key=key, embeddings=matrix)
            output.replace(path)
        return matrix


def prepare_indexes() -> None:
    config = load_config(ROOT)
    encoder = FrozenBGE(ROOT, config)
    for domain in config["corpora_sha256"]:
        encoder.index(domain, load_chunks(ROOT, config, domain))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    prepare_indexes()
