"""Per-domain BM25 and frozen BGE indexes with CP3 page ranking."""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from incident_copilot.domain.exceptions import InvalidInput, SearchUnavailable
from incident_copilot.domain.search import IndexSearchResult, SearchPage
from incident_copilot.infrastructure.retrieval.corpus import Chunk


class _PageIndex:
    def __init__(
        self, domain: str, snapshot_id: str, chunks: tuple[Chunk, ...]
    ) -> None:
        if not chunks or any(not c.page_id.startswith(f"{domain}:") for c in chunks):
            raise SearchUnavailable(f"Missing or mismatched chunks for {domain}")
        self._domain = domain
        self._snapshot_id = snapshot_id
        self._chunks = chunks

    def _validate(self, query: str, domain: str, top_k: int) -> None:
        if domain != self._domain:
            raise InvalidInput(f"Index does not serve domain {domain}")
        if top_k < 1 or not query.strip():
            raise InvalidInput("Expected a nonempty query and a positive top_k")

    def _result(
        self, scores: Iterable[tuple[int, float]], top_k: int
    ) -> IndexSearchResult:
        """Keep the highest-scoring chunk of each page before applying top_k."""
        best: dict[str, tuple[float, Chunk]] = {}
        for index, score in scores:
            if not math.isfinite(score):
                raise SearchUnavailable("Invalid retrieval score")
            chunk = self._chunks[index]
            prev = best.get(chunk.page_id)
            if prev is None or (-score, chunk.id) < (-prev[0], prev[1].id):
                best[chunk.page_id] = (score, chunk)
        ordered = sorted(best.values(), key=lambda pair: (-pair[0], pair[1].page_id))
        pages = tuple(
            SearchPage(
                page_id=chunk.page_id,
                score=score,
                rank=rank,
                title=chunk.title,
                url=chunk.url,
                snippet=chunk.content,
            )
            for rank, (score, chunk) in enumerate(ordered[:top_k], start=1)
        )
        return IndexSearchResult(self._snapshot_id, pages)


class BM25PageSearcher(_PageIndex):
    """Precompute each token's BM25Okapi contribution for matching chunks."""

    def __init__(
        self,
        domain: str,
        snapshot_id: str,
        chunks: tuple[Chunk, ...],
        settings: dict[str, Any],
    ) -> None:
        super().__init__(domain, snapshot_id, chunks)
        self._pattern = re.compile(settings["token_pattern"])
        params = settings["bm25"]
        k1, b = params["k1"], params["b"]
        if (
            not all(math.isfinite(x) for x in (k1, b, params["epsilon"]))
            or k1 < 0
            or not 0 <= b <= 1
            or params["epsilon"] < 0
        ):
            raise ValueError("Invalid BM25 parameters")
        counts = [Counter(self._tokens(chunk.text)) for chunk in chunks]
        frequency: Counter[str] = Counter()
        for terms in counts:
            frequency.update(terms.keys())
        if not frequency:
            raise SearchUnavailable(f"Empty vocabulary for {domain}")

        n = len(chunks)
        avg_len = sum(terms.total() for terms in counts) / n
        idf = {}
        total = 0.0
        for term, df in frequency.items():
            idf[term] = math.log(n - df + 0.5) - math.log(df + 0.5)
            total += idf[term]
        floor = params["epsilon"] * (total / len(idf))

        self._postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for i, terms in enumerate(counts):
            penalty = k1 * (1 - b + b * terms.total() / avg_len)
            for term, tf in terms.items():
                weight = floor if idf[term] < 0 else idf[term]
                score = weight * (tf * (k1 + 1) / (tf + penalty))
                self._postings[term].append((i, score))

    def _tokens(self, text: str) -> list[str]:
        return self._pattern.findall(text.lower())

    def search(self, query: str, domain: str, top_k: int) -> IndexSearchResult:
        self._validate(query, domain, top_k)
        scores: dict[int, float] = defaultdict(float)
        for term in sorted(set(self._tokens(query))):
            for i, score in self._postings.get(term, ()):
                scores[i] += score
        return self._result(scores.items(), top_k)


class BGEPageSearcher(_PageIndex):
    """Search normalized document embeddings with one normalized query vector."""

    def __init__(
        self,
        domain: str,
        snapshot_id: str,
        chunks: tuple[Chunk, ...],
        embeddings: NDArray[np.float32],
        encode_query: Callable[[str], NDArray[np.float32]],
    ) -> None:
        super().__init__(domain, snapshot_id, chunks)
        if (
            embeddings.ndim != 2
            or embeddings.shape[0] != len(chunks)
            or not embeddings.shape[1]
            or not np.isfinite(embeddings).all()
        ):
            raise SearchUnavailable(f"Invalid BGE index for {domain}")
        self._embeddings = embeddings
        self._encode_query = encode_query

    def search(self, query: str, domain: str, top_k: int) -> IndexSearchResult:
        self._validate(query, domain, top_k)
        vector = self._encode_query(query)
        if vector.shape != (self._embeddings.shape[1],):
            raise SearchUnavailable("BGE query dimension does not match index")
        scores = vector @ self._embeddings.T
        return self._result(enumerate(scores.tolist()), top_k)
