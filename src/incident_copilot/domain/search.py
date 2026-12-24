from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class SearchRequest:
    query: str
    domain: str
    top_k: int
    pipeline_id: str | None = None


@dataclass(frozen=True, slots=True)
class SearchPage:
    """A ranked page. CP3 uses domain:slug for page_id across its fragments."""

    page_id: str
    score: float
    rank: int
    title: str | None = None
    url: str | None = None
    snippet: str | None = None

    def __post_init__(self) -> None:
        if not self.page_id.strip():
            raise ValueError("A search page requires a stable page_id")
        score = float(self.score)
        if not isfinite(score):
            raise ValueError("A search page requires a finite score")
        object.__setattr__(self, "score", score)


@dataclass(frozen=True, slots=True)
class IndexSearchResult:
    """Pages in rank order, with the corpus snapshot ID from the index metadata."""

    snapshot_id: str
    pages: tuple[SearchPage, ...]


@dataclass(frozen=True, slots=True)
class SearchResult:
    query: str
    domain: str
    top_k: int
    pipeline_id: str
    pipeline_version: str
    snapshot_id: str
    results: tuple[SearchPage, ...]

    def __post_init__(self) -> None:
        if not (self.pipeline_id.strip() and self.pipeline_version.strip()):
            raise ValueError("The resolved pipeline requires an ID and a version")
        if not self.snapshot_id.strip():
            raise ValueError("A search result requires the index snapshot ID")
        if any(page.rank != rank for rank, page in enumerate(self.results, start=1)):
            raise ValueError("Page ranks must follow result order and start at one")

    @classmethod
    def from_index(
        cls,
        request: SearchRequest,
        *,
        pipeline_id: str,
        pipeline_version: str,
        index_result: IndexSearchResult,
    ) -> "SearchResult":
        """Build the final result with the resolved pipeline's configuration."""
        return cls(
            query=request.query,
            domain=request.domain,
            top_k=request.top_k,
            pipeline_id=pipeline_id,
            pipeline_version=pipeline_version,
            snapshot_id=index_result.snapshot_id,
            results=index_result.pages,
        )
