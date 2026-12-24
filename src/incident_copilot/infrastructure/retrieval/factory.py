"""Assemble the search registry once per application lifespan."""

import logging
import re
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from incident_copilot.application.interfaces import PageSearcher
from incident_copilot.application.search_configuration import ComponentId
from incident_copilot.application.search_registry import SearchRegistry
from incident_copilot.domain.exceptions import SearchUnavailable
from incident_copilot.infrastructure.retrieval.bge import ROOT, FrozenBGE
from incident_copilot.infrastructure.retrieval.corpus import load_chunks, load_config
from incident_copilot.infrastructure.retrieval.searchers import (
    BGEPageSearcher,
    BM25PageSearcher,
)
from incident_copilot.infrastructure.search_configuration import (
    load_search_configuration,
)

logger = logging.getLogger(__name__)


def _bge_model_id(config: dict[str, Any]) -> str | None:
    settings = config["baselines"].get("bge")
    if isinstance(settings, dict):
        model_id = settings.get("model_id")
        if isinstance(model_id, str) and model_id.strip():
            return model_id
    return None


def configured_registry() -> SearchRegistry:
    """Expose the configured catalogue even when search is disabled or unavailable."""
    try:
        model_id = _bge_model_id(load_config(ROOT))
    except (OSError, ValueError):
        model_id = None
    return SearchRegistry(load_search_configuration(), bge_model_id=model_id)


@contextmanager
def load_search(root: Path = ROOT) -> Iterator[SearchRegistry]:
    configuration = load_search_configuration()
    try:
        config = load_config(root)
    except (OSError, ValueError) as exc:
        raise SearchUnavailable("CP3 configuration unavailable") from exc

    requested = {
        (component, domain)
        for pipeline in configuration.pipelines
        for component in pipeline.components
        for domain in pipeline.domains
    }
    encoder = None
    if any(component == "bge" for component, _ in requested):
        try:
            encoder = FrozenBGE(root, config)
        except (
            ImportError,
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
            TypeError,
        ) as exc:
            logger.warning("BGE unavailable at startup: %s", exc)

    searchers: dict[tuple[ComponentId, str], PageSearcher] = {}
    snapshot = config["revision"]
    for domain in sorted({domain for _, domain in requested}):
        try:
            chunks = load_chunks(root, config, domain)
        except (OSError, ValueError, EOFError, KeyError, TypeError, zlib.error) as exc:
            logger.warning("Corpus unavailable for %s: %s", domain, exc)
            continue
        if ("bm25", domain) in requested:
            try:
                searchers["bm25", domain] = BM25PageSearcher(
                    domain, snapshot, chunks, config["baselines"]
                )
            except (
                KeyError,
                TypeError,
                ValueError,
                re.error,
                SearchUnavailable,
            ) as exc:
                logger.warning("BM25 unavailable for %s: %s", domain, exc)
        if encoder is not None and ("bge", domain) in requested:
            try:
                searchers["bge", domain] = BGEPageSearcher(
                    domain,
                    snapshot,
                    chunks,
                    encoder.index(domain, chunks),
                    encoder.encode_query,
                )
            except (OSError, RuntimeError, ValueError, SearchUnavailable) as exc:
                logger.warning("BGE index unavailable for %s: %s", domain, exc)

    logger.info("Loaded %d of %d search indexes", len(searchers), len(requested))
    yield SearchRegistry(configuration, searchers, bge_model_id=_bge_model_id(config))
