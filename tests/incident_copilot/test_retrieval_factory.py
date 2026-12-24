import gzip
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from incident_copilot import main
from incident_copilot.application.search import SearchService
from incident_copilot.domain.exceptions import SearchUnavailable
from incident_copilot.domain.search import SearchRequest
from incident_copilot.infrastructure.retrieval import bge, factory
from incident_copilot.infrastructure.retrieval.corpus import load_chunks, load_config


@pytest.fixture
def corpus(tmp_path):
    cfg = load_config(bge.ROOT)
    directory = tmp_path / cfg["data_directory"]
    directory.mkdir(parents=True)
    for domain in cfg["corpora_sha256"]:
        pages = [
            {
                "slug": f"page-{n}",
                "title": f"Page {n}",
                "url": f"https://example.org/{domain}/{n}",
                "chunks": [{"section": f"Page {n}", "text": text}],
            }
            for n, text in enumerate(["first long passage", "second", "third passage"])
        ]
        data = gzip.compress(json.dumps({"pages": pages}).encode())
        (directory / f"{domain}-corpus.json.gz").write_bytes(data)
        cfg["corpora_sha256"][domain] = hashlib.sha256(data).hexdigest()
    (tmp_path / "config").mkdir()
    (tmp_path / "config/dl_retrieval.json").write_text(json.dumps(cfg))
    return cfg


@pytest.fixture
def encode(monkeypatch):
    def vectors(model, tokenizer, texts, settings, device, *, queries):
        assert device == "cpu"
        return np.array(
            [[1, 0] if "first" in text else [0, 1] for text in texts],
            dtype=np.float32,
        )

    mock = Mock(side_effect=vectors)
    model = SimpleNamespace(config=SimpleNamespace(hidden_size=2))
    dependencies = {
        "torch": SimpleNamespace(device=str),
        "dl_retrieval.bge": SimpleNamespace(
            load_bge=lambda *_: (None, model), frozen_embeddings=mock
        ),
    }
    monkeypatch.setattr(bge, "import_module", dependencies.__getitem__)
    monkeypatch.setattr(bge, "version", lambda _: "test-version")
    return mock


def test_cache_order_reuse_corruption_and_invalidation(tmp_path, corpus, encode):
    chunks = load_chunks(tmp_path, corpus, "qgis")
    encoder = bge.FrozenBGE(tmp_path, corpus)
    first = encoder.index("qgis", chunks)
    assert first.tolist() == [[1, 0], [0, 1], [0, 1]]
    assert np.array_equal(first, bge.FrozenBGE(tmp_path, corpus).index("qgis", chunks))
    assert encode.call_count == 1
    cache = next(tmp_path.rglob("qgis-*.npz"))
    cache.write_bytes(b"truncated")
    assert np.array_equal(first, encoder.index("qgis", chunks))
    np.savez(cache, embeddings=first, key="stale")
    assert np.array_equal(first, encoder.index("qgis", chunks))
    assert encode.call_count == 3
    with np.load(cache) as archive:
        key = archive["key"]
    np.savez(cache, embeddings=np.zeros_like(first), key=key)
    assert np.array_equal(first, encoder.index("qgis", chunks))
    with ZipFile(cache) as archive:
        key_bytes = archive.read("key.npy")
    with ZipFile(cache, "w") as archive:
        archive.writestr("key.npy", key_bytes)
        archive.writestr("embeddings.npy", b"broken")
    assert np.array_equal(first, encoder.index("qgis", chunks))
    encode.reset_mock()
    changes = {"max_length": 128, "revision": "new-version", "query_prefix": "new: "}
    for field, value in changes.items():
        corpus["baselines"]["bge"][field] = value
        bge.FrozenBGE(tmp_path, corpus).index("qgis", chunks)
    assert encode.call_count == 3
    corpus["revision"] = "new-snapshot"
    bge.FrozenBGE(tmp_path, corpus).index("qgis", chunks)
    assert encode.call_count == 4


def test_missing_weights_preserve_bm25(tmp_path, corpus, monkeypatch):
    monkeypatch.setattr(factory, "FrozenBGE", Mock(side_effect=FileNotFoundError()))
    with factory.load_search(tmp_path) as registry:
        assert not registry.status().indexes_ready
        service = SearchService(registry)
        assert service.search(SearchRequest("first", "blender", 1, "bm25")).results
        for pipeline in (None, "bge", "hybrid"):
            with pytest.raises(SearchUnavailable):
                service.search(SearchRequest("first", "blender", 1, pipeline))


@pytest.mark.parametrize(
    ("invalid", "available"),
    [
        ({"bge": None}, "bm25"),
        ({"token_pattern": "("}, "bge"),
        ({"bm25": None}, "bge"),
        ({"bm25": {"k1": -1, "b": 1, "epsilon": 0}}, "bge"),
    ],
)
def test_invalid_settings_are_isolated(tmp_path, corpus, encode, invalid, available):
    corpus["baselines"].update(invalid)
    (tmp_path / "config/dl_retrieval.json").write_text(json.dumps(corpus))
    with factory.load_search(tmp_path) as registry:
        pipelines = registry.configuration.pipelines
        assert {p.id for p in pipelines if registry.is_pipeline_ready(p)} == {available}


def test_bad_domain_does_not_break_other_indexes(tmp_path, corpus, encode):
    (tmp_path / corpus["data_directory"] / "blender-corpus.json.gz").write_bytes(b"x")
    with pytest.raises(ValueError, match="checksum"):
        load_chunks(tmp_path, corpus, "blender")
    with factory.load_search(tmp_path) as registry:
        assert not registry.status().indexes_ready
        service = SearchService(registry)
        with pytest.raises(SearchUnavailable):
            service.search(SearchRequest("first", "blender", 1))
        result = service.search(SearchRequest("first", "qgis", 3, "hybrid"))
        assert result.snapshot_id == corpus["revision"]
        assert result.results[0].page_id == "qgis:page-0"


def test_invalid_snapshot_and_query_failure(tmp_path, corpus, encode):
    encoder = bge.FrozenBGE(tmp_path, corpus)
    encode.side_effect = RuntimeError("Internal model failure")
    with pytest.raises(SearchUnavailable, match="encoding"):
        encoder.encode_query("foo")
    (tmp_path / "config/dl_retrieval.json").write_text("{}")
    with pytest.raises(SearchUnavailable, match="configuration"):
        with factory.load_search(tmp_path):
            pytest.fail("Bad configuration was accepted")


def test_index_reuse_in_app(tmp_path, corpus, encode, settings, monkeypatch):
    monkeypatch.setattr(main, "load_search", lambda: factory.load_search(tmp_path))
    config = settings.model_copy(
        update={"allow_development_storage": False, "search_enabled": True}
    )
    with TestClient(main.create_app(config)) as client:
        catalogue = client.get("/models").json()
        assert all(p["ready"] for p in catalogue["pipelines"])
        info = client.get("/info").json()
        assert info["model"]["id"] == corpus["baselines"]["bge"]["model_id"]
        assert info["pipelines"] == catalogue["pipelines"]
        assert encode.call_count == len(corpus["corpora_sha256"])
        encode.reset_mock()
        service = SearchService(client.app.state.resources.search_registry)
        for pipeline in ("bge", "hybrid"):
            result = service.search(SearchRequest("first", "blender", 3, pipeline))
            assert result.results[0].snippet == "first long passage"
        assert encode.call_count == 2
        assert all(call.kwargs["queries"] for call in encode.call_args_list)

    encode.reset_mock()
    disabled = config.model_copy(update={"search_enabled": False})
    with TestClient(main.create_app(disabled)) as client:
        catalogue = client.get("/models").json()
        assert not any(p["ready"] for p in catalogue["pipelines"])
        info = client.get("/info").json()
        assert info["model"]["id"] == corpus["baselines"]["bge"]["model_id"]
        assert info["pipelines"] == catalogue["pipelines"]
        assert client.get("/live").status_code == 200
        assert client.get("/health").status_code == 503
        encode.assert_not_called()
