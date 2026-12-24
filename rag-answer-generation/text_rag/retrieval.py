import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModel, AutoTokenizer

from src.dl_retrieval.bge import frozen_embeddings, load_bge
from src.dl_retrieval.data import ROOT
from src.dl_retrieval.hybrid import weighted_fusion
from src.dl_retrieval.hybrid_extended import aggregate_pages
from .data import digest, file_hash


class Retriever:
    def __init__(self, snapshot, config, settings, dense=True):
        self.snapshot = snapshot
        self.config = config
        self.settings = settings
        self.bge = {**config["baselines"]["bge"], "batch_size": settings["batch_size"]}
        self.device = torch.device(settings["device"])
        if self.device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable; set retrieval.device to cpu")
        analyzer = TfidfVectorizer(token_pattern=config["baselines"]["token_pattern"]).build_analyzer()
        self.analyzer = analyzer
        self.indexes = {}
        self.model = None
        checkpoint = settings.get("checkpoint")
        self.identity = {"kind": "fine_tuned" if checkpoint else "frozen"}
        if dense:
            directory = ROOT / (checkpoint or self.bge["local_directory"])
            self.identity.update({
                "directory": str(directory.relative_to(ROOT)) if directory.is_relative_to(ROOT) else str(directory),
                "weights_sha256": file_hash(directory / "model.safetensors"),
                "config_sha256": file_hash(directory / "config.json"),
            })
            if checkpoint:
                for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"):
                    if file_hash(ROOT / self.bge["local_directory"] / name) != self.bge["sha256"][name]:
                        raise ValueError(f"BGE tokenizer checksum mismatch: {name}")
                self.tokenizer = AutoTokenizer.from_pretrained(ROOT / self.bge["local_directory"], local_files_only=True)
                self.model = AutoModel.from_pretrained(
                    directory, local_files_only=True, use_safetensors=True,
                    add_pooling_layer=False, dtype=torch.float32,
                ).to(self.device)
            else:
                self.tokenizer, self.model = load_bge(self.bge, self.device)
        for domain, chunks in snapshot.chunks.items():
            texts = [chunk.text for chunk in chunks]
            pages, inverse = np.unique([chunk.page_id for chunk in chunks], return_inverse=True)
            index = {
                "chunks": chunks, "pages": pages, "inverse": inverse,
                "bm25": BM25Okapi([analyzer(text) for text in texts], **config["baselines"]["bm25"]),
            }
            if dense:
                identity = {
                    "model": self.identity, "texts": digest(texts), "settings": self.bge,
                    "torch": torch.__version__, "device": str(self.device),
                    "transformers": version("transformers"), "numpy": np.__version__,
                    "encoder": file_hash(ROOT / "src/dl_retrieval/bge.py"),
                }
                cache = ROOT / "data/cache/text-rag" / f"{domain}-{digest(identity)}.npy"
                if cache.exists():
                    embeddings = np.load(cache, allow_pickle=False)
                else:
                    print(f"Encoding {domain}: {len(chunks)} chunks", flush=True)
                    embeddings = frozen_embeddings(self.model, self.tokenizer, texts, self.bge, self.device, queries=False)
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    np.save(cache, embeddings, allow_pickle=False)
                if embeddings.shape != (len(chunks), self.model.config.hidden_size) or not np.isfinite(embeddings).all():
                    raise ValueError(f"Invalid embeddings cache: {cache}")
                index["embeddings"] = embeddings
            self.indexes[domain] = index

    def search(self, query, domain, methods):
        start = time.perf_counter()
        index = self.indexes[domain]
        bm25 = index["bm25"].get_scores(sorted(set(self.analyzer(query))))[None, :]
        matrices = {"bm25": bm25}
        if {"bge", "hybrid"} & set(methods):
            encoded = frozen_embeddings(self.model, self.tokenizer, [query], self.bge, self.device, queries=True)
            matrices["bge"] = encoded @ index["embeddings"].T
            matrices["hybrid"] = weighted_fusion(bm25, matrices["bge"], self.settings["hybrid_alpha"])
        page_matrices = {
            name: aggregate_pages(matrix, index["inverse"], len(index["pages"]))[0]
            for name, matrix in matrices.items()
        }
        if "hybrid" in matrices:
            page_matrices["hybrid"] = weighted_fusion(
                page_matrices["bm25"][None, :], page_matrices["bge"][None, :],
                self.settings["hybrid_alpha"],
            )[0]
        result = {}
        for method in methods:
            if method == "no_retrieval":
                result[method] = {"pages": [], "chunks": []}
                continue
            scores = page_matrices[method]
            page_order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), index["pages"][i]))
            result[method] = {
                "pages": [{"page_id": str(index["pages"][i]), "score": float(scores[i])} for i in page_order[:10]],
                "chunks": [
                    {"chunk_id": chunk.id, "page_id": chunk.page_id, "score": float(score)}
                    for chunk, score in zip(index["chunks"], matrices[method][0], strict=True)
                ],
            }
        return result, time.perf_counter() - start
