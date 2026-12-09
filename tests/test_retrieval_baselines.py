import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from src.dl_retrieval.baselines import lexical_scores, run_baselines, validation_ids
from src.dl_retrieval.bge import frozen_embeddings
from src.dl_retrieval.data import Chunk, Question, Snapshot


LEXICAL = {
    "token_pattern": r"(?u)\b\w+\b",
    "bm25": {"k1": 1.2, "b": 0.75, "epsilon": 0.25},
}


class BaselineTests(unittest.TestCase):
    def test_lexical_scores_rank_matching_documents_and_handle_unknown_terms(self):
        documents = ("x array plot", "triangle mesh", "point gallery")
        for matrix in lexical_scores(documents, ["x", "mesh mesh", "unseen"], LEXICAL):
            self.assertEqual(matrix.shape, (3, 3))
            self.assertEqual(matrix[0].argmax(), 0)
            self.assertEqual(matrix[1].argmax(), 1)
            np.testing.assert_array_equal(matrix[2], np.zeros(3))

    def test_validation_manifest_is_bound_to_the_snapshots_digest(self):
        question = Question("q:1", "docs", "x", "", "", ("docs:a",))
        snapshot = Snapshot("rev", {"source": "digest"}, {question.id: question}, {})
        manifest = {
            "snapshot": {"revision": "rev", "sha256": {"source": "digest"}},
            "splits": {"validation": ["q:1"], "test": ["q:2"]},
        }
        payload = json.dumps(manifest).encode()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "split.json"
            path.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            self.assertEqual(validation_ids(path, digest, snapshot), ["q:1"])
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                validation_ids(path, "wrong", snapshot)
            with self.assertRaisesRegex(ValueError, "another data snapshot"):
                validation_ids(path, digest, Snapshot("other", {}, snapshot.questions, {}))

    def test_frozen_encoder_batches_prefix_pooling_and_normalization(self):
        seen = []

        def tokenizer(texts, **options):
            seen.append((texts, options))
            return {"input_ids": torch.ones((len(texts), 2), dtype=torch.long)}

        class FakeEncoder(torch.nn.Module):
            def forward(self, input_ids):
                if self.training or torch.is_grad_enabled():
                    raise AssertionError("Expected frozen inference")
                tokens = torch.tensor([[3.0, 4.0], [100.0, 0.0]])
                return SimpleNamespace(last_hidden_state=tokens.repeat(input_ids.shape[0], 1, 1))

        settings = {"query_prefix": "find: ", "max_length": 8, "batch_size": 2}
        model = FakeEncoder()
        device = torch.device("cpu")
        queries = frozen_embeddings(model, tokenizer, ["a", "b", "c"], settings, device, queries=True)
        documents = frozen_embeddings(model, tokenizer, ["body"], settings, device, queries=False)
        self.assertEqual([texts for texts, _ in seen], [["find: a", "find: b"], ["find: c"], ["body"]])
        self.assertTrue(all(options == {
            "padding": True, "truncation": True, "max_length": 8, "return_tensors": "pt",
        } for _, options in seen))
        np.testing.assert_allclose(queries, np.tile([0.6, 0.8], (3, 1)))
        np.testing.assert_allclose(documents, [[0.6, 0.8]])

    def test_run_limits_scorers_to_validation_and_each_domain(self):
        questions = {
            "x:1": Question("x:1", "x", "plot", "", "", ("x:a",)),
            "y:1": Question("y:1", "y", "forest", "", "", ("y:a",)),
            "x:2": Question("x:2", "x", "held-out input", "", "", ("x:b",)),
        }
        chunks = {
            "x": (Chunk("x:a#0", "x:a", "plot"), Chunk("x:b#0", "x:b", "triangle")),
            "y": (Chunk("y:a#0", "y:a", "forest"), Chunk("y:b#0", "y:b", "garden")),
        }
        snapshot = Snapshot("rev", {}, questions, chunks)
        expected = {"plot": [1, 0], "triangle": [0, 1], "forest": [0, 1], "garden": [1, 0]}
        calls = []

        def encode(model, tokenizer, texts, settings, device, *, queries):
            calls.append((list(texts), queries))
            return np.array([expected[text] for text in texts])

        with (
            patch("src.dl_retrieval.baselines.load_bge", return_value=(None, None)),
            patch("src.dl_retrieval.baselines.frozen_embeddings", side_effect=encode),
        ):
            result = run_baselines(snapshot, ["x:1", "y:1"], {**LEXICAL, "bge": {}}, torch.device("cpu"))
        self.assertEqual(calls, [
            (["plot", "triangle"], False), (["plot"], True),
            (["forest", "garden"], False), (["forest"], True),
        ])
        for method in result["methods"].values():
            self.assertEqual(set(method["queries"]), {"x:1", "y:1"})
            self.assertEqual(set(method["queries"]["x:1"]["top_pages"]), {"x:a", "x:b"})
            self.assertEqual(set(method["queries"]["y:1"]["top_pages"]), {"y:a", "y:b"})
        self.assertEqual(result["methods"]["BGE frozen"]["metrics"]["MRR@10"], 1.0)


if __name__ == "__main__":
    unittest.main()
