import random
import unittest
from contextlib import redirect_stderr
from io import StringIO
from unittest.mock import patch

import torch

from src.dl_retrieval.data import Chunk, Question, Snapshot
from src.dl_retrieval.training import (
    PositivePair,
    contrastive_loss,
    epoch_batches,
    excluded_negatives,
    known_positive_pages,
    main,
    select_positive_pairs,
)


class PositivePairTests(unittest.TestCase):
    def setUp(self):
        questions = {
            "q1": Question("q1", "docs", "array", "", "", ("docs:a", "docs:b")),
            "q2": Question("q2", "docs", "spline", "", "", ("docs:c",)),
            "heldout": Question("heldout", "docs", "held-out text", "", "", ("docs:d",)),
        }
        chunks = (
            Chunk("docs:a#0", "docs:a", "shape mesh"),
            Chunk("docs:a#2", "docs:a", "array"),
            Chunk("docs:a#1", "docs:a", "array"),
            Chunk("docs:b#0", "docs:b", "angle"),
            Chunk("docs:c#0", "docs:c", "spline"),
            Chunk("docs:d#0", "docs:d", "held-out text"),
        )
        self.snapshot = Snapshot("rev", {}, questions, {"docs": chunks})

    def test_best_chunk_per_train_target_and_stable_tie(self):
        expected = [
            PositivePair("q1", "docs:a", "docs:a#1"),
            PositivePair("q1", "docs:b", "docs:b#0"),
            PositivePair("q2", "docs:c", "docs:c#0"),
        ]
        self.assertEqual(select_positive_pairs(self.snapshot, ["q1", "q2"], r"(?u)\b\w+\b"), expected)

    def test_group_union_masks_alternative_known_pages_and_repeated_chunks(self):
        known = known_positive_pages(self.snapshot, ["q1", "q2"], {"group": ["q1", "q2"]})
        self.assertEqual(known["q1"], {"docs:a", "docs:b", "docs:c"})
        self.assertEqual(known["q1"], known["q2"])
        pairs = [
            PositivePair("q1", "docs:a", "docs:a#1"),
            PositivePair("q2", "docs:c", "docs:c#0"),
            PositivePair("q1", "docs:b", "docs:b#0"),
        ]
        self.assertTrue(torch.equal(excluded_negatives(pairs, known), ~torch.eye(3, dtype=torch.bool)))
        with self.assertRaisesRegex(ValueError, "crosses the training boundary"):
            known_positive_pages(self.snapshot, ["q1", "q2"], {"group": ["q1", "heldout"]})


class OptimizationTests(unittest.TestCase):
    def test_masked_logits_have_zero_gradient_in_symmetric_loss(self):
        queries = torch.eye(3)
        passages = torch.nn.Parameter(torch.eye(3) * 0.1)
        pairs = [PositivePair("q1", "p1", "c1"), PositivePair("q2", "p2", "c2"), PositivePair("q3", "p3", "c3")]
        known = {"q1": frozenset({"p1", "p2"}), "q2": frozenset({"p2"}), "q3": frozenset({"p3"})}
        mask = excluded_negatives(pairs, known)
        self.assertTrue(mask[0, 1])
        self.assertFalse(mask[1, 0])
        self.assertFalse(mask.diagonal().any())
        before = passages.detach().clone()
        optimizer = torch.optim.AdamW([passages], lr=0.01)
        loss = contrastive_loss(queries, passages, mask, 0.05)
        loss.backward()
        self.assertTrue(loss.isfinite())
        self.assertTrue(passages.grad.isfinite().all())
        self.assertEqual(passages.grad[1, 0].item(), 0.0)
        self.assertGreater(passages.grad[0, 1].item(), 0.0)
        optimizer.step()
        self.assertFalse(torch.equal(before, passages))

    def test_batching_is_seeded_domain_local_and_rebalances_singletons(self):
        questions = [
            Question(f"{domain}:{i}", domain, "query", "", "", (f"{domain}:a",))
            for domain in ("a", "b") for i in range(5)
        ]
        snapshot = Snapshot("rev", {}, {q.id: q for q in questions}, {})
        pairs = [PositivePair(q.id, q.targets[0], f"{q.targets[0]}#{i}") for i, q in enumerate(questions)]
        batches = list(epoch_batches(pairs, snapshot, 4, random.Random(42)))
        self.assertEqual(batches, list(epoch_batches(pairs, snapshot, 4, random.Random(42))))
        self.assertCountEqual([pair for batch in batches for pair in batch], pairs)
        self.assertEqual(sorted(len(batch) for batch in batches), [2, 2, 3, 3])
        self.assertTrue(all(len({snapshot.questions[p.question_id].domain for p in batch}) == 1
                            for batch in batches))

    def test_explicit_run_flag_allows_provisional_metric_without_changing_status(self):
        argv = ["training", "--seed", "42", "--device", "cpu", "--run-id", "test-provisional"]
        with patch("sys.argv", argv), redirect_stderr(StringIO()) as errors:
            with self.assertRaises(SystemExit) as failure:
                main()
            self.assertEqual(failure.exception.code, 2)
            self.assertIn("explicit provisional authorization", errors.getvalue())
        with (
            patch("sys.argv", [*argv, "--allow-provisional-metric"]),
            patch("src.dl_retrieval.training.load_snapshot", side_effect=RuntimeError("ready to load data")) as read,
        ):
            with self.assertRaisesRegex(RuntimeError, "ready to load data"):
                main()
            self.assertEqual(read.call_args.args[0]["metric_selection"]["status"], "provisional")


if __name__ == "__main__":
    unittest.main()
