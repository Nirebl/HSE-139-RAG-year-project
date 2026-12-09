import gzip
import hashlib
import json
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

from src.dl_retrieval.data import Chunk, Question, Snapshot, load_snapshot
from src.dl_retrieval.evaluation import evaluate
from src.dl_retrieval.metrics import RankingMetric, select_metrics
from src.dl_retrieval.splits import build_manifest


def question(number, domain="docs", title=None, targets=None):
    return Question(
        f"{domain}:{number}", domain, title or f"topic {number}", "query text", "",
        (f"{domain}:a",) if targets is None else targets,
    )


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "id": 123,
            "site": "test-site",
            "domain": "docs",
            "title": "About API_v2",
            "body_text": "See https://example.com/gold and use a list.",
            "code": 'open("https://example.com/code")\n    value = 2',
            "targets": ["a"],
            "answer_html": "ANSWER_TOKEN",
            "target_urls": ["https://example.com/gold"],
        }
        self.pages = [{
            "slug": "a", "url": "https://example.com/docs/a", "title": "Guide",
            "chunks": [{"section": "Guide", "text": "Steps"}, {"section": "Syntax", "text": "API"}],
        }]

    def read(self, rows, *, bad_digest=False):
        data = {
            "sources/questions.jsonl": b"\n".join(json.dumps(row).encode() for row in rows),
            "sources/docs-corpus.json.gz": gzip.compress(json.dumps({"pages": self.pages}).encode()),
        }
        config = {
            "revision": "a" * 40,
            "data_directory": "sources",
            "questions_sha256": hashlib.sha256(data["sources/questions.jsonl"]).hexdigest(),
            "corpora_sha256": {"docs": hashlib.sha256(data["sources/docs-corpus.json.gz"]).hexdigest()},
        }
        if bad_digest:
            config["questions_sha256"] = "0" * 64

        def fake_git(command, **kwargs):
            self.assertEqual(command[:2], ["git", "show"])
            revision, path = command[-1].split(":", 1)
            self.assertEqual(revision, config["revision"])
            return CompletedProcess(command, 0, stdout=data[path], stderr=b"")

        with patch("src.dl_retrieval.data.subprocess.run", side_effect=fake_git):
            return load_snapshot(config, Path("."))

    def test_feature_fields_and_stable_chunk_ids(self):
        snapshot = self.read([self.row])
        record = snapshot.questions["test-site:123"]
        self.assertEqual(record.targets, ("docs:a",))
        self.assertEqual(record.query, 'About API_v2\nSee   and use a list.\nopen(" ")\n    value = 2')
        self.assertEqual(snapshot.chunks["docs"], (
            Chunk("docs:a#0", "docs:a", "Guide. Steps"),
            Chunk("docs:a#1", "docs:a", "Guide Syntax. API"),
        ))

    def test_rejects_bad_hash_duplicate_question_and_no_labels(self):
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.read([self.row], bad_digest=True)
        with self.assertRaisesRegex(ValueError, "Duplicate question ID"):
            self.read([self.row, self.row])
        with self.assertRaisesRegex(ValueError, "at least one labeled page"):
            self.read([{**self.row, "targets": []}])

    def test_rejects_duplicate_pages_and_target_labels(self):
        with self.assertRaisesRegex(ValueError, "Duplicate target"):
            self.read([{**self.row, "targets": ["a", "a"]}])
        self.pages += self.pages.copy()
        with self.assertRaisesRegex(ValueError, "Duplicate page"):
            self.read([self.row])


class SplitTests(unittest.TestCase):
    def test_group_integrity_domain_sizes_and_reproducibility(self):
        topics = (
            "configure asynchronous handlers", "GPU memory overflow", "TLS authentication",
            "compute a median", "array broadcasting", "reset the mailbox", "rediscover printers",
            "custom numbering", "triangular mesh", "conditional rendering",
        )
        data = [question(i, domain, title) for domain in ("a", "b") for i, title in enumerate(topics)]
        data[1] = question(1, "a", topics[0].upper())
        data[11] = question(1, "b", "Configure asynchronous handler")
        chunks = {d: (Chunk(f"{d}:a#0", f"{d}:a", "First"),) for d in ("a", "b")}
        config = {
            "split": {
                "seed": 42, "weights": {"train": 70, "validation": 15, "test": 15},
                "query_similarity": 0.8, "title_similarity": 0.65,
                "linked_questions": [["a:0", "a:5"]],
            },
            "evaluation": {},
        }
        forward = Snapshot("revision", {}, {q.id: q for q in data}, chunks)
        reverse = Snapshot("revision", {}, {q.id: q for q in reversed(data)}, chunks)
        manifest = build_manifest(forward, config)
        self.assertEqual(manifest, build_manifest(reverse, config))
        self.assertEqual({qid for ids in manifest["splits"].values() for qid in ids}, forward.questions.keys())
        self.assertEqual(manifest["groups"]["a:0"], ["a:0", "a:1", "a:5", "b:0", "b:1", "b:5"])
        self.assertEqual(manifest["summary"]["train"]["domain_questions"], {"a": 7, "b": 7})
        self.assertTrue(all(info["questions"] and all(info["domain_questions"].values())
                            for info in manifest["summary"].values()))
        self.assertTrue(all(pair["questions"] == pair["groups"] == 0
                            for pair in manifest["overlaps"].values()))
        self.assertTrue(all(pair["target_pages"] == 2 for pair in manifest["overlaps"].values()))


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.ids = [f"docs:p{i:02}" for i in range(1, 13)]
        chunks = [Chunk(f"{page}#0", page, "text") for page in self.ids]
        chunks.insert(3, Chunk(f"{self.ids[1]}#1", self.ids[1], "another text"))
        self.scores = {chunk.id: 12 - i for i, chunk in enumerate(chunks) if not chunk.id.endswith("#1")}
        self.scores[f"{self.ids[1]}#0"] = -4
        self.scores[f"{self.ids[1]}#1"] = self.scores[f"{self.ids[0]}#0"]
        self.q1 = question(1, targets=(self.ids[1], self.ids[5], "docs:unavailable"))
        self.q2 = question(2, targets=(self.ids[10],))
        self.q3 = question(3, targets=("docs:unavailable",))
        self.snapshot = Snapshot(
            "revision", {}, {q.id: q for q in (self.q1, self.q2, self.q3)},
            {"docs": tuple(chunks), "other": (Chunk("other:a#0", "other:a", "another domain"),)},
        )

    def test_page_max_ties_multitarget_cutoffs_and_macro_mean(self):
        result = evaluate(self.snapshot, [self.q1.id, self.q2.id, self.q3.id], {
            self.q1.id: self.scores, self.q2.id: self.scores, self.q3.id: {},
        })
        first = result.queries[self.q1.id]
        self.assertEqual(first.top_pages, tuple(self.ids[:10]))
        self.assertEqual(first.first_relevant_rank_at_10, 2)
        self.assertEqual(first.missing_targets, ("docs:unavailable",))
        self.assertIsNone(result.queries[self.q2.id].first_relevant_rank_at_10)
        self.assertEqual(result.queries[self.q3.id].top_pages, ())
        self.assertEqual(result.metrics, {
            "MRR@10": 1 / 6, "Hit@5": 1 / 3, "Recall@5": 1 / 9, "Recall@10": 2 / 9,
        })

    def test_all_missing_targets_are_a_zero_with_full_ranking(self):
        result = evaluate(self.snapshot, [self.q3.id], {self.q3.id: self.scores})
        self.assertEqual(result.queries[self.q3.id].missing_targets, self.q3.targets)
        self.assertEqual(tuple(result.metrics.values()), (0, 0, 0, 0))

    def test_metric_switch_uses_same_ranker_with_the_requested_cutoff(self):
        hits = RankingMetric(12, lambda pages, targets: float(not targets.isdisjoint(pages)))
        selected = select_metrics("FixtureHit@12", [], {"FixtureHit@12": hits})
        result = evaluate(self.snapshot, [self.q2.id], {self.q2.id: self.scores}, metrics=selected)
        self.assertEqual(result.queries[self.q2.id].top_pages, tuple(self.ids))
        self.assertEqual(result.queries[self.q2.id].rr_at_10, 0.0)
        self.assertEqual(result.metrics, {"FixtureHit@12": 1.0})
        self.assertEqual(result.metrics_by_question, {self.q2.id: {"FixtureHit@12": 1.0}})
        self.assertEqual(list(select_metrics("Recall@10", ["MRR@10"])), ["Recall@10", "MRR@10"])
        with self.assertRaisesRegex(ValueError, "must be distinct"):
            select_metrics("MRR@10", ["MRR@10"])

    def test_metric_switch_preserves_zero_for_empty_rankings_and_unavailable_targets(self):
        custom = {"Fixture": RankingMetric(10, lambda pages, targets: 1.0)}
        result = evaluate(
            self.snapshot, [self.q1.id, self.q3.id],
            {self.q1.id: {}, self.q3.id: self.scores}, metrics=custom,
        )
        self.assertEqual(result.metrics, {"Fixture": 0.0})

    def test_rejects_foreign_chunks_incomplete_batches_and_nonfinite_scores(self):
        for scores, message in (
            ({**self.scores, "other:a#0": 1}, "exactly the question's domain"),
            ({next(iter(self.scores)): 1}, "exactly the question's domain"),
            ({**self.scores, next(iter(self.scores)): float("nan")}, "Nonfinite"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                evaluate(self.snapshot, [self.q1.id], {self.q1.id: scores})
        with self.assertRaisesRegex(ValueError, "requested snapshot question IDs"):
            evaluate(self.snapshot, [self.q1.id], {self.q2.id: self.scores})
        with self.assertRaisesRegex(ValueError, "unique question IDs"):
            evaluate(self.snapshot, [self.q1.id, self.q1.id], {self.q1.id: self.scores})


if __name__ == "__main__":
    unittest.main()
