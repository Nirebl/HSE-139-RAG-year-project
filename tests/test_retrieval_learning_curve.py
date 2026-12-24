import json
import tempfile
import unittest
from pathlib import Path

from src.dl_retrieval.data import Question, Snapshot
from src.dl_retrieval.subsets import nested_train_ids, read_subsets, subset_manifest


class LearningCurveTests(unittest.TestCase):
    def setUp(self):
        questions = {
            f"{domain}:{i:02}": Question(f"{domain}:{i:02}", domain, "query", "", "", (f"{domain}:a",))
            for domain, size in (("x", 20), ("y", 21)) for i in range(size)
        }
        self.train = sorted(questions)
        questions["heldout"] = Question("heldout", "y", "validation", "", "", ("y:b",))
        self.snapshot = Snapshot("rev", {}, questions, {})
        self.groups = {"group": ["x:00", "x:03", "y:04"]}
        self.splits = {"splits": {"train": self.train}, "groups": self.groups}
        self.config = {
            "learning_curve": {"seed": 42, "percentages": [10, 25, 50, 100], "full_run": "reference"},
            "training": {"batch_size": 4, "epochs": 3},
            "baselines": {"manifest_sha256": "frozen"},
        }

    def test_subsets_are_nested_deterministic_domain_aware_and_group_atomic(self):
        selected = nested_train_ids(self.snapshot, self.train, self.groups, [10, 25, 50, 100], 42)
        self.assertEqual(selected, nested_train_ids(
            self.snapshot, list(reversed(self.train)), self.groups, [10, 25, 50, 100], 42,
        ))
        self.assertEqual(selected[100], self.train)
        group = set(self.groups["group"])
        previous = set()
        for ids in selected.values():
            members = set(ids)
            self.assertLess(previous, members)
            self.assertNotIn("heldout", members)
            self.assertEqual({self.snapshot.questions[qid].domain for qid in ids}, {"x", "y"})
            self.assertTrue(group <= members or group.isdisjoint(members))
            previous = members
        with self.assertRaisesRegex(ValueError, "training boundary"):
            nested_train_ids(self.snapshot, self.train, {"bad": ["x:01", "heldout"]}, [10, 100], 42)

    def test_frozen_manifest_validates_ids_and_preserves_step_budget(self):
        fixture = subset_manifest(self.snapshot, self.splits, self.config)
        full = fixture["subsets"]["100"]
        self.assertEqual(full["positive_pairs"], 41)
        self.assertEqual(full["steps_per_epoch"], 11)
        self.assertEqual(full["steps"], 33)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "subsets.json"
            path.write_text(json.dumps(fixture), encoding="utf-8")
            data, digest = read_subsets(path, self.snapshot, self.splits, self.config)
            self.assertEqual(data["100"]["question_ids"], self.train)
            self.assertEqual(len(digest), 64)
            fixture["subsets"]["10"]["question_ids"].append("heldout")
            path.write_text(json.dumps(fixture), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "differ from the frozen inputs"):
                read_subsets(path, self.snapshot, self.splits, self.config)


if __name__ == "__main__":
    unittest.main()
