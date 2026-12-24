import json
import unittest
from unittest.mock import patch

from src.dl_retrieval.augmentation import apply_variant, build_audit, plan_edits
from src.dl_retrieval.data import Question, Snapshot


class AugmentationTests(unittest.TestCase):
    def setUp(self):
        self.html = (
            "<p>I am trying to use <code>because</code> and <code>qgis.core.QgsProject</code> "
            "in QGIS 3.44. perhaps this works.</p><pre><code>could = 3.44</code></pre>"
        )
        self.question = Question(
            "gis:1", "qgis", "How do I open an API in QGIS?",
            "I am trying to use  because  and  qgis.core.QgsProject  in QGIS 3.44. perhaps this works.",
            "could = 3.44", ("qgis:a",),
        )

    def test_separate_and_combined_edits_preserve_inline_code_names_and_labels(self):
        edits = plan_edits(self.question, self.html, 42)
        self.assertEqual(edits, plan_edits(self.question, self.html, 42))
        self.assertEqual([edit.kind for edit in edits], ["paraphrase", "typo"])
        self.assertEqual(edits[1].before, "perhaps")
        paraphrase = apply_variant(self.question, edits, "paraphrase")
        typo = apply_variant(self.question, edits, "typo")
        combined = apply_variant(self.question, edits, "combined")
        self.assertEqual(paraphrase.title, "How can I open an API in QGIS?")
        self.assertEqual(paraphrase.body_text, self.question.body_text)
        self.assertEqual(typo.title, self.question.title)
        self.assertEqual(combined.title, paraphrase.title)
        self.assertEqual(combined.body_text, typo.body_text)
        self.assertNotEqual(combined.body_text, self.question.body_text)
        for variant in (paraphrase, typo, combined):
            self.assertIn("because  and  qgis.core.QgsProject  in QGIS 3.44.", variant.body_text)
            self.assertEqual(variant.code, self.question.code)
            self.assertEqual(variant.id, self.question.id)
            self.assertEqual(variant.domain, self.question.domain)
            self.assertEqual(variant.targets, self.question.targets)

    def test_protected_only_text_falls_back_to_original(self):
        question = Question(
            "q:1", "docs", 'Call "How do I" in Matplotlib',
            "could  https://example.test/where foo(before) [before] where.next Python 3.12",
            "return 'another'", ("docs:a",),
        )
        html = "<code>could</code> https://example.test/where foo(before) [before] where.next Python 3.12"
        self.assertEqual(plan_edits(question, html, 42), [])
        self.assertEqual(apply_variant(question, [], "combined"), question)
        with self.assertRaisesRegex(ValueError, "did not reconstruct"):
            plan_edits(question, "", 42)

    def test_audit_reads_only_train_html_and_records_actual_coverage(self):
        path = "snapshot/questions.jsonl"
        heldout = Question("gis:2", "qgis", "Test", "", "", ("qgis:b",))
        snapshot = Snapshot("rev", {path: "digest"}, {"gis:1": self.question, "gis:2": heldout}, {})
        split = {
            "splits": {"train": ["gis:1"], "validation": ["gis:2"], "test": []},
            "snapshot": {"revision": "rev", "sha256": {path: "digest"}},
        }
        config = {
            "data_directory": "snapshot", "baselines": {"manifest_sha256": "split"},
            "augmentation": {"seed": 42, "variants": ["paraphrase", "typo", "combined"]},
        }
        rows = [
            {"site": "gis", "id": 2},
            {"site": "gis", "id": 1, "body_html": self.html, "answer_html": "ANSWER_TOKEN"},
        ]
        payload = "\n".join(map(json.dumps, rows)).encode()
        with patch("src.dl_retrieval.augmentation._read_blob", return_value=payload):
            audit, plans = build_audit(snapshot, split, config)
        self.assertEqual(set(plans), {"gis:1"})
        self.assertEqual(audit["both_edits_questions"], 1)
        self.assertEqual({row["changed_fraction"] for row in audit["coverage"].values()}, {1.0})
        self.assertNotIn("ANSWER_TOKEN", json.dumps(audit))


if __name__ == "__main__":
    unittest.main()
