import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from src.dl_retrieval.data import Question, Snapshot
from src.dl_retrieval.final_evaluation import main, select_error_cases


class FinalEvaluationTests(unittest.TestCase):
    def test_stratified_selection_is_deterministic_and_fills_each_domain(self):
        cases = {
            "a:1": (1, 2), "a:2": (None, 2), "a:3": (2, None),
            "a:4": (None, None), "a:5": (2, 1),
            "b:1": (None, None), "b:2": (None, None), "b:3": (None, None),
            "train:1": (1, 1),
        }
        questions = {
            qid: Question(qid, qid.split(":")[0], "title", "", "", ("p",))
            for qid in cases
        }
        methods = {
            name: {"queries": {
                qid: {"first_relevant_rank_at_10": pair[index], "top_pages": ["p", "q", "r"]}
                for qid, pair in cases.items()
            }}
            for index, name in enumerate(("trained", "frozen"))
        }
        policy = {"trained": "trained", "frozen": "frozen", "examples_per_domain": 4, "seed": 42}
        ids = [qid for qid in cases if qid != "train:1"]
        snapshot = Snapshot("rev", {}, questions, {"a": (), "b": ()})
        selected = select_error_cases(snapshot, ids, methods, policy)
        self.assertEqual(selected, select_error_cases(snapshot, list(reversed(ids)), methods, policy))
        self.assertEqual(
            [row["category"] for row in selected if row["domain"] == "a"],
            ["both_hit", "trained_only", "frozen_only", "both_miss"],
        )
        self.assertEqual(len([row for row in selected if row["domain"] == "b"]), 3)
        self.assertNotIn("train:1", [row["question_id"] for row in selected])

    def test_existing_final_result_blocks_a_second_evaluation(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "existing.json"
            path.write_text("{}", encoding="utf-8")
            with (
                patch("src.dl_retrieval.final_evaluation.RESULT_PATH", path),
                patch("sys.argv", ["final_evaluation", "evaluate"]),
                redirect_stderr(StringIO()) as errors,
            ):
                with self.assertRaises(SystemExit) as failure:
                    main()
            self.assertEqual(failure.exception.code, 2)
            self.assertIn("already present", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
