import json

import pytest

from text_rag.context import citation_audit, messages, pack_context, render_context, truncate_question
from text_rag.evaluation import judge_messages, paired_interval, parse_judgment


class Tokenizer:
    def encode(self, text, **kwargs):
        return list(text.encode())

    def decode(self, tokens):
        return bytes(tokens).decode()


def fragment(page, index, section="section"):
    return {
        "chunk_id": f"{page}#{index}", "page_id": page, "index": index,
        "title": page, "url": f"https://example.com/{page}",
        "section": section, "text": f"content {page} {index}",
    }


def test_context_stays_within_domain_page_section_and_budget():
    fragments = {item["chunk_id"]: item for item in [fragment("a", 0), fragment("a", 1), fragment("a", 2, "other"), fragment("b", 0)]}
    ranking = {
        "pages": [{"page_id": "a", "score": 2}, {"page_id": "b", "score": 1}],
        "chunks": [{"chunk_id": key, "page_id": item["page_id"], "score": 10 if key == "a#1" else 0} for key, item in fragments.items()],
    }
    settings = {"max_tokens": 200, "chunks_per_page": 1, "neighbors": 1}
    context = pack_context(ranking, fragments, Tokenizer(), settings, top_pages=1)
    assert len(render_context(context).encode()) <= 200
    assert context[0]["chunk_ids"] == ["a#0", "a#1"]
    assert context[0]["url"] == "https://example.com/a"


def test_context_can_be_empty_when_no_fragment_fits():
    item = fragment("a", 0)
    ranking = {"pages": [{"page_id": "a", "score": 1}], "chunks": [{"chunk_id": "a#0", "page_id": "a", "score": 1}]}
    assert pack_context(ranking, {"a#0": item}, Tokenizer(), {"max_tokens": 1, "chunks_per_page": 2, "neighbors": 1}, 5) == []


def test_overlapping_neighbors_do_not_duplicate_chunk_ids():
    fragments = {f"a#{i}": fragment("a", i) for i in range(5)}
    ranking = {"pages": [{"page_id": "a", "score": 1}], "chunks": [{"chunk_id": key, "page_id": "a", "score": 10 - i} for i, key in enumerate(fragments)]}
    context = pack_context(ranking, fragments, Tokenizer(), {"max_tokens": 2000, "chunks_per_page": 3, "neighbors": 1}, 1)
    ids = [cid for source in context for cid in source["chunk_ids"]]
    assert len(ids) == len(set(ids)) == 5


def test_truncated_question_preserves_head_and_tail():
    text = "START" + "x" * 500 + "END"
    result, truncated = truncate_question(Tokenizer(), text, 120)
    assert truncated and result.startswith("START") and result.endswith("END")
    assert len(result.encode()) <= 120


def test_generation_and_judge_inputs_are_separate():
    generation = messages("question", [])
    reference = {"reference": "SECRET_REFERENCE", "has_question_image": False, "has_reference_image": False}
    request = {"question": "question", "sources": [], "method": "bm25"}
    judgment = judge_messages(request, "candidate", reference)
    assert "SECRET_REFERENCE" not in json.dumps(generation)
    assert "SECRET_REFERENCE" in json.dumps(judgment)
    assert '"method"' not in judgment[1]["content"]
    grounding = judge_messages(request, "candidate", reference, "grounding")
    assert "SECRET_REFERENCE" not in json.dumps(grounding)
    assert "accepted_reference_answer" not in grounding[1]["content"]


def test_citation_audit_does_not_invent_or_accept_unknown_sources():
    audit = citation_audit("Use this [S1], that [S99], and this [S1].", [{"source_id": "S1", "url": "https://example.com/real"}])
    assert audit["citation_id_validity"] == 2 / 3
    assert audit["invalid_citations"] == ["S99"]
    assert audit["cited_sources"] == [{"id": "S1", "url": "https://example.com/real"}]
    assert citation_audit("No citation", [])["citation_id_validity"] is None
    assert citation_audit("Combined [S1, S99]", [{"source_id": "S1", "url": "https://example.com/real"}])["invalid_citations"] == ["S99"]


def valid_judgment():
    return {"assessable": True, "correctness": 2, "completeness": 1, "context_sufficient": "partial", "faithfulness": "mixed", "citation_support": "supported", "abstained": False, "reason": "A required step is missing."}


@pytest.mark.parametrize("field,value", [("correctness", True), ("correctness", 3), ("completeness", None), ("faithfulness", "yes"), ("assessable", "true")])
def test_invalid_judge_outputs_are_rejected(field, value):
    judgment = valid_judgment()
    judgment[field] = value
    with pytest.raises(ValueError):
        parse_judgment(json.dumps(judgment))


def test_judge_can_decline_to_score():
    judgment = valid_judgment()
    judgment.update(assessable=False, correctness=None, completeness=None)
    assert parse_judgment(json.dumps(judgment)) == judgment


def test_comparison_keeps_selected_judge_instead_of_generator(monkeypatch):
    import text_rag.evaluation as evaluation
    generator = {"generator": {"model_id": "small", "revision": "s", "directory": "small", "max_tokens": 640}}
    judge = {"generator": {"model_id": "large", "revision": "l", "directory": "large", "max_tokens": 640}}
    monkeypatch.setattr(evaluation, "read_json", lambda path: {"model_id": "large", "revision": "l"})
    settings, identity = evaluation.judge_configuration({"config": generator}, judge)
    assert settings["model_id"] == identity["model_id"] == "large"
    assert settings["max_tokens"] == 384
    assert judge["generator"]["max_tokens"] == 640
    with pytest.raises(ValueError, match="identity"):
        evaluation.judge_configuration({"config": generator})


def test_paired_comparison_uses_only_common_assessable_questions():
    import pandas as pd
    frame = pd.DataFrame([
        {"question_id": "a", "method": "left", "score": 0},
        {"question_id": "a", "method": "right", "score": 1},
        {"question_id": "b", "method": "left", "score": 1},
        {"question_id": "b", "method": "right", "score": None},
    ])
    result = paired_interval(frame, "score", "left", "right")
    assert result["n_pairs"] == 1
    assert result["difference"] == result["ci_low"] == result["ci_high"] == 1


@pytest.mark.parametrize("wins,losses,expected", [(4, 0, .125), (0, 4, .125), (0, 0, 1), (2, 2, 1)])
def test_exact_paired_test_for_sparse_binary_outcomes(wins, losses, expected):
    import pandas as pd
    from text_rag.evaluation import binary_comparison
    pairs = [(0, 1)] * wins + [(1, 0)] * losses + [(1, 1), (0, 0), (None, 1)]
    frame = pd.DataFrame([{"question_id": str(i), "method": method, "judge_correct_complete": value}
                          for i, pair in enumerate(pairs) for method, value in zip(["left", "right"], pair)])
    result = binary_comparison(frame, "left", "right")
    assert result["right_only_correct"] == wins
    assert result["left_only_correct"] == losses
    assert result["exact_mcnemar_p_two_sided"] == expected


def test_summary_keeps_missing_judgments_missing(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import pandas as pd
    import text_rag.evaluation as evaluation
    from text_rag.data import write_json
    from text_rag.experiment import append_row

    snapshot = SimpleNamespace(questions={"q1": SimpleNamespace(targets=("page",))})
    monkeypatch.setattr(evaluation, "load_inputs", lambda: ({}, snapshot, {}, {}))
    monkeypatch.setattr(evaluation, "load_references", lambda: {"q1": {"has_question_image": False}})
    write_json(tmp_path / "plan.json", {"request_count": 2})
    for method in ("no_retrieval", "bm25"):
        append_row(tmp_path / "requests.jsonl", {
            "request_id": method, "question_id": "q1", "method": method,
            "ranked_pages": [] if method == "no_retrieval" else [{"page_id": "page"}],
            "sources": [] if method == "no_retrieval" else [{"page_id": "page"}],
            "question_truncated": False,
        })
        append_row(tmp_path / "answers.jsonl", {
            "request_id": method, "question_id": "q1", "domain": "matplotlib", "method": method,
            "seconds": 1, "prompt_tokens": 10, "output_tokens": 5, "peak_memory_gb": 1,
            "citation_count": 0, "citation_id_validity": None, "invalid_citations": [], "finish_reason": "stop",
        })
    evaluation.summarize(tmp_path)
    summary = pd.read_csv(tmp_path / "summary.csv", index_col="method")
    assert summary["judge_correct_complete"].isna().all()
    assert summary["n_assessable"].eq(0).all()
    assert summary.loc["bm25", "context_target_hit"] == 1
    assert pd.isna(summary.loc["no_retrieval", "hit_at_5"])
