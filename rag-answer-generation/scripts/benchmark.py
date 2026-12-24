import argparse
import gzip
import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from code_extraction_v2 import extract_code

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/final"
AUTO = ["bm25", "bge", "hybrid"]
sys.path[:0] = [str(ROOT), str(ROOT.parent)]

from text_rag.context import render_context


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def digest(item):
    return hashlib.sha256(json.dumps(item, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def rebuild(template, seed, prompt):
    context = render_context(template["sources"]) or "(none)"
    body = f"Question:\n{template['question']}\n\nDocumentation excerpts:\n{context}"
    effective_seed = (seed + int(digest(template["question_id"])[:8], 16)) % (2**32)
    request = dict(template, seed=effective_seed, messages=[
        {"role": "system", "content": prompt}, {"role": "user", "content": body}])
    request["request_id"] = digest(request)
    return request


def cluster_comparison(frame, candidate, baseline, **metadata):
    pivot = frame.pivot(index=['question_id', 'base_seed'], columns='method', values='passed').sort_index()
    assert not pivot.isna().any().any()
    assert pivot.groupby(level=0).size().nunique() == 1
    difference = pivot[candidate].astype(int) - pivot[baseline].astype(int)
    d = difference.groupby(level=0).mean().sort_index().to_numpy()
    n = len(d)
    indices = np.random.default_rng(42).integers(0, n, size=(10000, n))
    low, high = np.quantile(d[indices].mean(axis=1), [.025, .975])
    rng, extreme, observed = np.random.default_rng(43), 0, abs(d.mean())
    for _ in range(10):
        signs = 2 * rng.integers(0, 2, size=(10000, n)) - 1
        extreme += int((np.abs((signs * d).mean(axis=1)) >= observed - 1e-12).sum())
    return dict(**metadata, candidate=candidate, baseline=baseline, questions=n,
        seeds=int(pivot.groupby(level=0).size().iloc[0]), answers_per_mode=len(pivot),
        candidate_passes=int(pivot[candidate].sum()), baseline_passes=int(pivot[baseline].sum()),
        candidate_rate=float(pivot[candidate].mean()), baseline_rate=float(pivot[baseline].mean()),
        difference=float(d.mean()), bootstrap_low=float(low), bootstrap_high=float(high),
        cluster_signflip_p=(extreme + 1) / 100001,
        paired_trial_wins=int((difference > 0).sum()), paired_trial_losses=int((difference < 0).sum()),
        questions_better=int((d > 0).sum()), questions_worse=int((d < 0).sum()), questions_tied=int((d == 0).sum()))


def retrieval_diagnostics(templates):
    questions = {'stackoverflow:' + str(q['id']): q for q in rows(ROOT / 'data/questions.jsonl')}
    oracle = {r['question_id']: r for r in templates if r['method'] == 'oracle'}
    diagnostics = []
    for r in templates:
        if r['method'] not in AUTO:
            continue
        qid = r['question_id']
        targets = {p if p.startswith('matplotlib:') else 'matplotlib:' + p for p in questions[qid]['targets']}
        ranked = [p['page_id'] for p in r['ranked_pages']]
        packed_pages = {s['page_id'] for s in r['sources']}
        chunks = {c for s in r['sources'] for c in s['chunk_ids']}
        oracle_pages = {s['page_id'] for s in oracle[qid]['sources']}
        oracle_chunks = {c for s in oracle[qid]['sources'] for c in s['chunk_ids']}
        assert targets and oracle_chunks
        relevant_ranks = [i + 1 for i, p in enumerate(ranked[:10]) if p in targets]
        diagnostics.append(dict(question_id=qid, method=r['method'],
            hit_at_5=bool(targets & set(ranked[:5])), mrr_at_10=1 / min(relevant_ranks) if relevant_ranks else 0,
            target_in_packed=bool(targets & packed_pages),
            oracle_page_in_top5=bool(oracle_pages & set(ranked[:5])),
            oracle_page_in_packed=bool(oracle_pages & packed_pages),
            oracle_chunk_overlap=bool(oracle_chunks & chunks),
            oracle_chunk_id_coverage=len(oracle_chunks & chunks) / len(oracle_chunks),
            context_tokens=r['context_tokens'], sources=len(r['sources']), packed_pages=len(packed_pages),
            target_pages=json.dumps(sorted(targets)), packed_page_ids=json.dumps(sorted(packed_pages)),
            oracle_chunk_ids=json.dumps(sorted(oracle_chunks)), common_chunk_ids=json.dumps(sorted(oracle_chunks & chunks))))
    frame = pd.DataFrame(diagnostics).sort_values(['question_id', 'method'])
    assert len(frame) == 150 and not frame.duplicated(['question_id', 'method']).any()
    summary = frame.groupby('method').agg(questions=('question_id', 'size'), hits_at_5=('hit_at_5', 'sum'),
        hit_at_5=('hit_at_5', 'mean'), mrr_at_10=('mrr_at_10', 'mean'), target_in_packed=('target_in_packed', 'sum'),
        oracle_page_in_top5=('oracle_page_in_top5', 'sum'), oracle_page_in_packed=('oracle_page_in_packed', 'sum'),
        oracle_chunk_overlap=('oracle_chunk_overlap', 'sum'), oracle_chunk_id_coverage=('oracle_chunk_id_coverage', 'mean'),
        context_tokens_mean=('context_tokens', 'mean')).reindex(AUTO).reset_index()
    return summary


def verify():
    plan = json.loads((OUT / "plan.json").read_text())
    prompt = (OUT / "system-prompt.txt").read_text().rstrip("\n")
    templates = rows(ROOT / "data/templates.jsonl.gz")
    index = {(t["question_id"], t["method"]): t for t in templates}
    methods = plan["config"]["experiment"]["methods"]
    assert len(templates) == len(index) == 250
    assert set(index) == set(product(plan["question_ids"], methods))
    answers = rows(OUT / "answers.jsonl.gz")
    answers_by_id = {a["request_id"]: a for a in answers}
    scores = pd.read_csv(OUT / "per-answer.csv")
    assert len(answers) == len(answers_by_id) == len(scores) == 1250
    assert scores.request_id.is_unique and set(scores.request_id) == set(answers_by_id)
    assert set(zip(scores.question_id, scores.method, scores.base_seed)) == set(
        product(plan["question_ids"], methods, plan["seeds"]))
    assert not scores.status.eq("harness_error").any()
    assert scores.passed.equals(scores.status.eq("pass"))
    for row in scores.itertuples():
        request = rebuild(index[row.question_id, row.method], row.base_seed, prompt)
        assert request["request_id"] == row.request_id
        assert request["seed"] == row.effective_seed and request["context_tokens"] == row.context_tokens
        answer = answers_by_id[row.request_id]
        assert answer["method"] == row.method and answer["question_id"] == row.question_id
        assert extract_code(answer["answer"])["extraction_status"] == row.extraction_status
    pd.testing.assert_frame_equal(retrieval_diagnostics(templates), pd.read_csv(OUT / "retrieval-summary.csv"))
    slices = {"all50": scores, "sufficient42": scores[scores.coverage == "sufficient"],
              "partial8": scores[scores.coverage == "partial"]}
    for row in pd.read_csv(OUT / "summary.csv").itertuples():
        frame = slices[row.slice]
        group = frame[frame.method == row.method]
        assert len(group) == row.answers and np.isclose(100 * group.passed.mean(), row.pass_percent)
        for col in ("passed", "executed", "extracted", "truncated"):
            assert group[col].sum() == getattr(row, col)
    for row in pd.read_csv(OUT / "cluster-comparisons.csv").itertuples():
        observed = cluster_comparison(slices[row.slice], row.candidate, row.baseline)
        for key, value in observed.items():
            if key not in {"candidate", "baseline"}:
                assert np.isclose(getattr(row, key), value), (row.slice, row.candidate, key)
    print("Verified 1,250 requests, saved answers, extraction, retrieval and paired comparisons.")
    return plan, index, prompt, scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true", help="Repeat generation locally using MLX")
    args = parser.parse_args()
    plan, index, prompt, scores = verify()
    if args.generate:
        from text_rag.data import file_hash, write_json
        from text_rag.experiment import append_row, generate
        target = ROOT / "runs/final"
        target.mkdir(parents=True, exist_ok=True)
        path = target / "requests.jsonl"
        if not path.exists():
            for row in scores.itertuples():
                append_row(path, rebuild(index[row.question_id, row.method], row.base_seed, prompt))
        if rows(path) != [rebuild(index[r.question_id, r.method], r.base_seed, prompt) for r in scores.itertuples()]:
            raise RuntimeError("Saved inputs differ from the experiment")
        sources = [Path(__file__).resolve(), *(ROOT / "text_rag").glob("*.py")]
        plan.update(requests_sha256=file_hash(path),
                    source_hashes={str(p.relative_to(ROOT.parent)): file_hash(p) for p in sources})
        if (target / "plan.json").exists() and json.loads((target / "plan.json").read_text()) != plan:
            raise RuntimeError("Code or settings changed since preparation")
        write_json(target / "plan.json", plan)
        generate(target)


if __name__ == "__main__":
    main()
