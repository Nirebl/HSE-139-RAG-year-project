import argparse
import datetime as dt
import gzip
import hashlib
import html
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "multimodal-documentation-qa/scripts"))
from collect import FILTER, Markup, canonical, docmap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=int, default=10)
    args = parser.parse_args()
    cache = ROOT / "data/cache/code-benchmark-50/api"
    cache.mkdir(parents=True, exist_ok=True)
    output = Path(__file__).resolve().parents[1] / "runs/collection"
    output.mkdir(parents=True, exist_ok=True)
    existing = {r["id"] for r in map(json.loads, (ROOT / "multimodal-documentation-qa/data/questions.jsonl").read_text().splitlines()) if r["domain"] == "matplotlib"}
    idx = docmap("matplotlib")
    candidates = {}
    sources = []
    for page in range(1, args.pages + 1):
        params = dict(site="stackoverflow", tagged="matplotlib", accepted="true", fromdate=1609459200, todate=1767225599,
                      sort="votes", order="desc", pagesize=100, page=page, filter=FILTER)
        url = "https://api.stackexchange.com/2.3/search/advanced?" + urlencode(params)
        path = cache / f"page-{page:02d}.json.gz"
        if path.exists():
            raw = gzip.decompress(path.read_bytes())
        else:
            raw = subprocess.check_output(["curl", "-fgsSL", "--compressed", "--connect-timeout", "15", "--max-time", "60", "--retry", "2", url])
            path.write_bytes(gzip.compress(raw))
        response = json.loads(raw)
        if "items" not in response:
            raise RuntimeError(response)
        sources.append({"url": url, "sha256": hashlib.sha256(raw).hexdigest(), "cache": str(path.relative_to(ROOT))})
        for q in response["items"]:
            if q["question_id"] in existing:
                continue
            a = next((a for a in q.get("answers", []) if a["answer_id"] == q.get("accepted_answer_id") and a.get("is_accepted")), None)
            if not a:
                continue
            am, qm = Markup(a["body"]), Markup(q["body"])
            links = {u: t for u in set(am.links) if (t := canonical(u, "matplotlib", idx))}
            already = {canonical(u, "matplotlib", idx) for u in qm.links}
            targets = sorted(set(links.values()) - already)
            if not targets or not am.code:
                continue
            owner = lambda o: {"name": html.unescape(o.get("display_name", "unknown")), "url": o.get("link"), "id": o.get("user_id")}
            candidates[q["question_id"]] = {
                "id": q["question_id"], "domain": "matplotlib", "site": "stackoverflow", "accepted": True,
                "accepted_answer_id": a["answer_id"], "url": q["link"], "answer_url": f"https://stackoverflow.com/a/{a['answer_id']}",
                "title": html.unescape(q["title"]), "body_html": q["body"], "answer_html": a["body"],
                "body_text": " ".join(qm.body).strip(), "code": "\n".join(qm.code).strip(), "images": qm.images,
                "author": owner(q.get("owner", {})), "answer_author": owner(a.get("owner", {})),
                "license": q.get("content_license"), "answer_license": a.get("content_license"),
                "creation_date": q["creation_date"], "score": q["score"], "tags": q["tags"],
                "answer_doc_links": links, "question_doc_pages": sorted(x for x in already if x), "targets": targets,
                "cohort": "new", "collected_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            }
        print(f"page={page}, candidates={len(candidates)}, quota={response.get('quota_remaining')}", flush=True)
        if response.get("backoff"):
            time.sleep(response["backoff"])
        if not response.get("has_more"):
            break
    (output / "candidate-pool.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sorted(candidates.values(), key=lambda r: (-r["score"], r["id"]))))
    (output / "collection.json").write_text(json.dumps({"sources": sources, "existing_questions_excluded": len(existing), "candidates": len(candidates), "selection": "Accepted answers with code and a documentation link mapped to the existing index; exclude links already present in the question."}, indent=2))


if __name__ == "__main__":
    main()
