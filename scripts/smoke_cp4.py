import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

PIPELINES = ("bm25", "bge", "hybrid")
SEARCH = {
    "domain": "matplotlib",
    "query": "How to normalize a colormap?",
    "top_k": 3,
}


def request(path, data=None, *, token=None, expected=200):
    req = Request("http://127.0.0.1:8000" + path)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    if data is not None:
        if path == "/auth/token":
            req.add_header("Content-Type", "application/x-www-form-urlencoded")
            req.data = urlencode(data).encode()
        else:
            req.add_header("Content-Type", "application/json")
            req.data = json.dumps(data).encode()

    try:
        response = urlopen(req, timeout=30)
    except HTTPError as exc:
        response = exc

    with response:
        if response.status != expected:
            raise SystemExit(
                f"{path} returned HTTP {response.status}, expected {expected}"
            )
        return json.load(response)


def check_status(ready):
    assert request("/live") == {"status": "alive"}
    catalogue = request("/models")
    info = request("/info")
    default = catalogue["default_pipeline"]
    assert default == info["default_pipeline"] and default in PIPELINES
    assert info["pipelines"] == catalogue["pipelines"]
    assert info["model"]["id"] and info["model"]["role"] and info["prediction"]
    pipelines = {p["id"]: p for p in catalogue["pipelines"]}
    for name in PIPELINES:
        assert pipelines[name]["ready"] is ready, f"Unexpected readiness for {name}"
        assert set(pipelines[name]["domains"]) == {"matplotlib", "blender", "qgis"}
    assert set(info["domains"]) == {
        domain for pipeline in pipelines.values() for domain in pipeline["domains"]
    }

    health = request("/health", expected=200 if ready else 503)
    assert health["checks"]["database"] is True
    assert health["checks"]["default_pipeline"] is ready
    assert health["checks"]["indexes"] is ready
    return default


def check_search(token, default, ready, login_only):
    if not login_only:
        before = request("/stats")
        request("/forward", {**SEARCH, "query": "a\x00b"}, token=token, expected=422)
        for name in PIPELINES:
            payload = SEARCH if name == default else {**SEARCH, "pipeline_id": name}
            result = request(
                "/forward", payload, token=token, expected=200 if ready else 503
            )
            if ready:
                assert result["pipeline_id"] == name
                assert result["results"]
                for page in result["results"]:
                    assert page["title"] and page["snippet"]
                    assert page["url"].startswith("https://matplotlib.org/")
            else:
                assert result["detail"] == "search_unavailable"

        after = request("/stats")
        metric = "success" if ready else "errors"
        assert after[metric] == before[metric] + len(PIPELINES)
        assert after["total"] == before["total"] + len(PIPELINES)

    history = request("/history?limit=100", token=token)
    if not ready:
        assert not history
        return

    saved = [row for row in history if row["query"] == SEARCH["query"]]
    assert len(saved) == len(PIPELINES)
    assert {row["pipeline_id"] for row in saved} == set(PIPELINES)
    assert all(row["results"] and row["snapshot_id"] for row in saved)
    assert len({row["snapshot_id"] for row in saved}) == 1


def compare_cp3(token):
    """Compare the HTTP page order against CP3 on all queries that fit the API."""
    from dl_retrieval.data import _questions

    root = Path(__file__).resolve().parents[1]
    reference = root / "reports/checkpoint-3-dl-retrieval/validation-baselines.json"
    report = json.loads(reference.read_bytes())
    assert len(set(report["question_ids"])) == len(report["question_ids"]) == 53
    source = "multimodal-documentation-qa/data/questions.jsonl"
    payload = (root / source).read_text(encoding="utf-8").encode()
    assert hashlib.sha256(payload).hexdigest() == report["data"]["sha256"][source]
    questions = _questions(payload, {"matplotlib", "blender", "qgis"})
    for pipeline, method in [("bm25", "BM25"), ("bge", "BGE frozen")]:
        compared = rejected = 0
        for key in report["question_ids"]:
            question = questions[key]
            body = {
                "query": question.query,
                "domain": question.domain,
                "pipeline_id": pipeline,
                "top_k": 10,
            }
            if len(question.query) > 2000:
                request("/forward", body, token=token, expected=422)
                rejected += 1
                continue
            result = request("/forward", body, token=token)
            assert result["snapshot_id"] == report["data"]["revision"]
            assert result["pipeline_id"] == pipeline
            expected = report["methods"][method]["queries"][key]["top_pages"]
            actual = [page["page_id"] for page in result["results"]]
            assert actual == expected, (method, key, actual, expected)
            compared += 1
        assert compared > 0
        print(f"{method}: {compared} exact top-10 matches, {rejected} over limit (422)")


def main():
    if not __debug__:
        raise SystemExit(
            "Smoke checks require assertions. Disable -O and PYTHONOPTIMIZE."
        )
    parser = argparse.ArgumentParser(description="Use a dedicated PostgreSQL test DB.")
    parser.add_argument("--username", required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--mode", choices=("ready", "unavailable"), default="ready")
    modes.add_argument(
        "--search-ready",
        action="store_const",
        const="ready",
        dest="mode",
        help="Alias of --mode ready.",
    )
    parser.add_argument(
        "--login-only",
        action="store_true",
        help="Verify existing smoke credentials and history without writing new records.",
    )
    parser.add_argument(
        "--compare-cp3", action="store_true", help="Replay CP3 queries."
    )
    args = parser.parse_args()
    if args.compare_cp3 and (args.login_only or args.mode != "ready"):
        parser.error("--compare-cp3 requires registration and --mode ready")
    credentials = {"username": args.username, "password": os.environ["SMOKE_PASSWORD"]}
    ready = args.mode == "ready"
    default = check_status(ready)

    if not args.login_only:
        user = request("/auth/register", credentials, expected=201)
        assert user["role"] == "USER"
        assert set(user) == {"id", "username", "role"}

    body = request("/auth/token", credentials)
    assert body["token_type"] == "bearer" and body["access_token"]
    check_search(body["access_token"], default, ready, args.login_only)
    if args.compare_cp3:
        compare_cp3(body["access_token"])
    print(f"CP4 smoke test passed (mode={args.mode}, login_only={args.login_only})")


if __name__ == "__main__":
    main()
