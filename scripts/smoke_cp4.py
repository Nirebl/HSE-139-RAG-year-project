import argparse
import json
import os
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def request(path, data=None, content_type=None):
    headers = {"Content-Type": content_type} if content_type else {}

    req = Request(
        "http://127.0.0.1:8000" + path,
        data=data,
        headers=headers,
    )

    try:
        with urlopen(req, timeout=10) as response:
            return response.status, json.load(response)

    except HTTPError as exc:
        with exc:
            return exc.code, json.load(exc)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--username", required=True)
    parser.add_argument(
        "--search-ready",
        action="store_true",
        help="Expect the default pipeline and its indexes to be ready.",
    )

    parser.add_argument(
        "--login-only",
        action="store_true",
    )

    args = parser.parse_args()

    password = os.environ["SMOKE_PASSWORD"]

    status, body = request("/live")

    assert status == 200
    assert body == {"status": "alive"}

    status, catalogue = request("/models")
    assert status == 200
    status, info = request("/info")
    assert status == 200
    default = catalogue["default_pipeline"]
    assert default == info["default_pipeline"]
    pipeline = next(p for p in catalogue["pipelines"] if p["id"] == default)
    assert pipeline["ready"] is args.search_ready
    assert set(info["domains"]) == {
        domain for p in catalogue["pipelines"] for domain in p["domains"]
    }

    status, body = request("/health")
    assert status == (200 if args.search_ready else 503)
    assert body["checks"]["database"] is True
    assert body["checks"]["default_pipeline"] is args.search_ready
    assert body["checks"]["indexes"] is args.search_ready

    if not args.login_only:
        data = json.dumps(
            {
                "username": args.username,
                "password": password,
            }
        ).encode()

        status, body = request(
            "/auth/register",
            data,
            "application/json",
        )

        assert status == 201, f"Registration: HTTP {status}"
        assert body["role"] == "USER"
        assert set(body) == {"id", "username", "role"}

    data = urlencode(
        {
            "username": args.username,
            "password": password,
        }
    ).encode()

    status, body = request(
        "/auth/token",
        data,
        "application/x-www-form-urlencoded",
    )

    assert status == 200, f"Login: HTTP {status}"
    assert body["token_type"] == "bearer"
    assert body["access_token"]

    print("CP4 smoke test passed")


if __name__ == "__main__":
    main()
