import gzip
import hashlib
import json
from pathlib import Path

from bs4 import BeautifulSoup

from src.dl_retrieval.data import CONFIG_PATH, ROOT, _read_blob, load_snapshot
from src.dl_retrieval.splits import MANIFEST_PATH
from src.dl_retrieval.training import _read_manifest


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_inputs():
    config = read_json(CONFIG_PATH)
    snapshot = load_snapshot(config)
    manifest = _read_manifest(MANIFEST_PATH, config["baselines"]["manifest_sha256"], snapshot)
    fragments = {}
    for domain, expected in config["corpora_sha256"].items():
        path = f"{config['data_directory']}/{domain}-corpus.json.gz"
        corpus = json.loads(gzip.decompress(_read_blob(ROOT, config["revision"], path, expected)))
        for page in corpus["pages"]:
            page_id = f"{domain}:{page['slug']}"
            for index, chunk in enumerate(page["chunks"]):
                chunk_id = f"{page_id}#{index}"
                fragments[chunk_id] = {
                    "chunk_id": chunk_id, "page_id": page_id, "index": index,
                    "title": page["title"], "url": page["url"],
                    "section": chunk["section"], "text": chunk["text"],
                }
    return config, snapshot, manifest, fragments


def load_references():
    config = read_json(CONFIG_PATH)
    path = f"{config['data_directory']}/questions.jsonl"
    blob = _read_blob(ROOT, config["revision"], path, config["questions_sha256"])
    references = {}
    for line in blob.splitlines():
        row = json.loads(line)
        answer = BeautifulSoup(row["answer_html"], "html.parser").get_text("\n", strip=True)
        references[f"{row['site']}:{row['id']}"] = {
            "reference": answer, "answer_url": row["answer_url"],
            "question_url": row["url"], "has_question_image": bool(row["images"]),
            "has_reference_image": bool(BeautifulSoup(row["answer_html"], "html.parser").find("img")),
            "answer_author": row["answer_author"], "answer_license": row["answer_license"],
            "question_author": row["author"], "question_license": row["license"],
        }
    return references
