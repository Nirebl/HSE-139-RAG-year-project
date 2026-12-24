import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config/text_rag.json")
    parser.add_argument("--generator-only", action="store_true")
    args = parser.parse_args()
    settings = json.loads(args.config.read_text())
    retrieval = json.loads((ROOT / "config/dl_retrieval.json").read_text())["baselines"]["bge"]
    api = HfApi()
    generator = settings["generator"]
    specs = [
        (generator["model_id"], generator["directory"], generator["revision"], ["*.safetensors", "*.json", "*.jinja", "*.txt"]),
        (retrieval["model_id"], retrieval["local_directory"], retrieval["revision"], list(retrieval["sha256"])),
    ]
    if args.generator_only:
        specs = specs[:1]
    for model_id, relative, revision, patterns in specs:
        directory = ROOT / relative
        provenance = directory / "download.json"
        if provenance.exists():
            recorded = json.loads(provenance.read_text())
            if recorded["model_id"] != model_id or (revision and revision != recorded["revision"]):
                raise ValueError(f"Different model already recorded in {directory}")
            revision = recorded["revision"]
        revision = revision or api.model_info(model_id).sha
        print(f"Downloading {model_id} @ {revision} into {relative}", flush=True)
        snapshot_download(model_id, revision=revision, local_dir=directory, allow_patterns=patterns, max_workers=4)
        hashes = {}
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.name != "download.json":
                with path.open("rb") as stream:
                    hashes[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        if model_id == retrieval["model_id"]:
            for name, expected in retrieval["sha256"].items():
                if hashes.get(name) != expected:
                    raise ValueError(f"BGE checksum mismatch: {name}")
        provenance.write_text(json.dumps({"model_id": model_id, "revision": revision, "sha256": hashes}, indent=2) + "\n")
        print(f"Verified {model_id}: {len(hashes)} files", flush=True)


if __name__ == "__main__":
    main()
