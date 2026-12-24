"""Download only the six CP3 BGE files, verifying the pinned SHA-256 values."""

import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    config = json.loads((ROOT / "config/dl_retrieval.json").read_bytes())
    bge = config["baselines"]["bge"]
    directory = ROOT / bge["local_directory"]
    directory.mkdir(exist_ok=True, parents=True)
    base = f"https://huggingface.co/{bge['model_id']}/resolve/{bge['revision']}"
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        for name, expected in bge["sha256"].items():
            target = directory / name
            if target.is_file() and checksum(target) == expected:
                continue
            print(f"Downloading {name}", flush=True)
            path = Path(tmp) / name
            with (
                urlopen(f"{base}/{name}", timeout=120) as source,
                path.open("wb") as out,
            ):
                shutil.copyfileobj(source, out)
            if checksum(path) != expected:
                raise ValueError(f"BGE checksum mismatch for {name}")
            path.replace(target)
    print(f"Verified {bge['model_id']} @ {bge['revision']}")


if __name__ == "__main__":
    main()
