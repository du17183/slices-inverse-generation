"""Paths and atomic receipts for P24."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent.parent
P17 = ROOT / "experiments/P17_cross_attention"


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("x") as handle:
        json.dump(data, handle, indent=2, allow_nan=False, ensure_ascii=False)
        handle.write("\n")
    temporary.rename(path)


def stream_digest(handle):
    result = hashlib.sha256()
    for block in iter(lambda: handle.read(1024 * 1024), b""):
        result.update(block)
    return result.hexdigest()


def digest(path):
    with Path(path).open("rb") as handle:
        return stream_digest(handle)
