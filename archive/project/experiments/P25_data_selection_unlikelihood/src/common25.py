"""P25 paths and read-only access to the frozen MatterGPT interfaces."""
from pathlib import Path

from common24 import read, write, digest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent.parent
CFG = read(HERE / "configs/design.json")


def jsonl(path):
    import json
    with path.open() as handle:
        return [json.loads(row) for row in handle]


def save_rows(path, rows):
    import json
    partial = path.with_suffix(".partial")
    with partial.open("x") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    partial.rename(path)
