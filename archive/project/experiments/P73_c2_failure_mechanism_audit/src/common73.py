"""Read-only inputs and shared CPU analysis paths."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import os
import socket

H = Path(__file__).resolve().parents[1]
E = H.parent
ROOT = E.parent
P71 = E / "P71_composition_topology_geometry_diagnosis"
P72 = E / "P72_fixed_budget_topology_coverage"
P55 = E / "P55_constraint_triggered_mtp"
P57 = E / "P57_grammar_addressed_ssm_memory"
ARMS = ("C0", "C2")
WINDOW = 415
STAGES = ("S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8")
NA = "NOT AVAILABLE"


def check_cpu():
    assert socket.gethostname().split(".")[0] == "compute-1"
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path = H / path
    temp = path.with_suffix(".pending")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")
    temp.replace(path)


def tabular(path, data):
    path = H / path
    temp = path.with_suffix(".pending")
    with temp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in data for k in row)))
        writer.writeheader()
        writer.writerows(data)
    temp.replace(path)


def csv_read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def lines(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def emit(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def sha(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1048576), b""):
            digest.update(block)
        return digest.hexdigest()


def archive(path):
    return dict(path=str(path.relative_to(ROOT)), bytes=path.stat().st_size, sha256=sha(path))


def vocabularies():
    plan = read(P71 / "manifests/formal_freeze.json")
    lock = read(P71 / "manifests/input_lock.json")["weights"]
    vocab = {}
    for block in plan["natural_roster"]:
        asset = lock[block["run"]]["vocab"]
        path = Path(asset["path"])
        if path not in vocab:
            assert sha(path) == asset["sha256"]
            vocab[path] = read(path)["stoi"]
    representative = next(iter(vocab.values()))
    assert all(x == representative for x in vocab.values()) and len(representative) == 183
    return representative, list(vocab)
