from common97 import sha, uid, read, dump, emit, seal, verify, native_model, CARDS, ROOT, EXP, SEEDS, BATCH
from pathlib import Path

H = Path(__file__).resolve().parents[1]
M = H / "manifests"
R = H / "reports"
T = H / "data"
P = {i: next(EXP.glob(f"P{i}_*")) for i in (30, 81, 92, 93, 96, 97, 100)}
N = 500
ARMS = ("K2", "PRA", "B0", "NIAM", "NIAM_Control")
TARGET = -1.0
TOLERANCE = .35


def rowsets():
    return read(M / "rosters.json")


def key(seed, arm):
    return f"{seed}_{arm}"


def paths(mode, case):
    return H / ("generated" if mode == "formal" else "smoke") / case


def index(n):
    return {k.removeprefix("./"): h for h, k in
            (s.split("  ", 1) for s in (P[n] / "SHA256SUMS").read_text().splitlines())}


def authenticate(n, relative, checks, locked):
    path = P[n] / relative
    observed = sha(path)
    assert observed == checks[n][relative], path
    locked.add(path)
    return path


def finite(x):
    import math
    return math.isfinite(x)
