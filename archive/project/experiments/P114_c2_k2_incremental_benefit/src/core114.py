"""Local paths and immutable P113 inputs for the P114 CPU audit."""
from pathlib import Path
from io111 import emit, read, rows, save, sha, text_sha

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT.parent
OUT = ROOT / "data"
MANIFESTS = ROOT / "manifests"
REPORTS = ROOT / "reports"
P113 = EXPERIMENTS / "P113_pra_k2_d4_triple_combination"
TEST = P113 / "data/test"
P93 = EXPERIMENTS / "P93_pra_k2_synergy_validation"
P83 = EXPERIMENTS / "P83_k2_equal_budget_independent_validation"
P108 = EXPERIMENTS / "P108_b2_grouped_prefix_drift"
SEEDS = (9301, 9302, 9303)
ARMS = ("MLE", "K2", "PRA", "PRA-K2")
GROUPS = ("G000","G001","G010","G011","G100","G101","G110","G111")


def archived_hashes(directory):
    return dict((name.removeprefix("./"), digest) for digest, name in
                (line.split("  ", 1) for line in (directory/"SHA256SUMS").read_text().splitlines()))


def require_hash(path, expected):
    if sha(path) != expected:
        raise ValueError(f"SHA256 mismatch {path}")


def locked():
    return read(P113/"manifests/experiment_lock.json")


def report(filename, text):
    (REPORTS/f"P114_{filename}.md").write_text(text.strip()+"\n")
