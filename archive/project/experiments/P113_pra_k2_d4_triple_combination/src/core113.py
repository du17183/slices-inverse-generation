from collections import Counter, defaultdict
from io111 import emit, read, rows, save, sha, text_sha
from pathlib import Path

H = Path(__file__).resolve().parents[1]
E, D, M, L, R = H.parent, H / "data", H / "manifests", H / "logs", H / "reports"
P112 = E / "P112_algorithm_combination_reva_audit"
P111 = E / "P111_diversity_preserving_generation"
P93 = E / "P93_pra_k2_synergy_validation"
P97 = E / "P97_multitarget_pra_k2_validation"
P108 = E / "P108_b2_grouped_prefix_drift"
ARMS = ("MLE", "K2", "PRA", "PRA-K2")
SEEDS = (9301, 9302, 9303)


def check(path, digest):
    if sha(path) != digest:
        raise ValueError(f"SHA mismatch for {path}")


def checklist(directory, listing):
    for row in Path(listing).read_text().splitlines():
        digest, filename = row.split("  ", 1)
        check(directory / filename, digest)


def protocol():
    checklist(H, M / "prereg.sha256")


def md(stem, body):
    (R / f"P113_{stem}.md").write_text(body.strip() + "\n")
