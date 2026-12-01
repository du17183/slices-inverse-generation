"""Verify frozen evidence used by P56 and check the artifact inventory."""
import csv
from functools import cache
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

from history import digest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
EXP = ROOT / "experiments"
P46 = EXP / "P46_mtp_k2_replication"
P48 = EXP / "P48_mtp_auxiliary_task_optimization"
P55 = EXP / "P55_constraint_triggered_mtp"
P10 = ROOT.parent / "experiments/20261121_compute-1_mattergpt_p10"


@cache
def old_hashes(directory):
    listing = directory / "SHA256SUMS"
    if not listing.is_file():
        return {}
    return {
        line[66:].removeprefix("./"): line[:64]
        for line in listing.read_text().splitlines()
        if re.match(r"^[0-9a-f]{64} [ *]", line)
    }


def frozen_read_set():
    files = [
        (ROOT, "data/splits/split_manifest_v2.json"),
        (EXP / "P17_cross_attention", "runs/eform/42/M1/model.pt"),
        (EXP / "P53_periodic_graph_relation_prediction", "data/graphs_and_witnesses.jsonl.gz"),
        (EXP / "P54_incremental_periodic_relation", "data/prefix_states.jsonl.gz"),
        (P10, "README.md"),
        (P10, "reports/P10_Cost_and_Decision.md"),
        (P55, "data/A_train_manifest.jsonl.gz"),
        (P55, "data/A_val_manifest.jsonl.gz"),
        (P46, "runs/seed_42/M1/receipt.json"),
        (P46, "runs/seed_42/M3/receipt.json"),
        (P48, "runs/W3/receipt.json"),
    ]
    for seed in (42, 43, 44):
        for name in (f"rollout_{seed}_manifest.jsonl.gz", f"rollout_{seed}_masks.npz",
                     f"metrics_{seed}_rollout.npz"):
            files.append((P55, f"data/{name}"))
        for decoder in ("C0", "C2"):
            for name in ("outcomes.json", "matching.json", "geometry_clusters.json",
                         "distances.npz", "cpu_timing.json", "decode_timing.json"):
                files.append((P46, f"runs/seed_{seed}/M3/{decoder}/{name}"))
    return files


def verify_sources():
    source_manifest = json.loads((HERE / "literature/source_manifest.json").read_text())
    checked = 0
    for alias, entry in source_manifest["git"].items():
        for name, item in entry["files"].items():
            if "sha256" in item:
                source = HERE / "literature/sources" / alias / name
                if source.stat().st_size != item["bytes"] or digest(source) != item["sha256"]:
                    raise ValueError(f"Official snapshot mismatch: {source}")
                checked += 1
    return checked


def verify_control_read_set():
    with (HERE / "historical_audit/input_manifest.csv").open() as handle:
        read_set = list(csv.DictReader(handle))
    for row in read_set:
        source = ROOT / row["path"]
        if source.stat().st_size != int(row["bytes"]) or digest(source) != row["sha256"]:
            raise ValueError(f"Historical read set mismatch: {source}")
    return len(read_set)


def verify_frozen_read_set():
    rows = []
    for directory, name in frozen_read_set():
        path = directory / name
        observed = digest(path)
        expected = old_hashes(directory).get(name)
        if expected is not None and observed != expected:
            raise ValueError(f"Historical manifest mismatch: {path}")
        rows.append({
            "absolute_path": str(path), "size_bytes": path.stat().st_size, "sha256": observed,
            "archive_manifest": str(directory / "SHA256SUMS") if expected else "",
            "archive_sha256": expected or "",
            "status": "ARCHIVE_MATCH" if expected else "EVIDENCE_HASH_RECORDED",
        })
    with (HERE / "historical_audit/frozen_compute_inputs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return len(rows), sum(row["status"] == "ARCHIVE_MATCH" for row in rows)


def preview_comparator_identity():
    paths = {
        "same_exposure_mle": P46 / "runs/seed_42/M1/receipt.json",
        "standard_k2": P46 / "runs/seed_42/M3/receipt.json",
        "w3": P48 / "runs/W3/receipt.json",
    }
    fields = {}
    for name, path in paths.items():
        item = json.loads(path.read_text())
        fields[name] = {
            "path": str(path.relative_to(ROOT)), "receipt_sha256": digest(path),
            "seed": item["seed"], "updates": item["updates"],
            "initial_sha": item.get("init_sha", item.get("initial_sha")),
            "schedule_sha": item.get("data_order_sha", item.get("schedule_sha")),
            "raw_input_tokens": item["counts"]["input_tokens"],
            "active_seconds": item["counts"]["step_s"],
        }
    shared = ("seed", "updates", "initial_sha", "schedule_sha", "raw_input_tokens")
    if any(len({row[key] for row in fields.values()}) != 1 for key in shared):
        raise ValueError("Archived comparator identity does not match")
    payload = {"status": "ARCHIVED_EXPOSURE_MATCH",
               "scope": "Receipts only. Use a new shared, locked request list if a pilot is authorized.",
               "fields": fields}
    (HERE / "candidate_ranking/P57_comparator_receipts.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )


def verify_reports():
    protocol = (HERE / "protocol.md").read_text()
    numbered = re.findall(r"^\d+\. `(reports/P56_[\w.]+)`$", protocol, re.M)
    if len(numbered) != 21 or any(not (HERE / name).is_file() for name in numbered):
        raise ValueError("A requested report is missing")
    missing_links = []
    for report in [HERE / "README.md", *sorted((HERE / "reports").glob("*.md"))]:
        if not report.is_file():
            continue
        for url in re.findall(r"\]\(([^()\s]+)\)", report.read_text()):
            parts = urlsplit(url)
            if not parts.netloc and not parts.scheme and parts.path:
                linked = report.parent / unquote(parts.path)
                if not linked.exists():
                    missing_links.append((report.name, url))
    if missing_links:
        raise ValueError(f"Unresolved evidence links: {missing_links}")
    return len(numbered)


def main():
    lock = HERE / "cpu_validation/analysis_lock.md"
    archived_lock = (HERE / "cpu_validation/analysis_lock.sha256").read_text().split()[0]
    if digest(lock) != archived_lock:
        raise ValueError(f"The analysis lock changed: {lock}")
    control_count = verify_control_read_set()
    data_count, data_matches = verify_frozen_read_set()
    source_count = verify_sources()
    preview_comparator_identity()
    report_count = verify_reports()
    print(json.dumps(dict(status="PASS", control_files=control_count, direct_inputs=data_count,
                          archive_sha_matches=data_matches, pinned_source_files=source_count,
                          required_reports=report_count, analysis_lock_sha256=archived_lock), indent=2))


if __name__ == "__main__":
    main()
