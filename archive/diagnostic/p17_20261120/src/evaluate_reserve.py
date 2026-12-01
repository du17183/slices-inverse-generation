"""Run the frozen P1.6 endpoint evaluator on the P1.7 experiment."""
import argparse
import hashlib
import json
from pathlib import Path

import evaluate_phase as evaluator

ROOT = Path(__file__).resolve().parents[1]
P16 = ROOT.parent / "p16_20261120"


def load_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def raw_rows(_):
    files = sorted((ROOT / "results/p17/A_samples").glob("seed_*/sample_progress.jsonl"))
    rows = [row for path in files for row in load_lines(path)]
    assert len(rows) == 3000
    assert len({r["candidate_id"] for r in rows}) == 3000
    assert all(r["max_tokens"] == 415 for r in rows)
    return rows


def reuse(out):
    manifest = {name: digest for digest, name in
                (line.split(maxsplit=1) for line in (P16 / "FILES_SHA256SUMS").read_text().splitlines())}
    def verify(path):
        relative = str(path.relative_to(P16))
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[relative]:
            raise ValueError(f"Frozen decoder input hash mismatch: {relative}")
    jobs = {r["candidate_id"]: r["SLICES"] for r in json.loads((out / "decode_jobs.json").read_text())}
    reused = {}
    for phase in ("B", "C"):
        folder = P16 / f"results/p16/{phase}_eval"
        old_jobs = folder / "decode_jobs.json"
        receipts = folder / "decode/decode_progress.jsonl"
        verify(old_jobs)
        verify(receipts)
        old_text = {r["candidate_id"]: r["SLICES"] for r in json.loads(old_jobs.read_text())}
        for row in load_lines(receipts):
            cid = row["candidate_id"]
            if cid not in jobs or cid in reused or row["decode_status"] == "WORKER_ERROR":
                continue
            if jobs[cid] != old_text[cid]:
                raise ValueError(f"Text identity collision {cid}")
            for path in row.get("structures", []):
                verify(Path(path))
            reused[cid] = row
    with (out / "matched_frozen_decoder_receipts.jsonl").open("x") as file:
        for row in reused.values():
            file.write(json.dumps(row, allow_nan=False) + "\n")
    print(f"{len(reused)} exact verified decoder receipts of {len(jobs)} eligible distinct inputs", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("prepare", "compare"))
    args = ap.parse_args()
    out = ROOT / "results/p17/A_eval"
    evaluator.raw_rows = raw_rows
    if args.phase == "prepare":
        out.mkdir()
        evaluator.prepare("C", out)
        reuse(out)
    else:
        original_intervals = evaluator.intervals
        evaluator.intervals = lambda rows, _a, _b, fields: original_intervals(
            rows, "Base", "Reserve", (*fields, "completed_generation", "unique_structure", "novel_to_train"))
        original_write_csv = evaluator.write_csv
        outputs = {evaluator.ROOT / "results/p16/multiseed_generation.csv": ROOT / "results/p17/reserve_multiseed.csv",
                   out / "paired_statistics.csv": ROOT / "results/p17/reserve_paired_statistics.csv"}
        evaluator.write_csv = lambda rows, path: original_write_csv(rows, outputs.get(path, path))
        evaluator.compare("C", out)


if __name__ == "__main__":
    main()
