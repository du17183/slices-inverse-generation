"""Audit the independent check_SLICES used by the official generate.py entrypoint."""
import argparse
import csv
import json
import runpy
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=Path, required=True)
    ap.add_argument("--legacy", type=Path, required=True)
    ap.add_argument("--out",type=Path,required=True)
    args = ap.parse_args()
    folder = args.legacy.resolve().parent
    sys.path.insert(0, str(folder))
    check = runpy.run_path(str(args.legacy.resolve()))["check_SLICES"]
    rows = json.loads(args.graphs.read_text())
    result = []
    for row in rows:
        allowed = bool(check(row["SLICES"],4))
        result.append({"candidate_id":row["candidate_id"],"generate_py_gate":allowed,
                       "decode_workflow_gate":row["native_gate"],"differ":allowed != row["native_gate"]})
    with args.out.open("x",newline="") as file:
        writer=csv.DictWriter(file,list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    print("generate.py",sum(r["generate_py_gate"] for r in result),
          "decode workflow",sum(r["decode_workflow_gate"] for r in result),
          "mismatches",sum(r["differ"] for r in result))


if __name__ == "__main__":
    main()
