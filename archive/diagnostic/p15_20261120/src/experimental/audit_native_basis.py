"""Inspect the native lattice-basis return codes on the archived raw graphs."""
import argparse
import csv
import json
import logging
from collections import Counter
from pathlib import Path

from slices.core import SLICES
from slices.tobascco_net import Net


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--baseline",type=Path,required=True)
    ap.add_argument("--reconciliation",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    paths={r["candidate_id"]:r for r in json.loads((args.baseline/"graph_audit/generation_diagnostics.json").read_text())}
    parser=SLICES(relax_model="none")
    counters=Counter()
    with args.reconciliation.open() as src,args.out.open("x",newline="") as output:
        writer=csv.DictWriter(output,["candidate_id","attempted","native_basis_return","native_basis_present","exception"])
        writer.writeheader()
        for rec in csv.DictReader(src):
            cid=rec["candidate_id"]
            row=dict(candidate_id=cid,attempted=rec["official_decode_precheck"]=="True")
            if row["attempted"]:
                try:
                    parser.from_SLICES(paths[cid]["SLICES"],4,fix_duplicate_edge=True)
                    edges,voltages=parser.convert_graph()
                    net=Net(edges,dim=3)
                    net.voltage=voltages
                    net.simple_cycle_basis()
                    row["native_basis_return"]=int(net.get_lattice_basis())
                    row["native_basis_present"]=net.lattice_basis is not None
                except Exception as exc:
                    row["exception"]=f"{type(exc).__name__}: {exc}"
                counters[row.get("native_basis_return","exception")]+=1
            writer.writerow(row)
    print(counters)


if __name__=="__main__":
    main()
