"""Pure file and analysis contracts for P115."""
from pathlib import Path
from io111 import emit, read, rows, save, sha
from collections import Counter, defaultdict

H=Path(__file__).resolve().parents[1]
E,M,D,L,R=H.parent,H/"manifests",H/"data",H/"logs",H/"reports"
P111=E/"P111_diversity_preserving_generation"
P112=E/"P112_algorithm_combination_reva_audit"
P113=E/"P113_pra_k2_d4_triple_combination"
P114=E/"P114_c2_k2_incremental_benefit"
P108=E/"P108_b2_grouped_prefix_drift"
SEEDS=(9301,9302,9303)

def check(path,h):
    if sha(path)!=h:
        raise ValueError(f"SHA mismatch {path}")

def checklist(path):
    for line in path.read_text().splitlines():
        h,p=line.split("  ",1)
        check(H/p,h)

def digests(base):
    return {name.removeprefix("./"):h for h,name in
            (line.split("  ",1) for line in (base/"SHA256SUMS").read_text().splitlines())}

def md(stem,text):
    (R/f"P115_{stem}.md").write_text(text.strip()+"\n")
