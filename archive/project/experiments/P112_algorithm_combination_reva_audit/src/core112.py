from collections import Counter,defaultdict
from io111 import *
H=Path(__file__).resolve().parents[1]
E=H.parent; M=H/"manifests"; D=H/"data"; L=H/"logs"; R=H/"reports"
P111=E/"P111_diversity_preserving_generation"
P93=E/"P93_pra_k2_synergy_validation"
P97=E/"P97_multitarget_pra_k2_validation"
P104=E/"P104_equivalence_aware_transformer_pilot"
P29=E/"P29_serialization_cfg"
ARMS=("MLE","K2","PRA")
SEEDS=(9301,9302,9303)
def md(fname,text): (R/("P112_"+fname+".md")).write_text(text.strip()+"\n")
def checked(p,digest): assert sha(p)==digest,p
def key112(*parts):return text_sha("P112|"+"|".join(map(str,parts)))
def check_pre():
    for l in (M/"prereg.sha256").read_text().splitlines():
        h,f=l.split("  ",1);checked(H/f,h)
def roster(stage):
    return read(M/("pilot_targets.json" if stage=="pilot" else "test_targets.json"))
