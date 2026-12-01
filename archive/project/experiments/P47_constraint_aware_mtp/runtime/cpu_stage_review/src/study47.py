"""Causal state, common identities and deterministic experimental inputs."""
import hashlib
from pathlib import Path
import numpy as np

from data45 import EOS, STOI, VOCAB, WINDOW, START, START_SHA, get, data, sha
from study46 import dump

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
P46=HERE.parent/"P46_mtp_k2_replication"
P45=HERE.parent/"P45_advanced_sequence_architecture"
DATA=HERE/"data"
PLAN=data(HERE/"config/plan.json")
PHASES=("header","atoms","edge","second","image","ended","unknown")
WIDTH=len(VOCAB)
BASE_ARMS={"A1":"M1","A2":"M3"}


def key(*parts):
    return int.from_bytes(hashlib.sha256(":".join(map(str,(PLAN["sampling_seed_root"],*parts))).encode()).digest()[:8],"big")


def root(arm):
    return HERE/"runs"/arm


def v46(arm):
    return P46/"runs"/"seed_42"/BASE_ARMS[arm]


def weight_path(arm):
    if arm=="A0":
        return START,START_SHA,0
    if arm in BASE_ARMS:
        step=PLAN["updates"]
        where=v46(arm)/f"step_{step}"
    else:
        training=root("A6" if arm=="A6T" else arm)
        step=data(training/"receipt.json")["time_match"]["step"] if arm=="A6T" else PLAN["updates"]
        where=training/f"step_{step}"
    return where/"model.pt",data(where/"identities.json")["model_sha"],step


def roster():
    # Fix exactly the P46 condition distribution while extending its independent RNG namespace.
    old=data(P46/"data/roster.json")
    historic={r["rng"] for seq in old.values() for r in seq}
    historic.update(r["rng"] for r in data(P45/"data/roster.json"))
    seeds=[key("generation",j)%2**32 for j in range(PLAN["gen_count"]//PLAN["gen_batch"])]
    assert len(seeds)==len(set(seeds)) and not set(seeds)&historic
    return [dict(row,request_id=f"P47-42-{i:04d}",rng=seeds[row["batch_id"]]) for i,row in enumerate(old["42"])]


def order():
    eligible=[*PLAN["arms"],"A6T"]
    seq=np.random.default_rng(key("run order")).permutation(len(eligible))
    return [dict(arm=eligible[i],decodes=["C0","C2"] if j%2==0 else ["C2","C0"])
            for j,i in enumerate(seq)]


def atomic_npz(path,**a):
    tmp=path.with_suffix(".pending")
    with tmp.open("xb") as f:
        np.savez_compressed(f,**a)
    tmp.replace(path)
