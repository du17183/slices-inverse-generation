"""Recompute endpoint, distance, gate and pointer metrics from sealed tensors."""
from io import BytesIO
from pathlib import Path

import numpy as np

from integrity import ARMS, HOME, LABEL, SEEDS, SOURCES, dump, index, read, save_input_index, tracked, write_csv

DIST=((0,32,"0–32"),(33,64,"33–64"),(65,96,"65–96"),(97,128,"97–128"),(129,415,">128"),(97,415,">96"))
CANDIDATES=((1,5,"1–5"),(6,10,"6–10"),(11,15,"11–15"),(16,20,"16–20"))


def mean(x):
    return float(np.mean(x,dtype=np.float64)) if len(x) else None


def variance(x):
    return float(np.var(x,ddof=1,dtype=np.float64)) if len(x)>1 else None


def collect(seed,arm):
    base=SOURCES[93]/"manifests/references"/str(seed)
    item=read(base/f"{arm}.json")
    path=base/f"{arm}.npz"
    import hashlib
    raw=tracked(path)
    assert hashlib.sha256(raw).hexdigest()==item["file_sha"]
    with np.load(BytesIO(raw),allow_pickle=False) as x:
        matrix={k:x[k] for k in x.files}
    idx=read(SOURCES[92 if seed==9201 else 93]/"runs"/str(seed)/"manifests"/"input_identity.json")
    valfile=Path(idx["validation_path"])
    vals=tracked(valfile)
    assert hashlib.sha256(vals).hexdigest()==idx["validation_sha256"]
    import json
    val={row["group"]:row for row in json.loads(vals)}
    assert len(item["rows"])==128 and len(set(item["rows"]))==128
    y=[val[k] for k in item["rows"]]
    roles=np.array([y[j]["roles"][i] for j,i in zip(matrix["structure"],matrix["position"],strict=True)])
    tokens=np.array([y[j]["ids"][i+1] for j,i in zip(matrix["structure"],matrix["position"],strict=True)])
    assert np.array_equal(tokens,matrix["target"]) and set(roles)=={2,3}
    assert all(0<=v<20 for v in matrix["reference_index"])
    rr=matrix["declarations"][np.arange(len(tokens)),matrix["reference_index"]]
    assert np.array_equal(rr,matrix["declaration_position"])
    assert np.array_equal(matrix["position"]-matrix["declaration_position"],matrix["gap"])
    # Candidate list includes the declaration consumed as anchor input, before the prediction target.
    reachable=(matrix["declarations"]>=0)&(matrix["declarations"]<=matrix["position"][:,None])
    assert np.array_equal(reachable.sum(1),matrix["candidate_count"])
    matrix["roles"]=roles
    matrix["swap_endpoint_nll_delta"]=matrix["swapped_nll"]+np.log(matrix["raw_probability"].clip(1e-30))
    if "pointer_distribution" in matrix:
        dist=matrix["pointer_distribution"]
        legal=matrix["pointer_candidates"]
        assert np.array_equal(reachable,legal)
        assert np.all(dist[~legal]==0) and np.all(dist>=0) and np.allclose(dist.sum(1),1,atol=1e-6)
        order=np.argsort(-dist,axis=1,kind="stable")
        top_5=order[:,:5]
        labels=matrix["reference_index"][:,None]
        valid_gold=legal[np.arange(len(labels))[:,None],top_5]
        matrix["pointer_top5"]=((labels==top_5)&valid_gold).any(axis=1)
        matrix["pointer_pmax"]=dist.max(1)
        matrix["pointer_pgold"]=dist[np.arange(len(labels)),labels[:,0]]
        logn=np.log(matrix["candidate_count"].clip(2))
        matrix["entropy_relative_to_uniform"]=np.where(matrix["candidate_count"]>1,matrix["pointer_entropy"]/logn,0.)
        matrix["chance_top1"]=1/matrix["candidate_count"]
    return item,matrix


FIELDS={
    "ntp_top1":"top1","ntp_top3":"top3","oov_index_top1":"unaddressable","non_index_top1":"non_index",
    "c2_reject_top1":"rejected","ntp_gold_probability":"raw_probability","legal_mass":"legal_mass",
    "legal_gold_probability":"legal_probability","pointer_top1":"pointer_top1","pointer_top3":"pointer_top3","pointer_top5":"pointer_top5",
    "pointer_entropy_nats":"pointer_entropy","normalized_pointer_entropy":"entropy_relative_to_uniform",
    "pointer_max_probability":"pointer_pmax","pointer_gold_probability":"pointer_pgold","uniform_top1":"chance_top1",
    "gate_mean":"gate","projected_true_key_l2":"pointer_norm","projected_keys_mean_cosine":"pair_cos",
    "gold_prob_pointer_off":"off_probability","gold_prob_reversed_visible_keys":"perm_probability",
    "endpoint_condition_swap_nll_delta":"swap_endpoint_nll_delta",
}


def summarize(m,mask):
    q={k:mean(m[v][mask]) if v in m else None for k,v in FIELDS.items()}
    g=m.get("gate")
    correct=m["top1"]
    y=m["candidate_count"][mask]
    q.update(n=int(mask.sum()),n_top1_errors=int((mask&~correct).sum()),average_candidates=mean(y),
        invalid_or_nonindex_top1=mean((m["unaddressable"]|m["non_index"])[mask]),
        gate_variance=variance(g[mask]) if g is not None else None,
        gate_on_ntp_correct=mean(g[mask&correct]) if g is not None else None,
        gate_on_ntp_incorrect=mean(g[mask&~correct]) if g is not None else None,
        gate_on_pointer_correct=mean(g[mask&m["pointer_top1"]]) if g is not None else None,
        gate_on_pointer_incorrect=mean(g[mask&~m["pointer_top1"]]) if g is not None else None,
        fusion_minus_off=mean((m["raw_probability"]-m["off_probability"])[mask]) if g is not None else None,
        fusion_minus_key_permutation=mean((m["raw_probability"]-m["perm_probability"])[mask]) if g is not None else None)
    return q


def selection(a,key,bins):
    return [(label,(a[key]>=l)&(a[key]<=h)) for l,h,label in bins]


def output(arm,seed,a,meta):
    sels={"overall":[("all",np.ones(len(a["gap"]),dtype=bool))],
          "distance":selection(a,"gap",DIST),"candidates":selection(a,"candidate_count",CANDIDATES),
          "declaration":selection(a,"declaration_position",((0,6,"0–6"),(7,11,"7–11"),(12,16,"12–16"),(17,415,"≥17"))),
          "role":[("U",a["roles"]==2),("V",a["roles"]==3)]}
    sels["distance_by_candidates"]=[
        (d+"/"+c,dm&cm) for d,dm in sels["distance"] for c,cm in sels["candidates"]]
    rows=[]
    for dim,groups in sels.items():
        for group,mask in groups:
            out=summarize(a,mask)
            rows.append(dict(seed=seed,arm=LABEL[arm],arm_code=arm,dimension=dim,stratum=group,
                all_token_condition_swap_nll_delta=meta["condition_swap"]["delta"] if dim=="overall" else None,**out))
    assert [r["n"] for r in rows if r["dimension"]=="overall"]==[meta["overall"]["n"]]
    for r in rows:
        if r["dimension"]=="distance":
            prev=meta["distance"][r["stratum"]]
            assert prev["n"]==r["n"] and abs(prev["top1"]-r["ntp_top1"])<1e-12
    return rows


def main():
    index()
    arrays=[]
    frozen={}
    for s in (9201,*SEEDS):
        identity=None
        for a in (("MLE","K2","PRA") if s==9201 else ARMS):
            x,y=collect(s,a)
            description=(x["rows"],y["structure"].tolist(),y["position"].tolist(),y["target"].tolist())
            if identity is not None:
                assert identity==description
            identity=description
            arrays.extend(output(a,s,y,x))
            frozen[f"{s}/{a}"]={"checkpoint":x["weight_sha"],"reference_NPZ":x["file_sha"],"live_C2":x["c2"]}
    for a in ("MLE","K2","PRA"):
        tracked(SOURCES[92]/"runs/9201/manifests"/f"heldout_{a}.json")
        tracked(SOURCES[93]/"manifests/references/9201"/f"{a}_saved_prefix_replay.json")
    write_csv(HOME/"reports/P94_pointer_distance_results.csv",arrays)
    dump(HOME/"manifests/pointer_summary.json",dict(summaries=arrays,inputs=frozen))
    save_input_index(HOME/"manifests/P94_pointer_inputs.csv")
    print("POINTER VERIFIED",len(arrays),flush=True)


if __name__=="__main__":
    main()
