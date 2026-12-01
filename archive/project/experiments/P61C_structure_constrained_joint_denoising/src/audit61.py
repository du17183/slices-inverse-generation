"""Read the sealed P60 tape and replay C2 without touching past artifacts."""
from collections import Counter
import csv

from common61 import E,H,ROOT,P60,load,dump,digest,D_CKPT,D_SHA,A_CKPT,A_SHA
from data60 import G,VOCAB,BOS,EOS
from mask30 import Masks,Prefix,lower_bound

IDX=set(G.indices)
LABEL=set(G.labels)
ARMS=("B3","B4","B5","B6")


def verdict(raw,remaining_horizon=415):
    tracker=Prefix(G)
    rules=Masks(G)
    eos=raw.index(EOS) if EOS in raw else None
    limit=len(raw) if eos is None else eos+1
    for i,tid in enumerate(raw[:limit]):
        remaining=remaining_horizon-i
        allowed=rules.allowed_ids(tracker,remaining)
        tok=VOCAB.get(tid,"[INVALID]")
        if tid not in allowed:
            phase=tracker.phase
            missing=set(range(tracker.n))-tracker.covered
            if tid==EOS:
                kind="EOS_UNCOVERED" if phase=="edge" and missing else "EOS_INCOMPLETE_OR_PHASE"
            elif phase=="image" and tok not in LABEL:
                kind="LABEL_WRONG_TYPE"
            elif phase in {"atoms","edge","second"} and tok not in IDX:
                kind=f"{'V' if phase=='second' else 'U'}_WRONG_TYPE" if (phase!="atoms" or tok not in G.elements) else "NODE_DECLARATION_BUDGET_OR_CAP"
            elif phase in {"edge","atoms","second"} and tok in IDX and G.indices[tok]>=tracker.n:
                kind=f"{'V' if phase=='second' else 'U'}_UNDECLARED"
            elif phase in {"edge","atoms","second","image"}:
                kind="CLOSURE_BUDGET"
            else:
                kind="HEADER_OR_GRAMMAR"
            return dict(at=i+1,stage=phase,edited=tok,cause=kind,legal_ids=list(allowed),declared=tracker.n,
                        u=tracker.u,v=tracker.v,coverage=sorted(tracker.covered),missing=sorted(missing),
                        remaining=remaining,closure_lower_bound=lower_bound(len(missing)),
                        period=tok if phase=="image" else None)
        tracker.append(tok)
    if eos is None or tracker.phase!="ended":
        return dict(cause="EOS_MISSING",at=None,stage=tracker.phase,declared=tracker.n,coverage=sorted(tracker.covered))
    return dict(cause="C2_PASS",at=None,stage=tracker.phase)


def historical():
    identity={}
    for file,expected in ((D_CKPT,D_SHA),(A_CKPT,A_SHA)):
        assert digest(file)==expected
        identity[str(file.relative_to(ROOT))]=expected
    for n in (30,43,44,46,48,58,60):
        for box in sorted(E.glob(f"P{n}*")):
            for loc in sorted((box/"reports").glob(f"P{n}*decision.md")):
                identity[str(loc.relative_to(ROOT))]=digest(loc)
    for file in (E/"P30_constrained_curriculum/src/mask30.py",
                 E/"P30_constrained_curriculum/src/sample30.py",
                 E/"P43_structured_sequence_research/scripts/event43.py",
                 E/"P44_grammar_aware_event_denoising/config/design.json",
                 E/"P48_mtp_auxiliary_task_optimization/src",
                 P60/"src/mdlm60.py",P60/"src/edit60.py",P60/"src/generate60.py",
                 P60/"reports/P60_preregistered_analysis.md",ROOT/"configs/development.json"):
        if file.is_file():
            identity[str(file.relative_to(ROOT))]=digest(file)
        elif file.is_dir():
            for f in file.glob("*.py"):
                identity[str(f.relative_to(ROOT))]=digest(f)
    dump("manifests/historical_sources.json",identity)
    used=[P60/"metrics"/f"{f}.json" for f in ("analysis","arm_costs","structure_identity")]
    used.extend(sorted((P60/"generation/main").glob("block_*.json")))
    index={x.split(maxsplit=1)[1].removeprefix("./"):x.split(maxsplit=1)[0]
                                        for x in (P60/"SHA256SUMS").read_text().splitlines()}
    for p in used:
        assert digest(p)==index[str(p.relative_to(P60))],p
    out={}
    for p in (P60/"reconstruction/main").glob("*.json"):
        for r in load(p):
            out[r["sample_id"]]=r
    stitched=load(P60/"metrics/analysis.json")
    clocks=load(P60/"metrics/arm_costs.json")
    novel={r["sample_id"]:r["structure_class"] for r in load(P60/"metrics/structure_identity.json") if r["novel"] is True}
    by_arm={k:sorted([r for r in out.values() if r["arm"]==k],key=lambda r:r["candidate_id"]) for k in ("B0","B1","B5")}
    base={novel[r["sample_id"]] for r in by_arm["B0"] if r["sample_id"] in novel}
    limits=stitched["maximum_common_budget"]
    rec={}
    for arm in ("B1","B5"):
        written=[]
        spent_cpu=spent_gpu=0
        for b in clocks[arm]:
            if spent_cpu+b["cpu"]>limits["cpu_s"]+1e-9 or spent_gpu+b["device_span_s"]>limits["device_s"]+1e-9:
                break
            written.append(b["block"])
            spent_cpu+=b["cpu"]
            spent_gpu+=b["device_span_s"]
        rows=[r for r in by_arm[arm] if r["block"] in written]
        extra={novel[r["sample_id"]] for r in rows if r["sample_id"] in novel}
        rec[arm]=dict(requests=len(rows),gpu_s=spent_gpu,cpu_s=spent_cpu,combined=len(base|extra),added=len(extra-base))
    assert (rec["B5"]["combined"],rec["B1"]["combined"])==(643,401)
    dump("metrics/p60_budget_replay.json",dict(base=len(base),cap=limits,results=rec,
          base_gpu_s=sum(b["device_span_s"] for b in clocks["B0"]),base_cpu_s=sum(b["cpu"] for b in clocks["B0"]),
          cost_cutoff="Retrospective inspected block costs; caps set using whole formal streams; no selection by success."))

    rows=[]
    counts={}
    for block in sorted((P60/"generation/main").glob("block_*.json")):
        f=load(block)
        for arm in ARMS:
            for r,b in zip(f[arm][0],f["B0"][0],strict=True):
                assert r["request_id"]==b["request_id"]
                rr=out[r["sample_id"]]
                g=verdict(r["token_ids"])
                if r["fixed_token_ok"] is None:
                    g["cause"]="INELIGIBLE"
                elif g["cause"]=="C2_PASS" and not rr["reasonable"]:
                    g["cause"]=rr["status"] if rr["status"]!="FULL_ENDPOINT" else "UNREASONABLE_ENDPOINT"
                at=g["at"]
                g.update(arm=arm,sample=r["sample_id"],request=r["request_id"],original=None if at is None else VOCAB[b["token_ids"][at-1]],
                         was_masked=at in r.get("policy_mask_slots",[]),historical_status=rr["status"])
                rows.append(g)
    assert len(rows)==2000
    for arm in ARMS:
        counts[arm]=dict(Counter(r["cause"] for r in rows if r["arm"]==arm))
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (H/"metrics/P61C_failure_taxonomy.csv").open("w",newline="") as fd:
        w=csv.DictWriter(fd,fields)
        w.writeheader()
        w.writerows(rows)
    dump("metrics/p60_failure_counts.json",counts)
    print(counts,flush=True)


if __name__=="__main__":
    historical()
