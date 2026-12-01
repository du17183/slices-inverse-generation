"""Run the two frozen selectors from the same candidate pool."""
from itertools import product
import time

from core113 import *
from select111 import measure, take

G = {f"G{p}{k}{d}": (("PRA-K2" if k else "PRA") if p else ("K2" if k else "MLE"),
                      "D4" if d else "D2") for p,k,d in product(range(2), repeat=3)}


def selected(pool, method, k=8, r=3):
    rows_, distances = pool["rows"], pool["distance"]
    assert len(rows_) == k
    out, log = take(rows_, distances, method, r, pool["seed"], pool["target_id"])
    assert len(set(out)) == r
    return out, log


def eligible(row):
    return bool(row["valid"] and row["score"] is not None and row["fingerprint"] and row["P0_error"] <= .35)


def test():
    def toy(valid, error, fingerprint=True):
        return dict(valid=valid, score=None if error is None else 1-error, P0_error=error, fingerprint=fingerprint)
    candidates=[toy(True,.1),toy(True,.11),toy(True,.2),toy(True,.35),toy(True,.6),
                toy(False,None),toy(False,None),toy(False,None)]
    d = [[0.]*8 for _ in range(8)]
    for i,a,b in [(0,1,.06),(0,2,.7),(0,3,.5),(2,3,.5),(2,1,.04)]:
        d[i][a]=d[a][i]=b
    pool=dict(rows=candidates, distance=d, seed=9301, target_id="toy")
    assert selected(pool,"D2")[0] == [0,1,2]
    assert selected(pool,"D4")[0] == [0,2,3]
    assert [i["reason"] for i in selected(pool,"D4")[1]] == ["quality-start","MaxMin","MaxMin"]
    assert eligible(candidates[3]) and not eligible(candidates[4])
    x=[*candidates]
    x[2:4]=[toy(True,.65)]*2
    fallback, log = selected(pool|{"rows":x},"D4")
    assert fallback == [0,1,4] and log[-1]["reason"]=="quality-fallback"
    empty = selected(pool|{"rows":[toy(False,None)]*8},"D4")[1]
    assert all(x["reason"]=="quality-fallback" for x in empty)
    assert len(G) == len(set(G.values())) == 8
    c = read(M/"cpu_generation_gate.json")
    assert c["status"]=="PASS" and set(c["models"])==set(ARMS) and c["max_abs"]<=1e-4
    save(M/"cpu_gate.json", dict(status="PASS",generation=c, rules=[
        "D2 quality rank", "D4 anchor/MaxMin", "inclusive quality cutoff",
        "D2 fallback when eligible quota exhausted", "all invalid retained as failed output slots", "eight cells"]))
    print("CPU selectors and B2 PASS",c,flush=True)


def run(stage):
    root = D/stage
    pools = read(root/"pools.json")
    raw = read(root/"generated.json")
    receipt=read(root/"generation_receipt.json")
    check(root/"generated.json",receipt["generated_sha256"])
    assert len(raw)==len(pools)*8
    byraw={r["record_id"]:r for r in raw}
    assert len(byraw)==len(raw)
    rowset=set()
    random=defaultdict(dict)
    measures, basins, events = [], [], []
    durations = Counter()
    for p in pools:
        model, seed, target = p["policy"], p["seed"], p["target_id"]
        assert model in ARMS and seed in SEEDS
        body = p["rows"]
        for row in body:
            r=byraw[row["id"]]
            assert (r["method"],r["training_seed"],r["target_id"],r["draw_index"])==(model,seed,target,row["draw"])
            assert row["id"] not in rowset
            rowset.add(row["id"])
            group=random[seed,target,row["draw"]]
            assert model not in group
            group[model]=(r["rng_stream_id"],r["rng"],r["tape_sha256"],tuple(r["prompt"]),
                          r["reference_gap"],r["target_system"],row["target"],row["composition"])
        flags = [eligible(r) for r in body]
        common=dict(model=model,seed=seed,target=target,composition=body[0]["composition"],system=body[0]["system"],
                    eligible_n=sum(flags),K=8,pool_mean_P0_MAE=mean([r["P0_error"] for r in body]))
        record=measure(p,list(range(8)),8)
        basins.append(common | record)
        for tag,(tag_model,method) in G.items():
            if tag_model != model:
                continue
            t=time.perf_counter()
            chosen, log = selected(p,method)
            dt = time.perf_counter()-t
            durations[tag]+=dt
            num=Counter(x["reason"] for x in log)
            measures.append(common | dict(group=tag,R=3,method=method,quality_fallback=num["quality-fallback"],
                 maxmin=num["MaxMin"],quality_anchor=num["quality-start"],selector_seconds=dt) | measure(p,chosen,8))
            by_pick={x["candidate"]:x for x in log}
            for row in body:
                i=row["draw"]
                hit=by_pick.get(i)
                events.append(dict(group=tag,model=model,seed=seed,target=target,candidate=row["id"],
                    draw=i,valid=row["valid"],eligible=flags[i],P0_error=row["P0_error"],p0_score=row["score"],
                    selected=hit is not None, rank=chosen.index(i)+1 if hit else None,
                    reason=hit["reason"] if hit else ("quality_filtered" if not flags[i] and method=="D4" else "not_selected"),
                    selection_score=hit["selection_score"] if hit else None))
    assert rowset==set(byraw) and all(set(v)==set(ARMS) and len(set(v.values()))==1 for v in random.values())
    assert len(measures)==len(pools)*2 and len(events)==len(raw)*2
    emit(root/"pool_by_target_seed.csv",basins)
    save(root/"eight_group_selection.json",measures)
    emit(root/"eight_group_by_target_seed.csv",measures)
    emit(root/"selection_ledger.csv",events)
    save(root/"selection_timing.json",dict(durations))
    print(stage,len(pools),len(measures),len(events),flush=True)


def mean(nums):
    a=[x for x in nums if x is not None]
    return sum(a)/len(a) if a else None


if __name__=="__main__":
    import sys
    if sys.argv[1]=="cpu":
        test()
    else:
        run(sys.argv[1])
