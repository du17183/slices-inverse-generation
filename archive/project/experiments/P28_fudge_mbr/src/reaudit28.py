"""Replay original readouts with the original structure evaluator, preserving C2."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

from io28 import *
from readout28 import decode_completion
from structure_eval import init,calculate,mkdir_output

OUT=HERE/"p27_readout_reaudit"
BASE=P27/"runs/42"


def unit():
    assert WINDOW==415 and len(VOCAB)==183 and sorted(VOCAB)==list(VOCAB)
    from io28 import STOI
    body=[STOI[w] for w in "Si 0 0 +oo".split()]
    eos=decode_completion(body+[EOS]*(WINDOW-len(body)))
    suffix=decode_completion(body+[EOS]+[BOS]*(WINDOW-len(body)-1))
    assert eos==suffix==("Si 0 0 +oo",4,"OK")
    assert decode_completion([BOS,EOS]+[EOS]*(WINDOW-2))[2]=="UNEXPECTED_BOS_IN_COMPLETION"
    assert decode_completion([EOS]*WINDOW)[2]=="EMPTY_COMPLETION"
    assert decode_completion([BOS]*WINDOW)[2]=="EOS_MISSING"
    assert decode_completion([len(VOCAB)]+[EOS]*(WINDOW-1))[2]=="INVALID_TOKEN_ID"
    assert decode_completion([EOS])[2]=="TOKEN_HORIZON_MISMATCH"


def unavailable(row,status):
    return dict(**row,status=status,syntax_valid=False,parse_ok=False,native_graph_ok=False,
        full_reconstruction=False,reasonable=False,relax_converged=None,wall_s=0.)


def uniqueness(group):
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    accepted=defaultdict(list)
    first=[]
    for r in sorted(group,key=lambda r:r["candidate_id"]):
        if not r["reasonable"]:
            continue
        s=Structure.from_dict(read(Path(r["evidence_dir"])/r["structure_json"]))
        key=s.composition.reduced_formula
        if not any(matcher.fit(s,t) and matcher.fit(t,s) for t in accepted[key]):
            accepted[key].append(s)
            first.append(r["sample_id"])
    return first


def stats(frame):
    valid=[r for r in frame if r["reasonable"]]
    proxy=[r for r in valid if r.get("eform_proxy") is not None and math.isfinite(r["eform_proxy"])]
    err=[abs(r["eform_proxy"]-r["condition"]["formation_energy_per_atom"]) for r in proxy]
    good=uniqueness(frame)
    ds=[1.-len(set(a["elements"])&set(b["elements"]))/len(set(a["elements"])|set(b["elements"]))
        for a,b in combinations(valid,2)]
    return dict(n=len(frame),syntax=sum(r["syntax_valid"] for r in frame),parsed=sum(r["parse_ok"] for r in frame),
           native_graph=sum(r["native_graph_ok"] for r in frame),reconstructed=sum(r["full_reconstruction"] for r in frame),
           reasonable=len(valid),unique=len(good),unique_ids=good,proxy_n=len(proxy),hits=sum(x<=HALF for x in err),
           proxy_mae=float(np.mean(err)) if err else None,diversity=float(np.mean(ds)) if ds else None,
           failures=dict(Counter(r["status"] for r in frame)),service_seconds=sum(r.get("wall_s") or 0. for r in frame))


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    start=time.monotonic()
    unit()
    subprocess.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=P27,check=True)
    seen=set()
    old,new=defaultdict(list),defaultdict(list)
    todo=[]
    tokens=[]
    exceptions=[]
    for arm in ARMS:
        gen=BASE/arm/"generation"
        for mode in MODES:
            for batch in range(4):
                path=gen/f"{mode}_{batch}.jsonl"
                evdir=path.with_suffix("")/"evaluation"
                src=jsonl(path)
                original=read(evdir/"outcomes.json")
                assert len(src)==len(original)==14
                if mode=="C0":
                    destination=OUT/arm/f"{mode}_{batch}"/"evaluation"
                    mkdir_output(destination)
                for r,before in zip(src,original,strict=True):
                    assert r["sample_id"]==before["sample_id"] and r["sample_id"] not in seen
                    assert r["token_ids"]==before["token_ids"]
                    assert r["checkpoint_sha256"]==read(BASE/arm/"training.json")["weight_sha256"]
                    seen.add(r["sample_id"])
                    before={**before,"evidence_dir":str(evdir)}
                    old[arm,mode].append(before)
                    body,eos,status=decode_completion(r["token_ids"])
                    assert eos==r["first_eos"]
                    if body is not None:
                        assert body==r["slices_first_eos"]
                    relation="C2_ACCREDITED_FROZEN"
                    if mode=="C2":
                        if status=="OK":
                            assert r["valid_envelope"] and r["slices"]==body,r["sample_id"]
                        else:
                            assert status=="EOS_MISSING" and r["slices"]==" ".join(VOCAB[i] for i in r["token_ids"])
                            relation="C2_HORIZON_WITHOUT_EOS_FIXED_POLICY"
                        new[arm,mode].append(before)
                    else:
                        relation=status
                        corrected={**r,"slices":body or "","decode_this":True,"evidence_dir":str(destination),
                            "readout_status":status,"corrected_valid_envelope":status=="OK"}
                        if status=="OK":
                            todo.append((str(destination),corrected))
                        else:
                            new[arm,mode].append(unavailable(corrected,status))
                    tokens.append(dict(sample_id=r["sample_id"],arm=arm,decoder=mode,batch=batch,
                    source=str(path.relative_to(ROOT)),source_sha256=digest(path),input_bos_id=BOS,
                    eos_id=EOS,first_eos=eos,decoded_prefix=body,condition=r["condition"]["formation_energy_per_atom"],
                    status=relation,old_structure_status=before["status"],old_reasonable=before["reasonable"]))
    assert len(seen)==560
    csv_out(OUT/"token_reconciliation.csv",tokens)
    scratch=HERE/"runtime"/"reaudit"
    scratch.mkdir()
    print("Raw token lock PASS",len(tokens),"C0 evaluator requests",len(todo),flush=True)
    with ProcessPoolExecutor(max_workers=24,initializer=init,initargs=(scratch,)) as work:
        for index,r in enumerate(work.map(calculate,todo),1):
            new[r["model_arm"],r["arm"]].append(r)
            if index%28==0:
                print("C0 completed",index,flush=True)
    ledger=[]
    tab=[]
    for arm in ARMS:
        for mode in MODES:
            after=sorted(new[arm,mode],key=lambda r:r["candidate_id"])
            before=sorted(old[arm,mode],key=lambda r:r["candidate_id"])
            assert len(after)==len(before)==56
            assert [r["sample_id"] for r in before]==[r["sample_id"] for r in after]
            ledger.extend(after)
            for identity,subset in (("all",set(range(4))),("center",{0,3}),("low",{1}),("high",{2})):
                prev,now=[stats([r for r in side if r["block"] in subset]) for side in (before,after)]
                if mode=="C2":
                    assert prev==now
                tab.append(dict(arm=arm,decoder=mode,scope=identity,before=prev,after=now))
    dump(OUT/"all_outcomes.json",ledger)
    dump(OUT/"metrics.json",dict(rows=len(ledger),replayed_C0=len(todo),preserved_C2=280,
            group_metrics=tab,wall_s=time.monotonic()-start,
            gpu=False))
    print("Readout and structure audit complete",len(ledger),flush=True)


if __name__=="__main__":
    main()
