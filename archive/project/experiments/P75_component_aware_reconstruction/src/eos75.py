"""Replay original C2 traces and execute CIF interface on frozen EOS witnesses."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from contextlib import redirect_stdout,redirect_stderr
import hashlib
import io
from pathlib import Path
import signal
import sys
import time
import warnings

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter
from slices.core import SLICES
from common75 import *
from common73 import vocabularies
from constraints import Grammar
from mask30 import Masks,Prefix
from validators74 import accept
from matrix74 import data,tuple_text
from component_reconstructor import ComponentAwareReconstructor
sys.path.insert(0,str(H/"eos_patch/P75C_eos_reserve_patch"))
from eos_reserve import allowed_with_eos_reserve


class StandardReached(Exception):
    pass


class StandardTimeout(BaseException):
    pass


def standard_legacy(text,sid,seed):
    """Execute real legacy flow through standard structure; no optimizer or final relax."""
    slicer=SLICES(relax_model="none")
    slicer.from_SLICES(text,strategy=4,fix_duplicate_edge=True)
    frame_code=slicer.to_structures.__code__
    result={}
    def trace(frame,event,arg):
        if frame.f_code!=frame_code:return None
        if event=="line" and frame.f_lineno==1863:
            result["structure"]=frame.f_locals["structure_recreated_std"]
            raise StandardReached
        return trace
    def alarm(signum,frame):
        raise StandardTimeout("8-second CPU stage-1 interface cap")
    log=io.StringIO()
    previous=signal.signal(signal.SIGALRM,alarm)
    with redirect_stdout(log),redirect_stderr(log),warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            np.random.seed(seed)
            signal.setitimer(signal.ITIMER_REAL,8)
            sys.settrace(trace)
            slicer.to_structures()
            raise RuntimeError("Original stage-1 boundary did not intercept")
        except StandardReached:
            pass
        except (StandardTimeout,ValueError,TypeError,KeyError,ArithmeticError,RuntimeError,np.linalg.LinAlgError,TimeoutError) as exc:
            return dict(status="NUMERICAL_FAILURE",stage1=False,error=repr(exc),stage="STAGE1_DEADLINE" if isinstance(exc,StandardTimeout) else "LEGACY_STANDARD",log=log.getvalue())
        finally:
            sys.settrace(None)
            signal.setitimer(signal.ITIMER_REAL,0)
            signal.signal(signal.SIGALRM,previous)
    st=result["structure"]
    preliminary=st.as_dict()
    obj=dict(status="UNDERDETERMINED",stage1=True,stage="LEGACY_STANDARD_ONLY",log=log.getvalue(),
             structure=preliminary,structure_sha256=digest(preliminary),cif_roundtrip=False,geometry_checked=False)
    try:
        # Inspect the real serializer, but no formal new CIF file will leave this audit.
        encoded=str(CifWriter(st,symprec=None))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            loaded=Structure.from_str(encoded,fmt="cif")
        if len(loaded)!=len(st) or loaded.composition!=st.composition or not np.isfinite(loaded.frac_coords).all():
            raise ValueError("Standard intermediate CIF changes composition/cardinality or has nonfinite coordinates")
        obj["cif_roundtrip"]=True
        obj["diagnostic_cif_sha256"]=hashlib.sha256(encoded.encode()).hexdigest()
        from pymatgen.analysis.structure_matcher import StructureMatcher
        obj["frozen_matcher_roundtrip"]=bool(StructureMatcher(ltol=.2,stol=.3,angle_tol=5).fit(st,loaded))
    except (ValueError,TypeError,RuntimeError) as exc:
        obj["serialization_error"]=repr(exc)
    return obj


def parser_roundtrip(g,text):
    raw,edges,el,sg=data(g.parser,text)
    words=text.split()
    head=words[:next(i for i,w in enumerate(words) if w in g.elements)]
    return tuple_text(el,raw.edges,head)==text


def routed_worker(body,sid,seed):
    host()
    start=time.monotonic()
    r=ComponentAwareReconstructor().reconstruct(body,sample_id=sid,seed=seed,backend=standard_legacy)
    return r,time.monotonic()-start


def main():
    host()
    start=time.monotonic()
    g=Grammar(vocabularies()[0])
    masks=Masks(g)
    eos=g.stoi["<"]
    cached={r["id"]:r for r in read(H/"eos_patch/archive_1466.json")} if "--redo-34" in sys.argv else {}
    rawrows=[r for r in stream(P73/"manifests/C0_C2_original_generation.jsonl.gz") if r["arm"]=="C2"]
    recorded={r["sample_id"]:r for r in stream(P73/"manifests/C0_C2_original_outcomes.jsonl.gz") if r["arm"]=="C2"}
    w={r["sample_id"]:r for r in read(P74/"eos_replay/34_trajectories.json")}
    regression=[]
    outcomes=[]
    pending=[]
    interfaces_sha=sha(H/"src/component_reconstructor.py")
    probe_sha=sha(H/"src/eos75.py")
    for row in rawrows:
        t0=time.monotonic()
        sid=row["sample_id"]
        raw=row["token_ids"]
        if sid in cached:
            prior=cached[sid]
            assert prior["raw_tokens"]==raw and prior["first_eos"]==row["first_eos"]
            assert prior["new_implementation"]==sha(H/"eos_patch/P75C_eos_reserve_patch/eos_reserve.py")
            regression.append(prior)
            continue
        old=Prefix(g)
        new=Prefix(g)
        emitted=[]
        first_removed=None
        end=None
        for i,token in enumerate(raw):
            assert token in masks.allowed_ids(old,415-i)
            if first_removed is None:
                new_ids=allowed_with_eos_reserve(new,415-i,masks)
                assert (eos in new_ids)==(eos in masks.allowed_ids(old,415-i))
                if token in new_ids:
                    emitted.append(token)
                    new.append(g.itos[token])
                else:
                    first_removed=i
            old.append(g.itos[token])
            if token==eos:
                end=i
                break
        seed=row["rng_seed"]+row["candidate_id"]
        if sid not in w:
            assert first_removed is None and row["first_eos"]==end and emitted==raw[:end+1]
            assert all(i==eos for i in raw[end+1:])
            assert [*emitted,*([eos]*(414-end))]==raw
            text=" ".join(new.words)
            assert text==row["slices"]
            check=accept(g,text,seed)
            assert check["passed"]==recorded[sid]["native_graph_ok"] or recorded[sid]["status"]=="WATCHDOG_TIMEOUT"
            if recorded[sid]["status"]=="WATCHDOG_TIMEOUT": assert check["passed"]
            # Archive checker flags may be synthetic false due to worker timeout.
            # The identical underlying text passes both checker calls.
            if recorded[sid]["status"]=="WATCHDOG_TIMEOUT":
                assert check==accept(g,row["slices"],seed)
            result=dict(id=sid,status="RETAINED",first_eos=end,full_raw_sha256=digest(raw),
                        input_sha256=digest(row["token_ids"]),raw_tokens=raw,unchanged=True,native=check,
                        native_archived=recorded[sid]["native_graph_ok"],old_status=recorded[sid]["status"])
            result["seconds"]=time.monotonic()-t0
            result["output_sha256"]=digest(result)
            result["old_implementation"]=sha(P74/"eos_replay/P74C_eos_reserve_patch/eos_reserve.py")
            result["new_implementation"]=sha(H/"eos_patch/P75C_eos_reserve_patch/eos_reserve.py")
            regression.append(result)
            continue
        wt=w[sid]
        assert first_removed==wt["first_removed"] and row["first_eos"] is None
        assert raw==wt["token_ids"]
        for i,word in enumerate(wt["patched_suffix"],first_removed):
            assert g.stoi[word] in allowed_with_eos_reserve(new,415-i,masks)
            emitted.append(g.stoi[word])
            new.append(word)
        assert new.phase=="ended" and emitted[-1]==eos
        body=" ".join(new.words)
        ok_parse=parser_roundtrip(g,body)
        check=accept(g,body,seed)
        assert ok_parse and check["passed"]
        result=dict(id=sid,source_file=row["source"],input_sha256=digest(raw),old_status="NO_EOS",
                    original=raw,first_removed=first_removed,final_original=wt["last_complete"],
                    suffix=wt["patched_suffix"],slices=body,patched_token_ids=emitted,
                    first_eos=len(emitted)-1,remaining_at_first_removed=415-first_removed,
                    closed_state=wt["first_removed_state"],native=check,parser_roundtrip=ok_parse,
                    selected_C2_legal=True,cif_unique=False,full_reasonable="NOT_AVAILABLE_UNREFINED",
                    old_implementation=sha(P74/"eos_replay/P74C_eos_reserve_patch/eos_reserve.py"),
                    new_implementation=interfaces_sha,probe_implementation=probe_sha)
        pending.append((result,seed))

    workers=3 if os.getloadavg()[0]<0.4*len(os.sched_getaffinity(0)) else 2
    def consume(r,elapsed,out):
        r.update(status=out["status"],error=out.get("error"),seconds=elapsed,
                 output_sha256=digest(out),reconstruction=out)
        outcomes.append(r)
        print(r["id"],r["status"],out.get("legacy",{}).get("stage"),flush=True)

    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn")) as pool:
        tasks=[(r,pool.submit(routed_worker,r["slices"],r["id"],seed)) for r,seed in pending]
        for r,future in tasks:
            out,elapsed=future.result()
            consume(r,elapsed,out)
    assert len(regression)==1466 and len(outcomes)==34
    write("eos_patch/archive_1466.json",regression)
    write("eos_patch/replay_34.json",outcomes)
    csvout("regression/eos_1466.csv",[{k:v for k,v in r.items() if k not in {"raw_tokens","native"}} for r in regression])
    columns=("id","old_status","status","error","seconds","input_sha256","output_sha256","old_implementation",
             "new_implementation","probe_implementation","first_eos","cif_unique","full_reasonable")
    csvout("regression/eos_34.csv",[{k:r[k] for k in columns}|
        dict(legacy_standard=r["reconstruction"].get("legacy",{}).get("stage1",False),
             diagnostic_roundtrip=r["reconstruction"].get("legacy",{}).get("cif_roundtrip",False))
        for r in outcomes])
    s=dict(original=34,eos=34,parser=34,replay=34,native=34,cif_unique=0,
           reasonable_verified=0,statuses=Counter(x["status"] for x in outcomes),
           legacy_standard=sum(x["reconstruction"].get("legacy",{}).get("stage1",False) for x in outcomes),
           legacy_roundtrip=sum(x["reconstruction"].get("legacy",{}).get("cif_roundtrip",False) for x in outcomes),
           legacy_frozen_matcher_roundtrip=sum(x["reconstruction"].get("legacy",{}).get("frozen_matcher_roundtrip",False) for x in outcomes),
           retained=1466,worker_limit=workers,native_retained_positive=sum(x["native"]["passed"] for x in regression),
           native_retained_negative=sum(not x["native"]["passed"] for x in regression),elapsed=time.monotonic()-start)
    write("statistics/eos.json",s)
    print(s,flush=True)


if __name__=="__main__":main()
