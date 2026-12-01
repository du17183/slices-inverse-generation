"""Freeze A2's observed masks and build exact controlled variants from the sealed trace."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np

import core82
from common88 import *
from masks88 import candidates, covered_events, matched, role_counts

D=ROOT/"manifests"
A2=ROOT/"training/AdaMTP"
N=CFG["updates"]
WIDTH=415

def load_inputs():
    core82.OUT=ROOT
    tape,_=core82.tape(20000,SEED)
    raw=np.load(D/"P88_event_arrays.npz",allow_pickle=False)
    depth=np.load(D/"adam_depths.npy",mmap_mode="r",allow_pickle=False)
    actual=np.load(A2/"mask_actual_packed.npy",mmap_mode="r",allow_pickle=False)
    logs=[json.loads(l) for l in (A2/"updates.jsonl").read_text().splitlines()]
    assert actual.shape==(N,2,32,52) and len(logs)==N
    return tape,*[raw[f] for f in ("roles","event_ids","prefix_scores","lengths","valid")],depth,actual,logs

def item(inputs,i):
    tape,roles,events,scores,lengths,parsed,depth,actual,log=inputs
    d=log[i]
    warm=i<WARM
    pos=i if warm else i-WARM
    assert (d["physical_update"],d["tape_position"],d["stage"])==(i+1,pos,"warm" if warm else "joint")
    ix=tape[pos]
    width=int(max(lengths[ix]))
    r=roles[ix,:width]
    types,valid=candidates(r)
    expected=valid if warm else valid & (depth[ix,:width][None] >= np.array([2,3])[:,None,None])
    observed=np.unpackbits(actual[i],axis=-1,count=WIDTH,bitorder="little")[:,:,:width].astype(bool)
    assert np.array_equal(expected,observed) and expected.sum()==d["auxiliary_tokens"]
    assert np.array_equal(role_counts(expected,types),d["role_counts"])
    assert d["main_active_tokens"]==(0 if warm else int(lengths[ix].sum()))
    return ix,r,events[ix,:width],scores[ix,:width],parsed[ix],types,expected,d

def lock_reference():
    assert read(A2/"done.json")["mask_sha256"]==sha(A2/"mask_actual_packed.npy")
    assert read(A2/"done.json")["trace_sha256"]==sha(A2/"updates.jsonl")
    inputs=load_inputs()
    for i in range(N):
        item(inputs,i)
    freeze(D/"A2_trace_freeze.sha256",[A2/"done.json",A2/"updates.jsonl",A2/"mask_actual_packed.npy"])
    print("A2 trace verified; all 2000 effective batches match frozen original",flush=True)

CONTEXT=None

def chunk(payload):
    arm,start,end=payload
    output=np.zeros((end-start,2,32,52),np.uint8)
    receipts=[]
    for i in range(start,end):
        ix,r,e,s,parsed,types,base,record=item(CONTEXT,i)
        if arm=="StructureAware" and not parsed.all():
            raise ValueError("Invalid structure event parser input")
        stage=record["stage"]
        selection,full,counts=matched(arm,base,r,e,s,i+1,stage)
        extended=np.zeros((2,32,WIDTH),bool)
        extended[:,:,:r.shape[1]]=selection
        output[i-start]=np.packbits(extended,axis=-1,bitorder="little")
        receipts.append(dict(physical_update=i+1,tape_position=record["tape_position"],span_counts=selection.sum((1,2)).tolist(),
            role_counts=counts.tolist(),a2_role_counts=record["role_counts"],
            complete_event_greedy=full,edge_event_hist=covered_events(selection,e,r) if parsed.all() else None,
            score_percentiles=[np.quantile(s[mask],[0,.25,.5,.75,1]).tolist() if mask.any() else [] for mask in selection] if arm=="StructureAware" else None))
    return start,output,receipts

def make(arm):
    assert arm in ARMS[3:]
    verify(D/"A2_trace_freeze.sha256")
    global CONTEXT
    CONTEXT=load_inputs()
    if arm=="StructureAware" and not CONTEXT[5].all():
        dump(D/"P88_A6_blocked.json",dict(reason="Incomplete structure parser coverage"))
        raise ValueError("Invalid structure event parser input")
    start=time.monotonic()
    file=D/f"P88_mask_plan_{arm}.npy"
    tmp=file.with_name(file.name+".partial")
    report=D/f"P88_mask_plan_{arm}.jsonl"
    report_temp=report.with_name(report.name+".partial")
    out=np.lib.format.open_memmap(tmp,mode="w+",shape=(N,2,32,52),dtype=np.uint8)
    chunks=((arm,l,min(l+50,N)) for l in range(0,N,50))
    with ProcessPoolExecutor(max_workers=6 if arm=="StructureAware" else 2) as pool,report_temp.open("w") as log:
        for l,packed,receipts in pool.map(chunk,chunks,chunksize=1):
            out[l:l+len(packed)]=packed
            for t in receipts:
                log.write(json.dumps(t,allow_nan=False)+"\n")
            if l%250==0:
                print(arm,l+len(packed),N,flush=True)
    out.flush()
    del out
    tmp.replace(file)
    report_temp.replace(report)
    summary=D/f"P88_mask_plan_{arm}_receipt.json"
    dump(summary,dict(arm=arm,source_A2_sha256=sha(A2/"mask_actual_packed.npy"),steps=N,CPU_wall_s=time.monotonic()-start))
    freeze(D/f"P88_mask_plan_{arm}.sha256",[file,report,summary])
    print("PLAN COMPLETE",arm,time.monotonic()-start,flush=True)

if __name__=="__main__":
    if sys.argv[1]=="lock":
        lock_reference()
    else:
        make(sys.argv[1])
