"""Measure CPU graph building, prefix reparse, row memory and additive masks."""
from collections import defaultdict
import gc
import os
from statistics import mean, median
import time
import tracemalloc

import numpy as np
import torch
from torch.nn import functional as F

from common import dump,load,vocab
from constraints import Grammar
from graph_bias import RelationTape,PrefixBias,relation_codes
from prefix_graph import PrefixGraph


def update_only(g,words):
    state=PrefixGraph(g)
    for w in words:
        state.feed(w)
    return state


def incremental_packed(g,words):
    tape=RelationTape(g,capacity=len(words))
    rows=[]
    for w in words:
        tape.feed(w)
        rows.append(tape.row())
    return tape,rows


def reparse(g,words):
    rows=[]
    for i in range(len(words)):
        prefix=RelationTape(g,capacity=i+1)
        for w in words[:i+1]:
            prefix.feed(w)
        rows.append(prefix.row())
    return rows


def timed(func,repeats=5):
    output=None
    durations=[]
    for _ in range(repeats):
        start=time.perf_counter()
        output=func()
        durations.append(time.perf_counter()-start)
    return output,durations


def memory(func):
    gc.collect()
    tracemalloc.start()
    result=func()
    used,peak=tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del result
    return used,peak


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(1)
    g=Grammar(vocab())
    all_rows=load()
    measurements=[]
    breakdown={}
    for target in (100,250,415):
        rows=sorted(all_rows,key=lambda x:(abs(len(x.words)-target),x.group))[:4]
        group=[]
        for e in rows:
            words=(">",*e.words)
            n=len(words)
            _,t_state=timed(lambda:update_only(g,words))
            (state,packed),t_inc=timed(lambda:incremental_packed(g,words))
            full,t_re=timed(lambda:reparse(g,words))
            assert all(np.array_equal(a,b) for a,b in zip(packed,full,strict=True))
            state_bytes,_=memory(lambda:update_only(g,words))
            _,peak_memory=memory(lambda:incremental_packed(g,words))
            dense=np.zeros((n,n,2),dtype=np.uint8)
            for i,row in enumerate(packed):
                dense[i,:i+1]=row
            coords=torch.from_numpy(dense)[None]
            q=torch.randn(1,8,n,64)
            layer=PrefixBias(8)
            with torch.no_grad():
                native=lambda:F.scaled_dot_product_attention(q,q,q,is_causal=True)
                biased=lambda:F.scaled_dot_product_attention(q,q,q,attn_mask=layer(coords))
                native()
                biased()
                _,t_native=timed(native,10)
                _,t_bias=timed(biased,10)
            x=dict(target=target,group=e.group,split=e.split,body_length=n-1,rows=n,
                state_median_s=median(t_state),increment_median_s=median(t_inc),reparse_median_s=median(t_re),
                state_us_per_token=median(t_state)*1e6/n,increment_us_per_token=median(t_inc)*1e6/n,
                speedup=median(t_re)/median(t_inc),state_bytes=state_bytes,
                packed_rows_bytes=sum(r.nbytes for r in packed),incremental_peak_bytes=peak_memory,
                dense_codes_bytes=dense.nbytes,head_fp32_bias_bytes=4*8*n*n,
                sdpa_native_median_s=median(t_native),sdpa_bias_lookup_median_s=median(t_bias),
                incremental_samples_s=t_inc,reparse_samples_s=t_re)
            group.append(x)
            measurements.append(x)
            print({k:x[k] for k in ("target","group","increment_us_per_token","speedup","incremental_peak_bytes")},flush=True)
        breakdown[str(target)]=dict(ranges=[min(x["body_length"] for x in group),max(x["body_length"] for x in group)],
            avg_cost_us=mean(x["increment_us_per_token"] for x in group),
            avg_state_us=mean(x["state_us_per_token"] for x in group),
            avg_inc_seconds=mean(x["increment_median_s"] for x in group),
            avg_reparse_seconds=mean(x["reparse_median_s"] for x in group),
            min_speedup=min(x["speedup"] for x in group),max_peak_bytes=max(x["incremental_peak_bytes"] for x in group),
            mean_native_sdpa_ms=1000*mean(x["sdpa_native_median_s"] for x in group),
            mean_lookup_sdpa_ms=1000*mean(x["sdpa_bias_lookup_median_s"] for x in group))
    last=breakdown["415"]
    passes=(last["avg_cost_us"]<=250 and last["min_speedup"]>=2 and last["max_peak_bytes"]<=2**20)
    assert not torch.cuda.is_initialized()
    dump("data/bias_cost.json",dict(groups=breakdown,measurements=measurements,passes_cpu_budget=passes,
        hint="CPU FP32 one thread, state/row cost excludes native EOS checker and original model",
        dense_training=[dict(batch=b,length=416,heads=8,fp32_bytes=4*b*8*416**2,bf16_bytes=2*b*8*416**2,
                             relation_u8_bytes=b*416**2*2) for b in (1,16,36)]))


if __name__=="__main__":
    main()
