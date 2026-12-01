"""Judge each official view from the original CIF and retain the full CPU evidence."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import redirect_stderr,redirect_stdout
import gzip
import io
from itertools import combinations
import json
import os
import random
import signal
import time
import traceback

import numpy as np
import torch
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from slices.core import SLICES

from common import DESIGN,HERE,read_lines,load,records,seed,write

DECODER=None
MATCHER=None


class TimedDecoder(SLICES):
    """Use the unchanged fixed-cell relaxation implementation under the outer timer."""

    def relax(self,structure):
        return SLICES.relax.__wrapped__(self,structure)


def init():
    global DECODER,MATCHER
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(1)
    working=HERE/"runtime/work"/str(os.getpid())
    working.mkdir()
    os.chdir(working)
    DECODER=TimedDecoder(graph_method="econnn",relax_model=DESIGN["decode_backend"])
    MATCHER=StructureMatcher(**DESIGN["structure_matcher"])


def expire(signum,frame):
    raise TimeoutError("90 second per-view CPU reconstruction cap")


def reconstruct_one(view,source):
    result={k:view[k] for k in ("group","split","view_id","source","official")}
    result.update(status="TOKEN_OR_GRAPH_REJECTED",wall_s=0.0,match_source=False)
    if not (view["fixed_vocab"] and view["window415"] and view["parsed"] and
            view["graph_ok"] and (view["source"] or view["witness"])):
        return result,None
    started=time.monotonic()
    old=signal.signal(signal.SIGALRM,expire)
    log=io.StringIO()
    end=None
    with redirect_stdout(log),redirect_stderr(log):
        try:
            # All augmentations of a group consume the same initial CPU random stream.
            rs=seed("decode",view["group"])
            random.seed(rs)
            np.random.seed(rs)
            torch.random.default_generator.manual_seed(rs)
            signal.setitimer(signal.ITIMER_REAL,DESIGN["decode_timeout_s"])
            DECODER.unstable_graph=False
            DECODER.from_SLICES(view["slices"],strategy=4,fix_duplicate_edge=True)
            expected=Counter(DECODER.atom_symbols)
            stages,energy=DECODER.to_structures()
            result["stages"]=len(stages)
            st=stages[-1]
            actual=Counter(x.symbol for x in st.species)
            reference_ok=st.composition.reduced_formula==source.composition.reduced_formula
            geometry=bool(np.isfinite(st.frac_coords).all() and
                          np.isfinite(st.lattice.matrix).all() and
                          2<=st.volume/len(st)<=150 and
                          np.linalg.cond(st.lattice.matrix)<=30 and
                          DECODER.check_structural_validity(st))
            good=geometry and actual==expected and reference_ok
            matched=bool(good and MATCHER.fit(source,st,symmetric=DESIGN["matcher_symmetric"]))
            result.update(geometry_guard=geometry,composition_preserved=actual==expected,
                structure_match_at_last_stage=matched,sites=len(st),status="NO_REFINED_ENDPOINT")
            if len(stages)==3:
                result.update(status=("CERTIFIED_SOURCE_MATCH" if matched else "SOURCE_MISMATCH"),
                              match_source=matched)
                result["rms_scaled"]=None
                if matched:
                    rms=MATCHER.get_rms_dist(source,st)
                    result["rms_scaled"]=list(map(float,rms)) if rms is not None else None
                end=st
        except Exception as exception:
            result.update(status="TIMEOUT" if isinstance(exception,TimeoutError) else "RECONSTRUCTION_ERROR",
                          error=repr(exception),traceback=traceback.format_exc())
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
            signal.signal(signal.SIGALRM,old)
    result["wall_s"]=time.monotonic()-started
    if log.getvalue():
        result["notes"]=log.getvalue()[-16000:]
    return result,end


def job(payload):
    data,cif=payload
    original=Structure.from_str(cif,fmt="cif")
    views=[]
    outcomes={}
    for v in data["views"]:
        record,structure=reconstruct_one(v,original)
        views.append(record)
        if record["match_source"]:
            assert structure is not None
            outcomes[v["view_id"]]=structure
        if structure is not None:
            record["structure"]=structure.as_dict()
    pairs=[]
    for i,j in combinations(outcomes,2):
        pairs.append([i,j,bool(MATCHER.fit(outcomes[i],outcomes[j],symmetric=DESIGN["matcher_symmetric"]))])
    assert not torch.cuda.is_initialized()
    return dict(group=data["group"],split=data["split"],views=views,pairs=pairs)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("scope",choices=("pilot","remaining"))
    parser.add_argument("--workers",type=int,default=DESIGN["cpu_workers"])
    args=parser.parse_args()
    if args.workers<=0 or args.workers>len(os.sched_getaffinity(0)):
        parser.error("worker count exceeds the available CPU affinity")
    groups=records()
    all_inputs=read_lines("data/encoding.jsonl")
    pilot=set(load(HERE/"data/cohort_plan.json")["pilot"])
    chosen=[x for x in all_inputs if (x["group"] in pilot)==(args.scope=="pilot")]
    assert len(chosen)==(128 if args.scope=="pilot" else 2013)
    started=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init) as executor:
        jobs={executor.submit(job,(x,groups[x["group"]]["cif"])):x["group"] for x in chosen}
        with gzip.open(HERE/f"data/reconstruction_{args.scope}.jsonl.gz","xt",compresslevel=4) as output:
            for i,finished in enumerate(as_completed(jobs),1):
                output.write(json.dumps(finished.result(),ensure_ascii=False,allow_nan=False)+"\n")
                if i%20==0 or i==len(chosen):
                    output.flush()
                    print(f"{args.scope} {i}/{len(chosen)} in {time.monotonic()-started:.1f}s",flush=True)
    write(f"data/timing_{args.scope}.json",dict(scope=args.scope,workers=args.workers,
                                                groups=len(chosen),wall_s=time.monotonic()-started))
    

if __name__=="__main__":
    main()
