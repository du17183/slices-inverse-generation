"""Instrument representative native calls without mixing tracing into timing baseline."""
from collections import defaultdict
import cProfile
import csv
import gzip
import json
from pathlib import Path
import pstats
import sys
import time
import tracemalloc

import numpy as np
from slices.core import SLICES

from geometry import GeometryObjective
from paired_optimize import arguments
from profile_stage2 import ROOT


def profile_lines(func,x,args):
    lines=defaultdict(int)
    end_line={}
    times={}
    wanted={func.__func__.__code__}

    def trace(frame,event,arg):
        if frame.f_code not in wanted:
            return None
        now=time.perf_counter_ns()
        if frame in times:
            lines[end_line[frame]] += now-times[frame]
        if event=="return":
            end_line.pop(frame,None)
            times.pop(frame,None)
        else:
            end_line[frame]=frame.f_lineno
            times[frame]=now
        return trace
    sys.settrace(trace)
    try:
        func(x,*args)
    finally:
        sys.settrace(None)
    return lines


def category(line,first):
    # Tag lines against their exact source text at runtime.
    source=Path(SLICES.func.__code__.co_filename).read_text().splitlines()
    text=source[line-1].strip()
    if "lattice_arcs = np.dot" in text or "inner_p = np.dot" in text:
        return "dense_arc_and_inner_matrix"
    if "convert_params(" in text or "concatenate" in text:
        return "metric_unpack"
    if "coordinates_temp" in text and "get_coordinates" in text:
        return "repeated_python_spanning_paths"
    if "distance_matrix" in text and "all_distances" in text:
        return "numpy_pair_distance_matrix"
    if "coordinates_temp_cart" in text:
        return "cartesian_transform"
    if first<=line<1595:
        return "bond_angle_python_loop_inclusive"
    if line>=1600:
        return "repulsion_python_loop_inclusive"
    return "other"


def memory(call):
    tracemalloc.start()
    try:
        call()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def main():
    with gzip.open(ROOT/"profiling/solver_inputs.jsonl.gz","rt") as f:
        examples=[json.loads(line) for line in f]
    cases=sorted(examples,key=lambda r: len(r["input"]["start"]))
    selected=[cases[j] for j in np.linspace(0,len(cases)-1,12).round().astype(int)]
    d=SLICES(relax_model="none")
    detail=[]
    timer=[]
    profiler=cProfile.Profile()
    for q in selected:
        sample=q["input"]
        args=arguments(sample)
        lo,hi=np.asarray(sample["kwargs"]["bounds"]).T
        x=np.clip(np.asarray(sample["start"]),lo,hi)
        model=GeometryObjective(args)
        for _ in range(20):
            for line,dt in profile_lines(d.func,x,args).items():
                detail.append({"id":q["id"],"nvar":len(x),"source_line":line,
                               "category":category(line,1581),"trace_ns":dt})
        original=lambda:d.func(x,*args)
        vector=lambda:model.vector(x)
        native_mem=memory(original)
        vector_mem=memory(vector)
        with profiler:
            for _ in range(60):
                original()
        for name,code,mem in (("native",original,native_mem),("vector",vector,vector_mem),
                              ("analytic_FG",lambda:model.analytic(x),None)):
            t=time.perf_counter_ns()
            repeats=200
            for _ in range(repeats):
                code()
            timer.append({"id":q["id"],"nvar":len(x),"backend":name,
                          "mean_ns":(time.perf_counter_ns()-t)/repeats,"python_traced_peak_bytes":mem})
    top=ROOT/"profiling"
    for file,rows in (("python_line_trace.csv",detail),("microbench_calls.csv",timer)):
        with (top/file).open("x") as w:
            writer=csv.DictWriter(w,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    profiler.dump_stats(top/"native_objective.pstats")
    with (top/"native_objective_cprofile.txt").open("x") as stream:
        pstats.Stats(profiler,stream=stream).sort_stats("cumulative").print_stats(45)


if __name__=="__main__":
    main()

