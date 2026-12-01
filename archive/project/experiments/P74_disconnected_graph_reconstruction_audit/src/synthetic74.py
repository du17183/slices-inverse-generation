"""Known-coordinate fixtures and bounded calls to the frozen CPU reconstructor."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
import subprocess
import sys
import time
import traceback

import numpy as np
from slices.core import SLICES
from common74 import *
from matrix74 import analyse, tuple_text


def fixtures():
    lattice=np.diag([5.6,6.2,7.1])
    f=np.array([[.05,.08,.11],[.27,.10,.15],[.49,.12,.19],
                [.55,.55,.42],[.68,.62,.54],[.82,.67,.61]])
    axes=[(1,0,0),(0,1,0),(0,0,1)]
    ix2=[(1,1,0),(1,-1,0),(0,0,1)]
    presets=[
        ("connected6",[[0,1,2,3,4,5]],[axes]),
        ("double6",[[0,1,2],[3,4,5]],[axes,axes]),
        ("triple6",[[0,1],[2,3],[4,5]],[axes,axes,axes]),
        ("same_two_parity",[[0,1,2],[3,4,5]],[axes,ix2]),
        ("same_two_rank2",[[0,1,2],[3,4,5]],[axes,axes[:2]]),
        ("connected_index2",[[0,1,2,3,4,5]],[ix2]),
        ("connected_one_node",[[0]],[axes]),
    ]
    for name,groups,translations in presets:
        n=sum(map(len,groups))
        marks=[]  # intended pairs of vertices and explicit periodic cell copies
        for group,labels in zip(groups,translations,strict=True):
            neutral=(0,0,0)
            marks.extend((v,w,neutral) for v,w in zip(group[:-1],group[1:]))
            marks.extend((group[0],group[0],t) for t in labels)
        edges=[]
        truth_arc=[]
        for u,v,t in marks:
            a=f[u]@lattice
            b=(f[v]+t)@lattice
            var=np.linalg.solve(lattice.T,b)-f[v]
            t2=tuple(np.rint(var).astype(int).tolist())
            assert t2==t
            edges.append([u,v,*t2])
            truth_arc.append((b-a).tolist())
        yield dict(name=name,elements=["Si"]*n,known_cell_A=lattice.tolist(),truth_frac=f[:n].tolist(),
                   intended_components=groups,input_edges=edges,truth_cartesian_arcs=truth_arc,
                   slices=tuple_text(["Si"]*n,edges))


def subcase(fixture):
    host()
    slicer=SLICES(relax_model="none")
    text=fixture["slices"]
    np.random.seed(7441)
    accepted=slicer.check_SLICES(text,strategy=4,dupli_check=False)
    slicer.from_SLICES(text,strategy=4,fix_duplicate_edge=True)
    begin=time.monotonic()
    try:
        results,_=slicer.to_structures()
        vals=[dict(cell=s.lattice.matrix.tolist(),frac=s.frac_coords.tolist(),elements=[x.symbol for x in s.species])
              for s in results]
        print("RECEIPT:"+json.dumps(dict(graph_accepted=accepted,stage_count=len(vals),geometry=vals,
              seconds=time.monotonic()-begin)))
    except Exception as exc:
        print("RECEIPT:"+json.dumps(dict(graph_accepted=accepted,stage_count=0,
              error=repr(exc),traceback=traceback.format_exc(),seconds=time.monotonic()-begin)))


def original_call(fixture):
    scratch=H/".runtime"/fixture["name"]
    scratch.mkdir(exist_ok=True)
    try:
        r=subprocess.run([sys.executable,str(H/"src/synthetic74.py"),"--fixture",fixture["name"]],
                         cwd=scratch,capture_output=True,text=True,timeout=25)
        (H/"synthetic_tests"/f"{fixture['name']}_native.log").write_text(r.stdout+r.stderr)
        records=[json.loads(line.removeprefix("RECEIPT:")) for line in r.stdout.splitlines() if line.startswith("RECEIPT:")]
        return records[0] if records else dict(stage_count=0,error=f"child returned {r.returncode}",fallback=False)
    except subprocess.TimeoutExpired as exc:
        (H/"synthetic_tests"/f"{fixture['name']}_native.log").write_text(repr(exc)+"\n"+str(exc.stdout)+"\n"+str(exc.stderr))
        return dict(stage_count=0,error="25-second CPU synthetic cap",fallback=False)


def constrained_truth(fixture,mat,components):
    f=np.array(fixture["truth_frac"])
    L=np.array(fixture["known_cell_A"])
    A=mat["incidence"]
    V=mat["voltage"]
    edges=A@f+V
    evaluated=edges@L
    truth={tuple(k):np.array(v) for k,v in zip(fixture["input_edges"],fixture["truth_cartesian_arcs"],strict=True)}
    expected=np.asarray([truth[tuple(e)] for e in mat["edges"]])
    truth_rhs_residual=float(np.max(np.abs(expected-evaluated)))
    assert truth_rhs_residual < 1e-10
    X=np.zeros_like(f)
    chosen=[i for i in range(len(f)) if i not in [g[0] for g in components]]
    if chosen:
        X[chosen]=np.linalg.lstsq(A[:,chosen],edges-V,rcond=None)[0]
    F=f.copy()
    for group in components:F[group]-=f[group[0]]
    solution_error=float(np.sqrt(np.mean(np.sum(((F-X)@L)**2,axis=1))))
    assert solution_error < 1e-10
    out=dict(known_edge_rhs_max_error_A=truth_rhs_residual,known_edge_root_rec_RMSD_A=solution_error,
             gauges="one origin per component as representation, never used for a merged CIF")
    if len(components)>1:
        # A second analytic geometry witness, not an estimate of relative placement.
        other=f.copy()
        other[components[-1]]+=np.array([.047,.011,-.031])
        assert np.allclose(A@other+V,edges,atol=1e-13,rtol=0)
        i,j=components[0][0],components[-1][0]
        old=np.linalg.norm(((f[j]-f[i])-np.rint(f[j]-f[i]))@L)
        new=np.linalg.norm(((other[j]-other[i])-np.rint(other[j]-other[i]))@L)
        assert abs(old-new)>1e-4
        out.update(second_geometry_truth_frac=other.tolist(),intercomponent_root_distance_A=[float(old),float(new)])
    return out


def norm_rmsd(p, fixture):
    f=np.array(fixture["truth_frac"])
    L=np.array(fixture["known_cell_A"])
    y=np.array(p["frac"])
    if f.shape!=y.shape:return None
    delta=y-y[0]-f+f[0]
    delta-=np.rint(delta)
    return float(np.sqrt(np.mean(np.sum((delta@L)**2,axis=1))))


def historical_upstream():
    history=read(H/"periodic_graph/disconnected_145.json")
    observations=[]
    p=SLICES(relax_model="none")
    fn=p.get_inner_p_target.__code__
    for item in (q for q in history if q["historical_group"]=="UPSTREAM_OTHER"):
        p.from_SLICES(item["original_slices"],strategy=4,fix_duplicate_edge=True)
        buf=io.StringIO()
        events=[]
        def trace(frame,event,detail):
            if frame.f_code!=fn:return None
            if event=="exception":
                exc,value,_=detail
                event=dict(line=frame.f_lineno,exception=exc.__name__,message=str(value))
                if frame.f_lineno==1201:
                    trace_vars=frame.f_locals
                    x,y=(trace_vars[k] for k in ("index_x","index_y"))
                    a=trace_vars["inner_p_target"]
                    event.update(angle_bond_indices=[int(x),int(y)],sqrt_inputs=[float(a[x,x]),float(a[y,y])])
                events.append(event)
            return trace
        with redirect_stdout(buf),redirect_stderr(buf):
            sys.settrace(trace)
            try: result=p.get_inner_p_target()
            finally: sys.settrace(None)
        observations.append(dict(sample_id=item["sample_id"],exception_events=events,log=buf.getvalue(),
                                 targets_returned=result is not None,historical_worker_log=item["worker_log"]))
    write("reconstruction/three_upstream_replay.json",observations)
    print("three original GFN-FF target-only calls:",[x["exception_events"] for x in observations])


def main():
    host()
    if len(sys.argv)>1 and sys.argv[1]=="--fixture":
        subcase(next(x for x in fixtures() if x["name"]==sys.argv[2]))
        return
    if len(sys.argv)>1 and sys.argv[1]=="--upstream-only":
        historical_upstream()
        return
    start=time.monotonic()
    slicer=SLICES(relax_model="none")
    out=[]
    for fixture in fixtures():
        summary,mat=analyse(slicer,fixture["slices"],7441)
        analytic=constrained_truth(fixture,mat,summary["component_nodes"])
        r=original_call(fixture)
        if r.get("geometry"):
            r["relative_fractional_in_truth_cell_RMSD_A"]=[norm_rmsd(x,fixture) for x in r["geometry"]]
        np.savez_compressed(H/"synthetic_tests"/(fixture["name"]+"_matrices.npz"),**mat)
        out.append(dict(fixture=fixture,source_matrix=summary,geometry_certificate=analytic,original_call=r))
        print(fixture["name"],summary["quotient_components"],summary["lift_components"],r["stage_count"],
              r.get("error"),flush=True)
    write("synthetic_tests/results.json",dict(cases=out,elapsed=time.monotonic()-start))

if __name__=="__main__":main()
