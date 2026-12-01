"""P75 three historical GFN-FF root-cause reproductions and numeric guard regressions."""
from contextlib import redirect_stderr,redirect_stdout
import io
import json
import time
import sys

import numpy as np
from slices.core import SLICES
from slices.gfnff_helper import run_gfnff_helper,LEGACY86_PARAM_FILE
from common75 import *
sys.path.insert(0,str(H/"gfnff_patch"))
from guarded_targets import assemble,records,sqrt_norm2,TargetDomainError


def target_source(p,text):
    p.from_SLICES(text,strategy=4,fix_duplicate_edge=True)
    nbf,orig=p.get_nbf_blist()
    return nbf,np.asarray(orig),run_gfnff_helper(nbf)


def archived_trace(p,text):
    events=[]
    p.from_SLICES(text,strategy=4,fix_duplicate_edge=True)
    code=p.get_inner_p_target.__code__
    def trace(frame,event,value):
        if frame.f_code!=code:return None
        if event=="exception":
            kind,exc,_=value
            events.append(dict(line=frame.f_lineno,kind=kind.__name__,detail=str(exc)))
        return trace
    collector=io.StringIO()
    with redirect_stdout(collector),redirect_stderr(collector):
        sys.settrace(trace)
        try: out=p.get_inner_p_target()
        finally:sys.settrace(None)
    return out,events,collector.getvalue()


def pack(v):
    return {k:v[k] for k in ("status","failure","collisions","weights")} | dict(
        radial_diagonal=v["radial"].tolist(),indices=v["indices"].tolist())


def invalid(fn):
    try:fn()
    except TargetDomainError as e:return str(e)
    raise AssertionError("Expected structured numerical rejection")


def numeric_units():
    tests=[]
    for k,x in [("positive",4.),("zero",0.),("tiny_positive",1e-18)]:
        y,u=sqrt_norm2(x)
        assert y==np.sqrt(x) and not u
        tests.append(dict(case=k,status="PASS",value=y))
    # Example bound for cancellation after two independent FP64 operand roundings.
    # The reference domain is supplied by known exact nonnegative squared norm (zero).
    a=1.
    b=np.nextafter(a,2.)
    cert=np.finfo(np.float64).eps*(abs(a)+abs(b))
    yy,rounded=sqrt_norm2(a-b,cert)
    assert yy==0. and rounded
    tests.append(dict(case="tiny_negative_certified",status="PASS",bound=cert,value=a-b))
    tests.append(dict(case="tiny_negative_unproven",status="REJECTED",reason=invalid(lambda:sqrt_norm2(a-b))))
    tests.append(dict(case="significant_negative",status="REJECTED",reason=invalid(lambda:sqrt_norm2(-.25,cert))))
    tests.append(dict(case="nonfinite",status="REJECTED",reason=invalid(lambda:sqrt_norm2(float("nan")))))
    tests.append(dict(case="bad_dimensions",status="REJECTED",reason=invalid(lambda:records({},np.ones((2,3))))))
    return tests


def main():
    host()
    start=time.monotonic()
    p=SLICES(relax_model="none")
    old=read(P74/"periodic_graph/disconnected_145.json")
    bad=[]
    receipts=[]
    for row in old:
        if row["historical_group"]!="UPSTREAM_OTHER":continue
        t0=time.monotonic()
        sid=row["sample_id"]
        text=row["original_slices"]
        native,trace,log=archived_trace(p,text)
        assert native is None and trace[0]["line"]==1201
        nbf,orig,data=target_source(p,text)
        radial,angular=records(data,orig)
        f64=assemble(radial,angular,guard=False)
        f32=assemble(radial,angular,dtype=np.float32,guard=False)
        g64=assemble(radial,angular,guard=True)
        g32=assemble(radial,angular,dtype=np.float32,guard=True)
        assert all(r["status"]=="OLD_SQRT_DOMAIN" for r in [f64,f32])
        assert all(r["status"]=="INCONSISTENT_CONSTRAINTS" and r["failure"] is None for r in [g64,g32])
        first_idx=f64["failure"]["source_index"]
        negslot=f64["failure"]["slot"][next(i for i,x in enumerate(f64["failure"]["sqrt_inputs"]) if x<0)]
        culprit=next(x for x in reversed(f64["collisions"])
                     if x["source_index"]<first_idx and x["slot"]==[negslot,negslot])
        assert culprit["projected_value"]<0. and culprit["radial"]>0
        with np.load(P74/row["matrices"],allow_pickle=False) as previous:
            physical_edge=previous["edges"][negslot].tolist()
        assert physical_edge[0]==physical_edge[1] and physical_edge[2:]==[0,0,0]
        assert len(set(culprit["rows"]))==1 and orig[negslot,0]==orig[negslot,1]
        assert f64["failure"]["slot"]==f32["failure"]["slot"] and min(f32["failure"]["sqrt_inputs"])<-.1
        key=row["request_id"]
        pth=H/"gfnff_patch"
        (pth/f"{key}.nbf").write_text(nbf)
        np.savez_compressed(pth/f"{key}.npz",original_bonds=orig,
                            source_blist=np.asarray(data["blist"]),source_vbond=np.asarray(data["vbond"]),
                            source_alist=np.asarray(data["alist"]),source_vangl=np.asarray(data["vangl"]),
                            old_FP64=f64["matrix"],old_FP32=f32["matrix"],new_FP64=g64["matrix"],
                            new_FP32=g32["matrix"],orig_radial64=g64["radial"],orig_radial32=g32["radial"])
        bmin,bmax=min(g64["radial"]),max(g64["radial"])
        err=max(np.max(np.abs(g64["matrix"]-g32["matrix"])),np.max(np.abs(f64["matrix"]-f32["matrix"])))
        rec=dict(id=sid,status=g64["status"],old_status=f64["status"],source=row["original_outcome"],
                 trace=trace,original_log=log,alias_writer=culprit,physical_quotient_edge=physical_edge,
                 original_FP64=pack(f64),original_FP32=pack(f32),guarded_FP64=pack(g64),guarded_FP32=pack(g32),
                 diagonal_nonzero_condition=float(bmax/min(x for x in g64["radial"] if x>0)),
                 observed_precision_matrix_max_abs=float(err),radial_min=float(bmin),
                 float32_unit_roundoff=float(np.finfo(np.float32).eps/2),
                 gradient_in_sqrt_a=float(.5/np.sqrt(culprit["radial"])),
                 archived_source=sha(pth/f"{key}.npz"))
        bad.append(rec)
        receipts.append(audit_receipt(sid,text,rec["old_status"],rec,time.monotonic()-t0,"gfnff_patch/guarded_targets.py"))
        print(sid,culprit["slot"],culprit["projected_value"],f64["failure"]["sqrt_inputs"],g64["status"],flush=True)

    # Normal positive controls on the frozen synthetic graphs plus three historical confirmed endpoints.
    from synthetic74 import fixtures
    choices=[(r["name"],r["slices"]) for r in fixtures() if r["name"] in {"connected6","connected_one_node"}]
    gen={z["sample_id"]:z["slices"] for z in stream(P73/"manifests/C0_C2_original_generation.jsonl.gz") if z["arm"]=="C2"}
    old_controls=read(P74/"reconstruction/connected_controls.json")
    choices.extend((r["control"],gen[r["control"]]) for r in old_controls[:3])
    normal=[]
    for sid,text in choices:
        t0=time.monotonic()
        native,trace,log=archived_trace(p,text)
        nbf,orig,data=target_source(p,text)
        radial,angular=records(data,orig)
        cur=assemble(radial,angular)
        if native is not None:
            a,b,c=native
            np.testing.assert_array_equal(cur["matrix"],a)
            np.testing.assert_array_equal(cur["indices"],b)
            np.testing.assert_array_equal(cur["weights"],c)
            assert cur["status"]=="SUCCESS"
            passed=True
        else:
            passed=False
        rec=dict(id=sid, status=cur["status"],bitwise_equal=passed,old_trace=trace,log=log)
        normal.append(rec)
        receipts.append(audit_receipt(sid,text,"SUCCESS" if native is not None else "FAIL",rec,time.monotonic()-t0,"gfnff_patch/guarded_targets.py"))
    assert len(bad)==3 and all(r["bitwise_equal"] for r in normal)
    write("gfnff_patch/summary.json",dict(historical=bad,normal=normal,units=numeric_units(),
          gfnff_asset_sha256=sha(LEGACY86_PARAM_FILE),elapsed=time.monotonic()-start))
    csvout("regression/gfnff.csv",receipts)
    print("GFN-FF",len(bad),len(normal),flush=True)

if __name__=="__main__":main()
