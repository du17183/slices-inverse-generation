"""Matched uniform and confidence-weighted soft adjacency fitting."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import traceback
import warnings

import numpy as np
from scipy.special import expit

from adjacency import SoftAdjacency
from geometry_common import gram
from geometry_fit import make_reduced
from periodic_graph_validator import edge_key, parse_text

from edge_confidence import CLASSES
from orbit_initialization import baseline_stat, detect_orbit, identity, native_restart, project_cocycle, solve, symmetry_soft
from p18_common import OUT, keys, load_manifest, pilot_order, put, summary, topology_summary
from prepare_dataset import restore


class ConfidenceAdjacency(SoftAdjacency):
    """Change only relative weights within each of the original edge sets."""
    def __init__(self,s,expected,coefficient,classified):
        super().__init__(s,expected,coefficient)
        self.weights=[]
        for _,_,_,_,_,want in self.blocks:
            pairs=self.target if want else self.nonedge
            factors={"stable":1.,"critical":.35,"absent":.10} if want else {"stable":.10,"critical":.35,"absent":1.}
            self.weights.append(np.asarray([factors[classified.get(k,"absent")] for k in pairs]))

    def __call__(self,coords,lattice):
        cost=0.
        for (i,j,n,center,width,wanted),weights in zip(self.blocks,self.weights,strict=True):
            distance=np.linalg.norm((coords[j]-coords[i]+n)@lattice,axis=1)
            p=expit((center-distance)/width)
            value=(1.-p)**2 if wanted else .5*p**2
            cost+=float(np.average(value,weights=weights))
        return cost*self.coefficient


def observed_classes(row,raw):
    data=json.loads((OUT/"edge_maps"/(row["candidate_id"]+".json")).read_text())
    if data["status"]["status"]!="PASS":
        raise ValueError(data["status"]["error"])
    classified={edge_key(v["i"],v["j"],tuple(v["periodic_image"])):v["edge_class"] for v in data["edges"]}
    subset={tag:{e for e in keys(raw) if classified.get(e)==tag} for tag in CLASSES}
    return classified,subset


def run(task):
    row,which=task
    name=row["candidate_id"]
    info=identity(row)
    alternatives=("T1","T2") if which=="independent" else ("T3","T4","T5")
    try:
        s0,s1,fit,archive=restore(row)
        expected=parse_text(row["text"])
    except Exception as exc:
        return [dict(**info,arm=k,status="FAIL_ARCHIVE",error=str(exc)) for k in (("T0",)+alternatives if which=="independent" else alternatives)]
    dst=OUT/("adjacency_endpoints" if which=="independent" else "joint_endpoints")/name
    dst.mkdir()
    try:
        labeled,target=observed_classes(row,expected)
        eligibility=None
    except Exception as exc:
        labeled,target=None,None
        eligibility=f"{type(exc).__name__}: {exc}"
    output=[]
    if which=="independent":
        q={**archive["native_s1"],**topology_summary(s1,expected,target)}
        output.append(dict(**info,arm="T0",status="REUSED",**baseline_stat(row),**q))
    if eligibility is not None or fit is None:
        state="FAIL_EDGE_SCALE" if eligibility is not None else "UNAVAILABLE_NATIVE_NO_FIT"
        return output+[dict(**info,arm=k,status=state,reason=eligibility or "native cocycle fit not defined")
                       for k in alternatives]
    for arm in alternatives:
        try:
            v=float(fit.objective(fit.start,*fit.args))
            scale=max(.01,.1*abs(v))
            if not np.isfinite(v):
                raise ValueError("nonfinite native starting fit objective")
            if arm=="T1":
                soft=SoftAdjacency(s0,expected,scale)
            else:
                soft=ConfidenceAdjacency(s0,expected,scale,labeled)
            def penalty(g,c):
                return soft(fit.coordinates(c),np.linalg.cholesky(g))
            convert,x,bounds=fit.converter,fit.start,fit.kwargs["bounds"]
            if arm=="T3":
                convert,x,bounds,_,_=make_reduced(fit,s0,row["target_system"],expected.space_group,False)
            if arm in ("T4","T5"):
                orbit,reason=detect_orbit(s0,row["target_system"],expected.space_group)
                if orbit is None:
                    output.append(dict(**info,arm=arm,status="FALLBACK_T2",reason=reason))
                    continue
                _,c0=fit.converter(fit.start)
                xp,_,_=project_cocycle(fit,s0,orbit,expected,c0)
                convert,x,bounds=native_restart(fit,orbit.matrix_projection(gram(s0)),xp)
                if arm=="T5":
                    extra=symmetry_soft(fit,orbit,s0)
                    def penalty(g,c):
                        return soft(fit.coordinates(c),np.linalg.cholesky(g))+.10*max(.01,abs(v))*extra(g,c)
            final,performance=solve(fit,convert,x,bounds,penalty,(1.,))
            put(dst/(arm+"_S1.json"),final.as_dict())
            q=summary(final,expected,row["target_system"],True,target)
            selected={"target_edges":len(soft.target),"candidate_nonedges":len(soft.nonedge),
                      "penalty_scale":scale,"defn":type(soft).__name__}
            output.append(dict(**info,arm=arm,status="PASS",**performance,**selected,**q))
        except Exception as exc:
            output.append(dict(**info,arm=arm,status="FAIL",error=f"{type(exc).__name__}: {exc}",
                               traceback=traceback.format_exc()))
    return output


def main():
    warnings.filterwarnings("ignore")
    ap=argparse.ArgumentParser()
    ap.add_argument("phase",choices=("independent","joint"))
    mode=ap.parse_args().phase
    if mode=="joint":
        decision=json.loads((OUT/"independent_admission.json").read_text())
        if decision["B2"]["decision"]!="PASS" or decision["T2"]["decision"]!="PASS":
            raise RuntimeError("both independent mechanisms must pass before any joint run")
    reg=json.loads((OUT/"confidence_rule_registration.json").read_text())
    if reg["status"]!="PASS":
        raise RuntimeError("strict CIF confidence gate failed")
    manifest=load_manifest()
    (OUT/("adjacency_endpoints" if mode=="independent" else "joint_endpoints")).mkdir()
    branches=[]
    groups=pilot_order(manifest) if mode=="independent" else (manifest,)
    with ProcessPoolExecutor(max_workers=12) as pool,(OUT/("D_"+mode+"_progress.jsonl")).open("x",buffering=1) as f:
        for ix,group in enumerate(groups):
            current=[]
            for result in pool.map(run,((row,mode) for row in group)):
                branches.extend(result)
                current.extend(result)
                f.write(json.dumps(result,allow_nan=False)+"\n")
                print(result[0]["candidate_id"],[(r["arm"],r["status"]) for r in result],flush=True)
            if ix==0 and mode=="independent":
                assert len(current)==36
                assert all(r["status"]=="REUSED" for r in current if r["arm"]=="T0")
                assert any(r["status"]=="PASS" for r in current if r["arm"]=="T1")
    put(OUT/("adjacency_"+mode+".json"),branches)


if __name__=="__main__":
    main()
