"""Reuse the frozen structure pipeline and record all pairwise equivalence witnesses."""
import argparse
import os
from pathlib import Path
import sys
import time

root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/"repositories/SLICES-v4.0.2/src"))
import slices.core

from data45 import *
from collections import defaultdict
from geometry38 import profile, metric
from pipeline30 import Pipeline, choose_cpus
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure


def hold(folder,phase):
    deadline=time.monotonic()+PLAN["gpu_cap_s"]
    p=folder/"decode_timing.json"
    flag=D/f"{phase}_gpu_receipt.json"
    while not p.exists():
        if flag.exists() or time.monotonic()>=deadline:
            raise RuntimeError(f"Did not receive complete {p}")
        time.sleep(3)


class Matcher:
    def __init__(self):
        self.tool=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
        self.by_formula=defaultdict(list)
        self.struct={}
        for r in csvrows(P26/"reports/P26_dataset_A_manifest.csv"):
            self.by_formula[r["Composition"]].append(r)

    def equivalent(self,s,t):
        return bool(self.tool.fit(s,t) and self.tool.fit(t,s))

    def references(self,s):
        result=defaultdict(list)
        for r in self.by_formula[s.composition.reduced_formula]:
            ident=r["Group_ID"]
            if ident not in self.struct:
                assert hashlib.sha256(r["CIF"].encode()).hexdigest()==r["CIF_SHA256"]
                self.struct[ident]=Structure.from_str(r["CIF"],fmt="cif")
            if self.equivalent(s,self.struct[ident]):
                result[r["Split"]].append(ident)
        return dict(result)


def add_structures(rows,loc,match):
    start=time.monotonic()
    prev=defaultdict(list)
    possible=[]
    edges=[]
    rep=[]
    geom=[]
    sids=[]
    for row in rows:
        idx=row["candidate_id"]
        row.update(training_match=False,test_match=False,unique=False,novel_unique=False,eligible=False,reference_matches={})
        z=row.get("eform_proxy")
        if z is not None and not np.isfinite(z):
            row["eform_proxy"]=None
            row["proxy_error_status"]="nonfinite"
        if not row.get("structure_json"):
            continue
        p=Path(row["evidence_dir"])/row["structure_json"]
        s=Structure.from_dict(data(p))
        references=match.references(s)
        row["reference_matches"]=references
        row["training_match"]=bool(references.get("train"))
        row["test_match"]=bool(references.get("test"))
        row["eligible"]=bool(row["reasonable"] and not row["test_match"])
        if not row["eligible"]:
            continue
        possible.append(idx)
        bucket=prev[s.composition.reduced_formula]
        same=[j for j,p in bucket if match.equivalent(s,p)]
        for j in same:
            edges.append((j,idx))
        bucket.append((idx,s))
        if not any(j in rep for j in same):
            rep.append(idx)
            geom.append(profile(s))
            sids.append(row["sample_id"])
            row["unique"]=True
            row["novel_unique"]=not row["training_match"]
    if len(geom)>=2:
        d,a=metric(geom)
        args=list(map(np.asarray,zip(*geom,strict=True)))
        np.savez_compressed(loc/"fingerprints.npz",sample_id=sids,rdf=args[0],elements=args[1],volume=args[2],angle=args[3])
    else:
        d=a=np.empty((0,0))
    np.savez_compressed(loc/"distances.npz",p30=d,angular=a)
    dump(loc/"matching.json",dict(eligible=possible,pairs=edges,representatives=rep,
        reference_absent_or_new=[r["candidate_id"] for r in rows if r["eligible"] and not r["training_match"]],
        matching_wall_s=time.monotonic()-start))
    dump(loc/"outcomes.json",rows)


def main(phase):
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    arms=PLAN["eval_arms"] if phase=="base" else ["M4"]
    cpu=choose_cpus(12,PLAN["cpu_workers"])
    assert len(cpu)==PLAN["cpu_workers"]
    match=Matcher()
    hold(HERE/"runs"/arms[0]/"C0",phase)
    pool=Pipeline(HERE/"runtime"/f"eval_{phase}",len(cpu),len(cpu)*2,cpu)
    started=time.monotonic()
    done=[]
    try:
        for a in arms:
            for dec in ("C0","C2"):
                loc=HERE/"runs"/a/dec
                hold(loc,phase)
                incoming=data(loc/"raw.json")
                assert len(incoming)==PLAN["gen_count"]
                start=time.monotonic()
                for row in incoming:
                    pool.send(loc/"reconstruction",row)
                out=sorted(pool.drain(),key=lambda r:r["candidate_id"])
                dt=time.monotonic()-start
                assert [r["candidate_id"] for r in out]==list(range(PLAN["gen_count"]))
                dump(loc/"reconstruction.json",out)
                dump(loc/"cpu_timing.json",dict(seconds=dt,worker_service_s=sum(r["worker_cpu_s"] for r in out),
                    structure_time_s=sum(r.get("stage_wall",{}).get("reconstruct_s",0.) for r in out)))
                add_structures(out,loc,match)
                print("P45 reconstructed and matched",a,dec,len(out),sum(x["unique"] for x in out),flush=True)
                done.append((a,dec))
    finally:
        pool.close()
    dump(D/f"{phase}_cpu_receipt.json",dict(status="PASS",groups=done,wall_s=time.monotonic()-started,
         workers=len(cpu),physical_cores=cpu,warm_s=pool.warm_seconds))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("base","ea"))
    main(p.parse_args().phase)
