"""Reconstruct every request using frozen P17/P30, then save independent structure matches."""
import os
from pathlib import Path
import sys
import time

# Spawn inherits sys.path entries added by archived infer.py. The upstream
# training directory has a slices.py module which would shadow the package.
root_path=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root_path/"repositories/SLICES-v4.0.2/src"))
import slices.core
from data44 import *
from geometry38 import profile, metric
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pipeline30 import Pipeline, choose_cpus
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform


class References:
    def __init__(self,compositions):
        self.members={}
        self.records={}
        self.actual_a={r["Group_ID"] for r in condition_data("A_train")}
        self.check=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
        for row in csvrows(P26/"reports/P26_dataset_A_manifest.csv"):
            if row["Composition"] in compositions:
                key=("A_"+row["Split"],row["Group_ID"])
                self.add(row["Composition"],key,row["CIF"],row["CIF_SHA256"])
        raw_registry=ROOT/"repositories/SLICES/data/mp20/train.csv"
        assert sha(raw_registry)==LOCK["source_registry_sha256"]
        src=csvrows(raw_registry)
        part={r["Group_ID"]:"B_"+s for s in ("train","validation") for r in condition_data("B_external_"+s)}
        for row in csvrows(P26/"reports/P26_dataset_B_manifest.csv"):
            g=row["Group_ID"]
            if g in part and row["Composition"] in compositions:
                source=src[int(row["Source_Row_0Based"])]
                assert source["material_id"]==row["Source_Material_ID"]
                self.add(row["Composition"],(part[g],g),source["cif"],row["Source_CIF_SHA256"])

    def add(self,composition,key,cif,identity):
        assert sha256(cif.encode()).hexdigest()==identity,(key,identity)
        self.members.setdefault(composition,[]).append((key,cif))

    def match(self,a,b):
        return bool(self.check.fit(a,b) and self.check.fit(b,a))

    def references_of(self,st):
        comp=st.composition.reduced_formula
        answer={}
        for key,cif in self.members.get(comp,[]):
            if key not in self.records:
                self.records[key]=Structure.from_str(cif,fmt="cif")
            if self.match(st,self.records[key]):
                answer.setdefault(key[0],[]).append(key[1])
        return answer


def novelty_and_geometry(root,rr,refs):
    out=[]
    reps=[]
    geom=[]
    st_cache={}
    seen=set()
    clocks={b:0. for b in range(8)}
    for r in sorted(rr,key=lambda r:r["candidate_id"]):
        start=time.monotonic()
        d=dict(r,training_match=False,actual_training_match=False,validation_match=False,testing_match=False,eligible=r["reasonable"],
               unique_rep=False,generated_cluster=None,novel_unique=False,actual_train_excluded_unique=False,condition_proxy_error=None)
        raw=tuple(r["raw_token_ids"][:r["first_eos"]])
        d["duplicate_string"]=bool(r.get("slices") and raw in seen)
        if r.get("slices"):
            seen.add(raw)
        pred=r.get("eform_proxy")
        if d["reasonable"] and pred is not None and np.isfinite(pred):
            d["condition_proxy_error"]=abs(pred-PLAN["target"])
        d["proxy_hit"]=d["condition_proxy_error"] is not None and d["condition_proxy_error"]<=PLAN["proxy_hit_half_width"]
        d["long_sequence"]=(r["first_eos"] if r["first_eos"] is not None else WINDOW)>=PLAN["long_token_length"]
        d["eos_error"]=r["first_eos"] is None or not r["eos_prefix_legal"]
        # Check all reconstructed endpoints, including failed geometry. Equivalents to test are isolated.
        if r.get("structure_json"):
            st=Structure.from_dict(data(Path(r["evidence_dir"])/r["structure_json"]))
            rh=refs.references_of(st)
            d.update(reference_matches=rh,training_match=bool(set(rh)&{"A_train","B_train"}),
                     validation_match=bool(set(rh)&{"A_val","B_validation"}),testing_match="A_test" in rh)
            d["actual_training_match"]=bool(rh.get("B_train") or (set(rh.get("A_train",[]))&refs.actual_a))
            if d["testing_match"]:
                d["eligible"]=False
            if d["eligible"]:
                comp=st.composition.reduced_formula
                r_same=next((item for item in st_cache.get(comp,[]) if refs.match(st,item[1])),None)
                if r_same is None:
                    cluster=d["sample_id"]
                    d["unique_rep"]=True
                    d["novel_unique"]=not d["training_match"]
                    d["actual_train_excluded_unique"]=not d["actual_training_match"]
                    st_cache.setdefault(comp,[]).append((cluster,st))
                    reps.append(cluster)
                    geom.append(profile(st))
                else:
                    cluster=r_same[0]
                d["generated_cluster"]=cluster
        d["proxy_hit_eligible"]=d["eligible"] and d["proxy_hit"]
        clocks[r["batch_id"]]+=time.monotonic()-start
        out.append(d)
    a={}
    pairwise=np.empty((0,0))
    angular=np.empty((0,0))
    if geom:
        arrays=tuple(map(np.asarray,zip(*geom,strict=True)))
        np.savez_compressed(root/"fingerprints.npz",sample_id=np.asarray(reps),rdf=arrays[0],element=arrays[1],
                            volume=arrays[2],angle=arrays[3])
        if len(geom)>1:
            pairwise,angular=metric(geom)
            i,j=np.triu_indices(len(geom),1)
            dd=pairwise.copy()
            np.fill_diagonal(dd,0.)
            nr=dd.copy()
            np.fill_diagonal(nr,np.inf)
            finite_angles=angular[i,j][np.isfinite(angular[i,j])]
            a={"mean_pair_distance":float(dd[i,j].mean()),"mean_nearest_neighbor":float(nr.min(1).mean()),
               "geometry_clusters_0_20":int(len(set(fcluster(linkage(squareform(dd,checks=False),method="complete"),.2,criterion="distance")))),
               "angular_distance":float(finite_angles.mean()) if len(finite_angles) else None}
    np.savez_compressed(root/"structure_distances.npz",sample_id=np.asarray(reps),p30=pairwise,angular=angular)
    dump(root/"endpoints.json",out)
    dump(root/"matching.json",dict(seconds=sum(clocks.values()),batch_clock=clocks,geometry=a,unique_reps=len(reps)))
    return out


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    assert data(D/"gpu_receipt.json")["status"]=="PASS"
    cpus=choose_cpus(0,PLAN["cpu_workers"])
    assert len(cpus)==PLAN["cpu_workers"]
    p=Pipeline(HERE/"runtime"/"structure_retry_001",len(cpus),len(cpus)*2,cpus)
    sets={}
    try:
        for arm in ARMS:
            for dec in ("C0","C2"):
                folder=HERE/"runs"/arm/dec
                rr=data(folder/"raw.json")
                assert len(rr)==128 and len({r["request_id"] for r in rr})==128
                rr=sorted(rr,key=lambda r:r["candidate_id"])
                chunks=[]
                out=[]
                for index in range(0,len(rr),PLAN["sampling_batch"]):
                    part=rr[index:index+PLAN["sampling_batch"]]
                    began=time.monotonic()
                    for r in part:
                        p.send(folder/"reconstruction",r)
                    result=p.drain()
                    assert len(result)==len(part) and {r["request_id"] for r in result}=={r["request_id"] for r in part}
                    chunks.append(dict(batch_id=part[0]["batch_id"],cpu_wall_s=time.monotonic()-began))
                    out.extend(result)
                dump(folder/"reconstruction.json",out)
                dump(folder/"cpu_timing.json",dict(batches=chunks,cpu_wall_s=sum(r["cpu_wall_s"] for r in chunks),
                          cpu_service_s=sum(r["worker_cpu_s"] for r in out)))
                sets[(arm,dec)]=out
                print("reconstructed",arm,dec,len(out),sum(r["reasonable"] for r in out),flush=True)
    finally:
        p.close()
    began=time.monotonic()
    pool=References({r["composition"] for rr in sets.values() for r in rr if r.get("structure_json")})
    index_s=time.monotonic()-began
    for (arm,dec),rr in sets.items():
        out=novelty_and_geometry(HERE/"runs"/arm/dec,rr,pool)
        print("matched",arm,dec,sum(r["unique_rep"] for r in out),sum(r["novel_unique"] for r in out),flush=True)
    dump(D/"cpu_receipt.json",dict(workers=len(cpus),cores=cpus,warm_s=p.warm_seconds,
        reference_index_s=index_s,total_matching_plus_index_s=time.monotonic()-began,
        source_registry_sha256=sha(ROOT/"repositories/SLICES/data/mp20/train.csv"),sets=len(sets),
        status="PASS"))

if __name__=="__main__":
    main()
