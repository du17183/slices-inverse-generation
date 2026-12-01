"""Compute P93 paired effects and CPU cost from the completed receipts."""
from collections import defaultdict
from pathlib import Path
from time import monotonic,process_time
import csv,json

import numpy as np
from pymatgen.core import Structure
from scipy.stats import t as student_t

from evidence96 import D,HIST,HERE,M,P,R,digest,dump,emit,read,rows,usage


def describe(x):
    a=np.asarray(list(x),dtype=float)
    return dict(n=len(a),mean_s=float(a.mean()),p50_s=float(np.quantile(a,.5)),p95_s=float(np.quantile(a,.95)),
                max_s=float(a.max())) if len(a) else dict(n=0,mean_s=None,p50_s=None,p95_s=None,max_s=None)


def paired(summary):
    names={"reasonable_unique":("ALIGNN","unique"),"common_novel_unique":("ALIGNN","novel"),
           "ALIGNN_joint":("ALIGNN","joint"),"P0_joint":("P0","joint")}
    p93={(r["seed"],r["arm"]):r for r in summary["metrics"] if r["edition"]==93}
    assert len(p93)==12 and all(c["geometry_catalogue_mode"]=="VERIFIED_IDENTICAL_COMPLETE_ENDPOINT_SET" for c in p93.values())
    seals={rel:d for d,rel in (s.split("  ",1) for s in (P[93]/"SHA256SUMS").read_text().splitlines())}
    p92_seal={rel:d for d,rel in (s.split("  ",1) for s in (P[92]/"SHA256SUMS").read_text().splitlines())}
    audits=[]
    for c in summary["metrics"]:
        ed,seed=int(c["edition"]),int(c["seed"])
        p=P[ed]/"runs"/str(seed)/"test"/"analysis"/f"graph_{c['case']}.json"
        h=(seals if ed==93 else p92_seal)[str(p.relative_to(P[ed]))]
        assert h==digest(p),p
        audits.append(dict(path=str(p),sha256=h,category="unchanged_structure_catalogue"))
    effects=[]
    for a,b in (("PRA-MLE","MLE"),("PRA-K2","K2"),("K2","MLE"),("PRA-K2","PRA-MLE")):
        for q in ("new_geometry_CIF","new_unique_CIF",*names):
            values=[]
            drawn=[]
            for seed in (9301,9302,9303):
                left,right=p93[seed,a],p93[seed,b]
                assert left["requests"]==right["requests"]==500
                values.append((left[q]-right[q])/5.)
                if q not in names:
                    continue
                path=P[93]/"runs"/str(seed)/"test/analysis/boot_tapes.npz"
                proxy,key=names[q]
                h=seals[str(path.relative_to(P[93]))]
                assert h==digest(path)
                audits.append(dict(path=str(path),sha256=h,category="paired_request_bootstrap_reproduced_by_identity"))
                with np.load(path,allow_pickle=False) as z:
                    drawn.append(z[f"{left['case']}/{proxy}/{key}"]-z[f"{right['case']}/{proxy}/{key}"])
            d=np.asarray(values)
            center=float(d.mean())
            sd=float(d.std(ddof=1))
            se=sd/np.sqrt(len(d))
            margin=float(student_t.ppf(.975,2))*se
            request=None
            repeats=0
            if drawn:
                pool=np.asarray(drawn).mean(axis=0)
                request=np.quantile(pool-pool.mean()+center,[.025,.975]).tolist()
                repeats=len(pool)
            effects.append(dict(contrast=f"{a}−{b}",metric=q,seed_pp=values,mean_pp=center,seed_sd_pp=sd,
                                seed95=[center-margin,center+margin],seed_n=3,
                                request_bootstrap95=request,bootstrap_draws=repeats))
    emit(M/"P96_evaluation_assets_sha256.csv",list({r["path"]:r for r in audits}.values()))
    emit(R/"P96_p93_paired_effects.csv",effects)
    return effects


def performance(panel):
    out=[]
    roster=read(HIST/"manifests/replay_roster.json")
    folder=D/"cif_io_benchmark"
    folder.mkdir(exist_ok=True)
    history={r["id"]:r for r in read(HIST/"manifests/history_rows.json")}
    for pair in roster["pairs"]:
        for row in pair["rows"]:
            if not row["full"]:
                continue
            r=history[row["id"]]
            s=Structure.from_dict(read(r["structure"]))
            file=folder/f"{row['input_sha256'][:20]}.cif"
            start,c=monotonic(),process_time()
            s.to(filename=str(file))
            u=usage(start,c)
            assert digest(file)==r["cif_sha"]
            out.append(dict(id=row["id"],sha256=r["cif_sha"],cif=str(file),**u))
    assert len(out)==24
    emit(D/"cif_io_benchmark.csv",out)
    csv.field_size_limit(8_000_000)
    live=rows(R/"P96_48_case_regression.csv")
    old=read(HIST/"manifests/replay_completed.json")["results"]
    old_ok=[r for r in old if r["full_cif"]]
    live_ok=[r for r in live if r["original_cif_sha"]]
    phase=dict()
    for name in ("get_metric_tensor","get_inner_p_target","lbfgsb","relax"):
        phase[name]=describe(float(json.loads(r["diagnostics"])["phase_seconds"][name]) for r in live_ok)
    stat=describe(float(r["wall_s"]) for r in live_ok)
    old_t=describe(r["worker_wall_s"] for r in old_ok)
    samples=rows(R/"P96_component_family_results.csv")
    by_k=defaultdict(list)
    by_size=defaultdict(list)
    for r in samples:
        v=float(r["wall_s"])
        by_k[len(json.loads(r["components"]))].append(v)
        nodes=read(r["path"])["node_count"]
        band="≤4 点" if nodes<=4 else "5–8 点" if nodes<=8 else "≥9 点"
        by_size[band].append(v)
    matrices=rows(R/"P96_matrix_regression_results.csv")
    dump(M/"performance_analysis.json",dict(old_connected_replay_s=old_t,current_connected_replay_s=stat,
         phases=phase,cif_write=describe(r["wall_s"] for r in out),graph_family_by_components={k:describe(v) for k,v in by_k.items()},
         graph_family_by_sizes={k:describe(v) for k,v in by_size.items()},
         matrix_construct=describe(float(r["construct_s"]) for r in matrices),matrix_solve=describe(float(r["solve_s"]) for r in matrices),
         matrix_worker_cpu_s=sum(float(r["cpu_s"]) for r in samples),
         matrix_worker_rss_peak_KiB=max(int(r["RSS_KiB"]) for r in samples),
         panel_resume_wall_s=panel["wall_s"],panel_resume_worker_cpu_s=panel["worker_cpu_s"]))


def main():
    panel=read(M/"model_panel_summary.json")
    paired(panel)
    performance(panel)


if __name__=="__main__":
    main()
