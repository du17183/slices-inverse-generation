"""Replay presealed old strings on CPU with a read-only diagnostic observer."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

import numpy as np

from common95 import *

PAIRS=(("PRA-MLE","MLE"),("PRA-K2","K2"))
GROUPS={(True,False):"PRA_ONLY",(False,True):"BASE_ONLY",(True,True):"BOTH_PASS",(False,False):"BOTH_FAIL"}
ASSETS={
    "NequIP-OAM-S-0.1__torchscript__cpu__torch2.9.0__nequip0.17.1.nequip.pth":"19ace91e7fc1a2eaf457628db25b32935948b5fe29ea28f516e81bf531660c0b",
    "NequIP-OAM-L-0.1__torchscript__cpu__torch2.9.0__nequip0.17.1.nequip.pth":"d5471e528161b67b74391917e190aefcac87b4dc8650eb7b2af4ec56aa6bd04e",
}
KEPT=("id","request","seed","edition","arm","index","raw","rng","reconstruction_rng_seed","failure_attribution","nodes_exact",
      "edges_exact","quotient_components","axis_count","full","reasonable","status","cif","cif_sha","raw_receipt","parser_hash")


def bins(r):
    return (0 if r["nodes_exact"]<=4 else 1 if r["nodes_exact"]<=8 else 2,
            0 if r["edges_exact"]<=30 else 1 if r["edges_exact"]<=70 else 2,
            r["quotient_components"],r["axis_count"],r["failure_attribution"])


def select():
    n={(r["edition"],r["seed"],r["arm"],r["request"]):r for r in read(HOME/"manifests/history_rows.json")
       if r["native"] and r.get("quotient_components")}
    pool=defaultdict(list)
    for (_,_,arm,_),l in n.items():
        if arm not in {x for x,y in PAIRS}:
            continue
        other=next(y for x,y in PAIRS if x==arm)
        right=n.get((l["edition"],l["seed"],other,l["request"]))
        if not right or l["raw"]==right["raw"]:
            continue
        assert l["rng"]==right["rng"] and l["index"]==right["index"]
        group=GROUPS[l["full"],right["full"]]
        pool[group].append([l,right])
    seen=set()
    result=[]
    for cat in GROUPS.values():
        current=[]
        for step,want in enumerate((9201,9301,9302,9303,None,None)):
            eligible=[(a,b) for a,b in pool[cat] if (want is None or a["seed"]==want)
                      and a["raw"] not in seen and b["raw"] not in seen]
            if not eligible:
                eligible=[(a,b) for a,b in pool[cat] if a["raw"] not in seen and b["raw"] not in seen]
            assert eligible,(cat,want)
            covered=Counter(key for a,b in current for r in (a,b) for key in enumerate(bins(r)))
            count=Counter(a["arm"] for a,b in current)
            def order(pair):
                x,y=pair
                return (sum(covered[k] for r in (x,y) for k in enumerate(bins(r))),
                        count[x["arm"]], ident([cat,step,x["id"],y["id"]]))
            a,b=min(eligible,key=order)
            seen.update([a["raw"],b["raw"]])
            current.append((a,b))
            result.append(dict(pair=f"{cat}_{step+1:02}",category=cat,requested_seed=want,rows=[
                      {k:r[k] for k in KEPT}|{"input_sha256":sha256(r["raw"].encode()).hexdigest()} for r in (a,b)]))
    assert len(result)==24 and len(seen)==48
    assert set(s for p in result for s in [p["rows"][0]["seed"]])=={9201,9301,9302,9303}
    dump(HOME/"manifests/replay_roster.json",dict(pairs=result,candidates_by_group={k:len(v) for k,v in pool.items()},
           repeats=2,outer_timeout_s=115,internal_timeout_s=90,workers=6))
    f=HOME/"manifests/replay_roster.json"
    (HOME/"manifests/replay_roster.sha256").write_text(f"{digest(f)}  manifests/replay_roster.json\n")
    print("SEALED 24 pairs, 48 strings",digest(f),flush=True)


def initialize():
    pyfile=ROOT/"scripts/evaluate.py"
    spec=importlib.util.spec_from_file_location("frozen_evaluate",pyfile)
    original=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    return original


class Observe:
    def __init__(self,original):
        import slices.core as core
        from slices.tobascco_net import Net
        self.net=Net
        self.core=core
        self.parser=original.DECODER
        self.active=False
        self.info={}
        self.arc={}
        self.parse=[]
        self.events=[]
        self.patch()
    def reset(self):
        self.active=False
        self.info={}
        self.arc={}
        self.parse=[]
        self.events=[]
    def span(self,label,fn,*args,**kwargs):
        start=time.monotonic()
        try:
            out=fn(*args,**kwargs)
        except Exception as e:
            self.events.append(dict(stage=label,outcome="EXCEPTION",error=repr(e),seconds=time.monotonic()-start))
            raise
        self.events.append(dict(stage=label,outcome="PASS",seconds=time.monotonic()-start))
        return out
    def parser_output(self):
        p=self.parser
        data=dict(elements=list(p.atom_symbols),edges=np.concatenate((p.edge_indices,p.to_jimages),axis=1).astype(int).tolist(),
                  spacegroup=p.space_group_num)
        self.parse.append(ident(data))
    def patch(self):
        parser=self.parser
        for name in ("from_SLICES","get_coordinates","get_inner_p_target","relax","relax_large_cell1","relax_large_cell2"):
            fn=getattr(parser,name)
            def wrap(*x,_f=fn,_name=name,**kw):
                out=self.span(_name,_f,*x,**kw) if self.active or _name=="from_SLICES" else _f(*x,**kw)
                if _name=="from_SLICES":
                    self.parser_output()
                if _name=="get_coordinates" and "first_init_hash" not in self.info:
                    self.info["first_init_hash"]=ident(np.asarray(out).tolist())
                return out
            setattr(parser,name,wrap)
        old_check=parser.check_SLICES
        old_to=parser.to_structures
        def check(*x,**kw):
            result=self.span("native_check",old_check,*x,**kw)
            self.info["native_certificate"]=bool(result)
            return result
        def to(*x,**kw):
            self.active=True
            try: return self.span("to_structures",old_to,*x,**kw)
            finally:self.active=False
        parser.to_structures=to
        parser.check_SLICES=check
        for meth in ("simple_cycle_basis","get_lattice_basis","get_cocycle_basis","get_metric_tensor"):
            ref=getattr(self.net,meth)
            def pass_through(n,*a,_m=meth,_f=ref,**kw):
                out=self.span(_m,_f,n,*a,**kw) if self.active else _f(n,*a,**kw)
                if self.active and _m=="get_lattice_basis":
                    self.info["native_lattice_basis_status"]=out
                return out
            setattr(self.net,meth,pass_through)
        fn=self.net.lattice_arcs.fget
        def lattice(n):
            if self.active and not self.arc:
                mat=np.array(n.cycle_cocycle)
                rhs=np.array(n.periodic_rep)
                cr=np.array(n.cycle_rep)
                self.arc.update(matrix=mat,rhs=rhs,cycle_rhs=cr)
            if self.active:return self.span("lattice_arcs",fn,n)
            return fn(n)
        self.net.lattice_arcs=property(lattice)
        old_lb=self.core.fmin_l_bfgs_b
        def optimize(*a,**kw):
            before=time.monotonic()
            z=self.span("lbfgsb",old_lb,*a,**kw)
            d=z[2]
            self.info["lbfgsb"]=dict(warnflag=int(d["warnflag"]),nit=int(d["nit"]),funcalls=int(d["funcalls"]),
                                    task=str(d["task"]),seconds=time.monotonic()-before)
            return z
        self.core.fmin_l_bfgs_b=optimize


def precision(arc,folder):
    if not arc:
        return dict(status=NA)
    a,b,c=arc["matrix"],arc["rhs"],arc["cycle_rhs"]
    expected=a.shape[0]-len(c)
    assert expected>=0
    compatible=b if len(b)==len(a) else np.vstack((c,np.zeros((expected,3),dtype=c.dtype)))
    np.savez_compressed(folder/"matrix_observed.npz",A=a,b=b,cycle_rhs=c,b_compatible_for_algebra_only=compatible)
    data=dict(A_shape=list(a.shape),rhs_shape=list(b.shape),corrected_rhs_shape=list(compatible.shape),
              matrix_sha=digest(folder/"matrix_observed.npz"),same_shape_as_original=compatible.shape==b.shape,
              rank=int(np.linalg.matrix_rank(a.astype(np.float64))),
              condition=float(np.linalg.cond(a)) if np.isfinite(np.linalg.cond(a)) else None)
    result={}
    solutions={}
    scale=max(1.,float(np.linalg.norm(compatible)))
    for name,dt in (("FP32",np.float32),("FP64",np.float64)):
        try:
            z=np.linalg.solve(a.astype(dt),compatible.astype(dt))
            if not np.isfinite(z).all(): raise ValueError("nonfinite arcs")
            result[name]=dict(status="PASS",relative_residual=float(np.linalg.norm(a.astype(float)@z.astype(float)-compatible)/scale))
            solutions[name]=z
        except (ValueError,np.linalg.LinAlgError) as e:
            result[name]=dict(status="FAIL",error=repr(e))
    if len(solutions)==2:
        result["max_abs_arc_difference"]=float(np.max(np.abs(solutions["FP32"].astype(float)-solutions["FP64"])))
    return dict(data,**result)


def setup(folder,inner):
    cpu()
    original=initialize()
    os.chdir(folder)
    from ase.calculators.calculator import Calculator
    import slices.relax_backends as backend

    class NoFinalEnergy(Calculator):
        def get_potential_energy(self, atoms=None, force_consistent=False):
            return float("nan")

    old_calc=backend.get_calculator
    def force_calculator(size,device):
        assert size=="S" and str(device)=="cpu", (size,device)
        return old_calc(size,device)
    backend.get_calculator=force_calculator
    assert backend.NEQUIP_PLANS["nequip-s+l"]==("S","L")
    backend.NEQUIP_PLANS["nequip-s+l"]=("S",None)
    original.init(folder)
    assert original.DECODER.relaxer.energy_calc is None
    original.DECODER.relaxer.energy_calc=NoFinalEnergy()
    assert original.CONFIG["reconstruction"]["wall_timeout_s"]==inner
    return original,Observe(original)


def legacy(row,folder,inner,ready=None):
    import random
    f=folder/"receipt.json"
    original,guard=ready if ready is not None else setup(folder,inner)
    os.chdir(folder)
    guard.reset()
    original.OUT=folder
    for x in ("structures","worker_logs"):
        (folder/x).mkdir(exist_ok=True)
    start=time.monotonic()
    cpu0=time.process_time()
    seed=row["reconstruction_rng_seed"]
    np.random.seed(seed)
    random.seed(seed)
    out=original.calculate(dict(candidate_id=row["index"],slices=row["raw"],decode_this=True))
    assert "eform_proxy" not in out
    file=folder/"structures"/f'{row["index"]:04d}.cif'
    assert file.is_file()==out["full_reconstruction"]
    phases=guard.events
    parsed=guard.parse[0] if guard.parse else None
    if parsed is not None:
        assert parsed==row["parser_hash"],row["id"]
    matrices=precision(guard.arc,folder)
    r=dict(status=out["status"],generation_row=row["id"],parser_sha256=parsed,original_recon_rng=seed,
       input_sha256=row["input_sha256"],repeat_folder=str(folder),P0_evaluation="DISABLED_AFTER_GEOMETRY",internal_phases=phases,**guard.info,
       matrix=matrices,cif_sha256=digest(file) if file.is_file() else None,cif_file=str(file) if file.is_file() else None,
       reasonable=out["reasonable"],relax_converged=out["relax_converged"],full_cif=out["full_reconstruction"],
       geometry={k:out.get(k) for k in ("minimum_periodic_distance_A","volume_per_atom_A3","lattice_condition","collision")},
       error=out.get("error"),traceback=out.get("traceback"),worker_log=str(folder/"worker_logs"/f'{row["index"]:04d}.log'),
       python_cpu_s=time.process_time()-cpu0,worker_wall_s=time.monotonic()-start)
    if row["quotient_components"]>1:
        try:
            from component_reconstructor import ComponentAwareReconstructor
            p75=ComponentAwareReconstructor()
            x=p75.reconstruct(row["raw"],sample_id=row["id"],seed=seed,include_matrices=False)
            r["P75"]=dict(status=x.get("status"),relative_translation_dof=3*(row["quotient_components"]-1),
                          unique_CIF=False)
        except (ValueError,RuntimeError,TypeError,ArithmeticError,KeyError,IndexError) as exc:
            r["P75"]=dict(status="ERROR",error=repr(exc))
    dump(f,r)


def copies():
    d=Path(os.environ["SLICES_MODEL_CACHE"])
    for file,h in ASSETS.items():
        src=ROOT/"runtime/cache/slices_nequip"/file
        assert digest(src)==h
        p=d/file
        if not p.is_file():shutil.copyfile(src,p)
        assert digest(p)==h


def persistent(folder,inner):
    ready=setup(folder,inner)
    (folder/"ready").write_text("CPU geometry only\n")
    for line in sys.stdin:
        job=json.loads(line)
        legacy(read(Path(job["input"])),Path(job["output"]),inner,ready)


def terminates(p):
    if p is None or p.poll() is not None:return
    os.killpg(p.pid,signal.SIGTERM)
    try:p.wait(timeout=3)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid,signal.SIGKILL)
        p.wait()


def start_lane(lane,init_idx,budget):
    d=HOME/"runtime"/f"lane_{lane}_init_{init_idx}"
    d.mkdir()
    log=HOME/"logs"/f"lane_{lane}_init_{init_idx}.log"
    with log.open("w") as f:
        proc=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),"persistent",str(d),
                                str(budget["internal_timeout_s"])],stdin=subprocess.PIPE,stdout=f,stderr=subprocess.STDOUT,
                              cwd=d,start_new_session=True)
    start=time.monotonic()
    while not (d/"ready").exists() and proc.poll() is None and time.monotonic()-start<240:
        time.sleep(.2)
    if not (d/"ready").is_file():
        terminates(proc)
        raise RuntimeError(f"CPU force backend init failed in lane {lane}: {log}")
    return proc,log


def pack(r,pair,side,repeat,folder,start,status,child=None,reused=False,log=None):
    f=folder/"receipt.json"
    z=read(f) if f.is_file() else dict(status=status,full_cif=False,reasonable=False,child_exit=child,worker_wall_s=None,
               parser_sha256=None,generation_row=r["id"],input_sha256=r["input_sha256"],cif_sha256=None)
    assert z["generation_row"]==r["id"] and z["input_sha256"]==r["input_sha256"]
    z.update(pair=pair,side=side,repeat=repeat,wall_elapsed_s=None if reused else time.monotonic()-start,worker_log_path=str(log),
             original_status=r["status"],original_failure_type=r["failure_attribution"],original_full=r["full"],original_cif_sha=r["cif_sha"],
             seed=r["seed"],edition=r["edition"],arm=r["arm"],request=r["request"],
             quotient_components=r["quotient_components"],reused_cold_receipt=reused)
    print("REPLAY",pair,side,repeat,z["status"],z["wall_elapsed_s"],flush=True)
    return z


def lane_run(arg):
    lane,jobs,budget=arg
    p=None
    results=[]
    idx=0
    try:
        for pair,s,r,repeat in jobs:
            side="PRA" if s==0 else "BASE"
            directory=HOME/"replay"/pair/side
            directory.mkdir(parents=True,exist_ok=True)
            path=directory/"row.json"
            if path.is_file(): assert read(path)==r
            else:dump(path,r)
            orig=directory/f"repeat_{repeat}"
            if (orig/"receipt.json").is_file():
                results.append(pack(r,pair,side,repeat,orig,0,"",reused=True,log=orig/"execution.log"))
                continue
            folder=orig if not orig.exists() else directory/f"repeat_{repeat}_resumed"
            folder.mkdir()
            if p is None:
                idx+=1
                p,log=start_lane(lane,idx,budget)
            start=time.monotonic()
            p.stdin.write((json.dumps(dict(input=str(path),output=str(folder)))+"\n").encode())
            p.stdin.flush()
            while not (folder/"receipt.json").is_file() and p.poll() is None and time.monotonic()-start<budget["outer_timeout_s"]:
                time.sleep(.12)
            child=p.poll()
            status="PROCESS_FAILED" if child is not None else "OUTER_WALL_TIMEOUT"
            if not (folder/"receipt.json").is_file():
                terminates(p)
                p=None
            results.append(pack(r,pair,side,repeat,folder,start,status,child,log=log))
        if p is not None:
            p.stdin.close()
            p.wait(timeout=10)
    finally:
        terminates(p)
    return results


def compare(rows_):
    from pymatgen.core import Structure
    from pymatgen.analysis.structure_matcher import StructureMatcher
    m=StructureMatcher(ltol=.2,stol=.3,angle_tol=5,primitive_cell=True,scale=True,attempt_supercell=False)
    groups=defaultdict(list)
    for r in rows_: groups[r["pair"],r["side"]].append(r)
    details=[]
    def equivalent(a,b):
        if not a or not b:return None
        x=Structure.from_file(a,primitive=False)
        y=Structure.from_file(b,primitive=False)
        return bool(m.fit(x,y) and m.fit(y,x))
    for (pair,side),(r,t) in groups.items():
        raw=read(HOME/"replay"/pair/side/"row.json")
        same_geometry=equivalent(r.get("cif_file"),t.get("cif_file"))
        v=[equivalent(x.get("cif_file"),raw["cif"]) for x in (r,t)]
        bitwise=r["cif_sha256"]==t["cif_sha256"] if r["cif_sha256"] and t["cif_sha256"] else None
        details.append(dict(pair=pair,side=side,original_status=r["original_status"],original_full=r["original_full"],
            status=[r["status"],t["status"]],repeat_full=[r["full_cif"],t["full_cif"]],
            parser_same=r["parser_sha256"]==t["parser_sha256"] and r["parser_sha256"] is not None,
            repeat_CIF_sha_equal=bitwise,repeat_E3=same_geometry,history_E3=v,
            history_CIF_sha_equal=[x["cif_sha256"]==raw["cif_sha"] if raw["cif_sha"] and x["cif_sha256"] else None for x in (r,t)],
            child_status_pair=r["status"]==t["status"],ed=raw["edition"],seed=raw["seed"],arm=raw["arm"],
            case_id=raw["id"],quotient_components=raw["quotient_components"]))
    return details


def run():
    cpu()
    roster=HOME/"manifests/replay_roster.json"
    must=(HOME/"manifests/replay_roster.sha256").read_text().split()[0]
    assert digest(roster)==must
    clause=HOME/"manifests/replay_energy_boundary.md"
    assert digest(clause)==(HOME/"manifests/replay_energy_boundary.sha256").read_text().split()[0]
    z=read(roster)
    copies()
    tasks=[(p["pair"],side,r) for p in z["pairs"] for side,r in enumerate(p["rows"])]
    assert len(tasks)==48
    work=[[] for _ in range(z["workers"])]
    for repeat in (1,2):
        for idx,(key,side,r) in enumerate(tasks):
            work[(idx+repeat-1)%len(work)].append((key,side,r,repeat))
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=z["workers"]) as pool:
        out=[r for group in pool.map(lane_run,[(i,x,z) for i,x in enumerate(work)]) for r in group]
    out=sorted(out,key=lambda q:(q["pair"],q["side"],q["repeat"]))
    assert len(out)==96
    emit(HOME/"reports/P95_reconstruction_replay_results.csv",out)
    compare95=compare(out)
    dump(HOME/"manifests/replay_completed.json",dict(results=out,per_input=compare95,
            workers=z["workers"],wall_s=time.monotonic()-start,cpu_seconds=sum(x.get("python_cpu_s",0) for x in out)))
    print("REPLAY COMPLETE",Counter(x["status"] for x in out),flush=True)


if __name__=="__main__":
    name=sys.argv[1]
    if name=="select":select()
    elif name=="run":run()
    elif name=="persistent":
        folder,limit=sys.argv[2:]
        persistent(Path(folder),int(limit))
    elif name=="one":
        f,d,limit=sys.argv[2:]
        legacy(read(f),Path(d),int(limit))
