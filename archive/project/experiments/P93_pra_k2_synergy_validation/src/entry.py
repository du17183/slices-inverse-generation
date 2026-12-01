"""Coordinate seed-specific panels while retaining frozen sampling and scoring."""
from pathlib import Path
import os
import sys

from prep import ROOT, ARMS, SEEDS, STEPS, PHASE_N, bind, read, dump, sha, verify


def case(arm, stem, run,cfg):
    path=run/"training"/arm
    d=read(path/f"{stem}.json")
    t=d["totals"]
    file=path/f"{stem}.pt"
    return dict(method=arm,path=str(file),sha256=sha(file),step=d["step"],physical_updates=d["step"],
         n=20000,training_seed=cfg["seed"],temperature=cfg["temperature"],tokens=t["tokens"],
         auxiliary_tokens=t["auxiliary_tokens"],gpu_event_s=t["gpu_event_s"],exposures=t["exposures"],
         validation=d["validation"],complete_training_clock_s=d["complete_training_clock_s"])


def panel(run,cfg,name):
    from panels86 import write,baseline,checked
    if checked(name):
        return
    d=run/"manifests"
    more=()
    if name=="dev":
        cases={"F0":baseline()}
        for step in STEPS[1:]:
            for arm in ARMS:
                assert read(run/"training"/arm/"done.json")["total_updates"]==2000
                cases[f"{arm}-u{step:04d}"]=case(arm,f"step_{step}",run,cfg)
    elif name=="test":
        from core86 import manifest
        dev=manifest("dev")
        data=read(run/"dev/analysis/metrics.json")
        cutoff=data["F0"]["metrics"]["ALIGNN"]["novel"]-5
        owners,choices,cases={},{},{}
        for arm in ARMS:
            options=[]
            for f in ("F0",*(f"{arm}-u{s:04d}" for s in STEPS[1:])):
                metric=data[f]["metrics"]["ALIGNN"]
                options.append(dict(case=f,step=dev[f]["step"],joint=metric["joint"],novel=metric["novel"],allowed=metric["novel"]>=cutoff-1e-9))
            high=max(q["joint"] for q in options if q["allowed"])
            winner=min((q for q in options if q["allowed"] and high-q["joint"]<1-1e-9),key=lambda q:q["step"])
            k=owners[arm]=winner["case"]
            cases[k]=dev[k]
            choices[arm]=dict(candidates=options,selected=winner,sha256=dev[k]["sha256"])
        pick=d/"selection.json"
        own=d/"test_owners.json"
        dump(pick,dict(choices=choices,novelty_cutoff=cutoff,dev_sha=sha(run/"dev/analysis/metrics.json")))
        dump(own,owners)
        more=(pick,own)
    else:
        cases={}
        belongs={}
        blocked={}
        for budget,file in (("updates","step_2000"),("tokens","tokens"),("clock","full120")):
            owners={}
            for arm in ARMS:
                tr=run/"training"/arm
                if budget=="clock" and not (tr/"full120_clock_receipt.json").is_file():
                    blocked[arm]="no durable checkpoint inside 120 second contract"
                    continue
                q=case(arm,file,run,cfg)
                if budget=="tokens": assert q["tokens"]==cfg["main_tokens"]
                same=next((k for k,t in cases.items() if (q["method"],q["step"],q["sha256"])==(t["method"],t["step"],t["sha256"])),None)
                candidate=same or f"{arm}-{budget}"
                cases[candidate]=q
                owners[arm]=candidate
            belongs[budget]=owners
        lock=d/"budget_owners.json"
        dump(lock,dict(owners=belongs,blocked=blocked))
        more=(lock,)
    for i,k in enumerate(cases):
        cases[k]=cases[k]|dict(card=6*(i%2))
    rows=read(d/f"{name}_source_requests.json")
    assert len(rows)==PHASE_N[name]
    write(name,cases,rows,more)


def generation(run,cfg,name):
    import torch
    import generate86 as engine
    import validation86
    from data45 import START_SHA
    from combination import build
    from models92 import cache_for, StructuredCache
    from recover92 import TelemetryView
    default=engine.model_for
    engine.cache_for=lambda model: (TelemetryView(cache) if isinstance((cache:=cache_for(model)),StructuredCache) else cache)
    validation86.cache_for=cache_for

    @torch.inference_mode()
    def model_for(conf,disable=False):
        if conf["method"] in ("Frozen","MLE","K2"):
            return default(conf,disable)
        path=Path(conf["path"])
        assert sha(path)==conf["sha256"]
        state=torch.load(path,map_location="cpu",weights_only=True)
        arm=conf["method"]
        assert (state["step"],state["seed"],state["arm"],state["source_sha256"])==(conf["step"],cfg["seed"],arm,START_SHA)
        m=build(arm,cfg["seed"])
        m.load_state_dict(state["model"],strict=True)
        return m.base.cuda().eval()
    engine.model_for=model_for
    packet=engine.batch
    def tagged(net,g,rows,phase,key,c,mode):
        z=packet(net,g,rows,phase,key,c,mode)
        prefix=f"P93:{cfg['seed']}:{phase}:{key}"
        for q,r in zip(z["records"],rows,strict=True):
            assert q["request_id"]==r["request_id"]
            q.update(sample_id=f"{prefix}:{r['candidate_id']:04d}",block=f"{prefix}:{r['batch_id']}",
                     cohort_seed=cfg["seed"])
        return z
    engine.batch=tagged
    engine.run(name)


def offline(run,cfg,name,action):
    from core86 import manifest
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    r=run/name
    cases=tuple(manifest(name))
    if action=="reconstruction":
        import reconx
        reconx.OUT=r
        reconx.CASES=cases
        choose=reconx.choose_cpus
        slot=SEEDS.index(cfg["seed"])%2
        reconx.choose_cpus=lambda offset, count:choose(24+slot*32,32)
        sys.argv=[sys.argv[0],"formal"]
        reconx.main()
    elif action=="alignn":
        import score77
        score77.OUT=r
        score77.cases=lambda _: cases
        score77.main(93)
    else:
        from concurrent.futures import ProcessPoolExecutor
        import stats86
        stats86.old.ProcessPoolExecutor=lambda max_workers:ProcessPoolExecutor(max_workers=min(max_workers,10))
        stats86.run(name)


def main():
    seed,task,arg=sys.argv[1:]
    if task=="gpu_contract":
        from contracts import test
        q=test("cuda")
        dump(ROOT/"manifests"/f"engineering_cuda_{os.environ['P86_CARD']}.json",q)
        print(q,flush=True)
        return
    r,cfg=bind(int(seed))
    if task=="train":
        from train93 import run
        run(r,cfg,arg)
    elif task=="panel":
        panel(r,cfg,arg)
    elif task=="generate":
        verify(r/"manifests"/f"{arg}_freeze.sha256",r)
        generation(r,cfg,arg)
    else:
        offline(r,cfg,arg,task)


if __name__=="__main__":
    main()
