"""Independent confirmation of the historical C0 paired edge-order risk."""
from collections import Counter
from datetime import datetime,timezone
from io111 import *
import subprocess,sys,time,socket
import numpy as np

STAGE="C0_confirmation"
SEEDS=(11201,11202,11203)

def gate():
    from report111 import terminal_data,total
    census=read(M/"C0_census.json")
    ss=[terminal_data(s) for s in ("pilot","validation","test")]
    cpu=total(ss); gpu=sum(x["seconds_gpu"] for x in ss)
    cpu_per=max((x["seconds_geometry"]+x["seconds_eval"]+x["seconds_fp"])/x["requests"] for x in ss)*1.35
    gpu_per=max(x["seconds_gpu"]/x["requests"] for x in ss)*1.35
    test=[dict(n=n,cpu=6*n*cpu_per,gpu=6*n*gpu_per+35) for n in (64,48,32) if n<=census["eligible"]]
    fits=[x for x in test if cpu+x["cpu"]<=2700 and gpu+x["gpu"]<=2340]
    chosen=fits[0] if fits else None
    if chosen:
        save(M/"C0_locked_roster.json",read(M/"C0_candidates.json")[:chosen["n"]])
    z=dict(status="GO" if chosen else "BLOCKED",main_cpu=cpu,main_gpu=gpu,scales=test,chosen=chosen,
           candidate_source=sha(M/"C0_candidates.json"),
           roster_sha=sha(M/"C0_locked_roster.json") if chosen else None,
           protocol_sha=sha(M/"C0_protocol.md"),runner_sha256=sha(__file__),gpu_cap=min(2340-gpu,240) if chosen else 0,
           cpu_left=2700-cpu)
    save(M/"C0_gate.json",z)
    if not chosen:
        save(M/"C0_result.json",dict(status="BLOCKED",remark="主实验实际开销后的 CPU 或 GPU 余量不足以容纳预登记最小 32 对。已核验独立池，未执行支线。"))
    return bool(chosen)

def lease():
    import os
    from b2_guard import apps,query,terminate
    assert socket.gethostname().split(".")[0]=="compute-2"
    g=read(M/"C0_gate.json")
    if g["status"]!="GO":return False
    aa=apps()
    opts=[r for r in query() if "H20" in r["name"] and r["used_mib"]<=64 and not r["utilization"] and
          not any(q["uuid"]==r["uuid"] for q in aa)]
    if not opts:
        save(M/"C0_result.json",dict(status="BLOCKED",remark="独立候选和预算符合，执行时没有空闲 H20，未开展推理支线。"))
        return False
    card=min(opts,key=lambda r:(r["used_mib"],r["index"]))
    tt=time.monotonic();start=datetime.now(timezone.utc).isoformat()
    why=None
    with (L/"C0_gpu.log").open("x") as log:
        q=subprocess.Popen([sys.executable,"-B","-u",__file__,"generate"],cwd=H,
          env=os.environ|dict(CUDA_VISIBLE_DEVICES=card["uuid"],P111_UUID=card["uuid"]),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while q.poll() is None:
                if time.monotonic()-tt>g["gpu_cap"]-8:why="budget";break
                if any(r["uuid"]==card["uuid"] and r["pid"]!=q.pid for r in apps()):why="resource_conflict";break
                time.sleep(3)
        except (subprocess.SubprocessError,ValueError) as err:why=repr(err)
        finally:terminate(q)
    av=apps()
    after=time.monotonic()-tt
    released=not any(r["pid"]==q.pid and r["uuid"]==card["uuid"] for r in av)
    ok=why is None and q.returncode==0 and released and after<=g["gpu_cap"]
    save(M/"C0_lease.json",dict(status="PASS" if ok else "STOP",card=card,seconds=after,gpu_h=after/3600,released=released,
           cap=g["gpu_cap"],reason=why,returncode=q.returncode,utc_start=start,utc_end=datetime.now(timezone.utc).isoformat(),preflight=aa,after=av))
    if not ok:
        save(M/"C0_result.json",dict(status="STOP",remark="C0 支线推理工程门未通过，保留部分原始记录，未作统计解释。"))
    return ok

def generate():
    import os,torch
    from completion import batch,paired_cases
    from inference.locked_entrypoint import load_frozen_inputs
    from benchmark import tensor_inputs
    gate=read(M/"C0_gate.json"); p=M/"C0_locked_roster.json"
    assert sha(p)==gate["roster_sha"] and sha(M/"C0_protocol.md")==gate["protocol_sha"]
    assert sha(__file__)==gate["runner_sha256"]
    assert socket.gethostname().split(".")[0]=="compute-2" and os.environ["CUDA_VISIBLE_DEVICES"]==os.environ["P111_UUID"]
    roster=read(p)
    cases=sorted(paired_cases(roster),key=lambda x:(x[0]["position"],x[0]["group_id"],x[1]))
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(9,0)
    model,g,cfg=load_frozen_inputs()
    model=model.cuda()
    assert not model.training and cfg.checkpoint_sha256==read(M/"identity.json")["config"]["service"]["checkpoint_sha256"]
    root=D/STAGE;root.mkdir()
    rows_=[];hashes=[]; prior={}
    max_diff=0.
    started=time.monotonic()
    with torch.inference_mode():
        for start in range(0,len(cases),20):
            spec=cases[start:start+20]
            rows0=[dict(condition=r["condition"][0],target_system=r["condition"][1]) for r,_ in spec]
            pval,sval=tensor_inputs(rows0,g,torch.device("cuda:0"))
            ids=[[g.stoi[">"]]+list(r[k]) for r,k in spec]
            max_len=max(map(len,ids)); width=[len(r)-1 for r in ids]
            ids=[x+[g.stoi["<"]]*(max_len-len(x)) for x in ids]
            z=model(torch.tensor(ids,device="cuda:0"),prop=pval,sym=sval)[0][list(range(len(ids))),width]
            assert z.shape==(len(ids),183) and torch.isfinite(z).all()
            for (r,k),vv in zip(spec,z.cpu().numpy(),strict=True):prior[r["group_id"],k]=vv
        np.savez_compressed(root/"dense_prefix.npz",view=np.array([f"{i}_{k}" for i,k in prior]),logits=np.array(list(prior.values())))
        for seed in SEEDS:
            for start in range(0,len(cases),20):
                spec=cases[start:start+20]
                generated,traces,_,diff=batch(spec,model,g,"C0",seed,prior)
                max_diff=max(diff,max_diff)
                z=[r|dict(record_id=r["row_id"]) for r in generated]
                rows_.extend(z)
                p=root/f"trace_{seed}_{start}.npz"
                np.savez_compressed(p,row_id=np.array([r["row_id"] for r in z]),batch_index=[x[0] for x in traces],
                  position=[x[1] for x in traces],chosen=[x[2] for x in traces],logits=np.stack([x[3] for x in traces]),
                  support=np.packbits(np.stack([x[4] for x in traces]),axis=1),filter=np.packbits(np.stack([x[5] for x in traces]),axis=1))
                spans=root/f"trace_{seed}_{start}.json";save(spans,z)
                hashes.append(dict(file=p.name,sha256=sha(p),sidecar=spans.name,sidecar_sha256=sha(spans)))
            print("C0 confirmation",seed,len(rows_),time.monotonic()-started,flush=True)
    assert len(rows_)==6*len(roster)==len({r["row_id"] for r in rows_})
    save(root/"generated.json",rows_)
    save(root/"generation_receipt.json",dict(requests=len(rows_),decoded_seeds=list(SEEDS),checkpoint_sha256=cfg.checkpoint_sha256,
            wall_s=time.monotonic()-started,max_dense_vs_cache=max_diff,hashes=hashes,
            peak_allocated=torch.cuda.max_memory_allocated(),backward_calls=0,training=False,
            generated_sha256=sha(root/"generated.json")))

def analyze():
    from stats111 import effect
    root=D/STAGE/"evaluation/work"
    g=read(root/"endpoint_records.json")
    pr={k["structure_sha256"]:k for k in map(json.loads,(root/"alignn/predictions.jsonl").read_text().splitlines())}
    out=[]
    for r in g:
        x=r["geometry"]
        a=pr[x["structure_sha256"]]["eform"] if x["valid"] else None
        error=abs(a-r["condition"][0]["formation_energy_per_atom"]) if a is not None else None
        out.append(dict(target=r["structure_id"],view=r["view"],seed=r["sampling_seed"],status=x["status"],cif=x["cif"],
                        valid=x["valid"],eform=a,eform_error=error,hit=error is not None and error<=.35))
    expected=read(M/"C0_gate.json")["chosen"]["n"]
    assert len(out)==expected*6
    m={}
    for x in ("hit","valid"):
        groups={}
        for t in {r["target"] for r in out}:
            y=[[r[x] for r in out if r["target"]==t and r["view"]==v] for v in "AB"]
            assert all(len(z)==3 for z in y)
            groups[t]=[np.mean(z) for z in y]
        m[x]=effect({i:j[0] for i,j in groups.items()},{i:j[1] for i,j in groups.items()},1122026)
    z=m["hit"];l,u=z["ci95"]
    desc="确认至少 5pp 下降风险" if u<-.05 else "此队列排除 5pp 下降风险" if l>-.05 else "无法确认或排除 5pp 下降风险"
    msg=f"独立 C0 支线 {expected} 个晶体、三采样流。形成能代理命中 B−A 为 {100*z['delta']:+.2f} pp（95% CI [{100*l:+.2f}, {100*u:+.2f}]），{desc}。"
    emit(D/STAGE/"per_request.csv",out)
    save(M/"C0_result.json",dict(status="PASS",remark=msg,verdict=desc,metrics=m,n=expected))
    print(msg,flush=True)

if __name__=="__main__":
    x={"gate":gate,"lease":lease,"generate":generate,"analyze":analyze}[sys.argv[1]]()
    raise SystemExit(1 if x is False else 0)
