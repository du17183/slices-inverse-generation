"""New request IDs with the original C2 cached decoding and unchanged logits."""
import os
import sys
import time
from common104 import *
from reva_training import gate, panel, valid_rows

ASSIGN={"0":(10401,10403),"6":(10402,)}

def run(card):
    gate(int(card))
    import torch
    from arch46 import Replica
    from data45 import STOI
    import generate86 as base
    from validation86 import differences
    roster=load(M/"rosters.json")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.device_count()==1
    grammar=base.genx.Grammar(STOI)
    assert (base.genx.p16.PLAN["t"],base.genx.p16.PLAN["k"],base.genx.p16.PLAN["p"],base.genx.p16.PLAN["horizon"])==(.9,50,.9,415)
    contract=load(M/"training_contract.json")
    for seed in ASSIGN[card]:
        rs=roster[str(seed)]["formal"]
        assert len(rs)==300
        for arm in ("MLE","REVA"):
            start=time.monotonic()
            key=f"{seed}_{arm}"
            receipt=load(H/"checkpoints"/str(seed)/arm/"done.json")
            selected=receipt["selected"]
            root=H/"generated"/key
            root.mkdir(exist_ok=True)
            if (root/"done.json").exists():
                old=load(root/"done.json")
                assert old["weight_sha"]==selected["sha256"] and old["count"]==len(rs)
                continue
            path=Path(selected["path"])
            assert sha(path)==selected["sha256"]
            record=torch.load(path,weights_only=True,map_location="cpu")
            assert (record["seed"],record["arm"],record["source_sha256"],record["step"])==(
                seed,arm,contract["source"]["sha"],selected["step"])
            m=Replica("M1",42)
            m.load_state_dict(record["model"],strict=True)
            del record
            m.cuda().eval()
            x,p,s=base.genx.p16.p15.inputs(rs[:2],grammar)
            rg=torch.Generator(device=x.device).manual_seed(104000001)
            x=torch.cat((x,torch.randint(len(STOI),(len(x),31),device=x.device,generator=rg)),1)
            drift,_=differences(m.base,x,p,s)
            assert drift<=1e-4,drift
            torch.cuda.reset_peak_memory_stats()
            testpath=H/"checkpoints"/str(seed)/arm/"test_multiview_nll.json"
            if not testpath.exists():
                save(testpath,dict(weight_sha256=selected["sha256"],rows=panel(m,valid_rows("test"),("A0","A1"))))
            assert load(testpath)["weight_sha256"]==selected["sha256"]
            c=dict(temperature=.9,training_seed=seed,sha256=selected["sha256"])
            times=[]
            for lo in range(0,len(rs),20):
                batch=rs[lo:lo+20]
                f=root/f"block_{lo:03d}.json"
                if f.exists():
                    z=load(f)
                    assert z["weight_sha"]==c["sha256"] and [r["request_id"] for r in z["records"]]==[r["request_id"] for r in batch]
                else:
                    z=base.batch(m.base,grammar,batch,"formal",key,c,"C2")
                    for q,r in zip(z["records"],batch,strict=True):
                        assert q["request_id"]==r["request_id"] and q["rng_seed"]==r["rng"]
                        q.update(sample_id=f"P104:{seed}:{arm}:{r['candidate_id']:04d}",cohort_seed=seed,
                                 method=arm, block=r["crystal_group"])
                    save(f,z)
                for n,q in enumerate(z["records"]):
                    q["block_wall_s_divided_per_request"]=z["timing"]["held_segment_s"]/20
                times.append(z["timing"])
                print(key,lo+len(batch),"of",len(rs),flush=True)
            save(root/"done.json",dict(count=len(rs),weight_sha=c["sha256"],selected_step=selected["step"],
                  card=int(card),cuda_uuid=os.environ["CUDA_VISIBLE_DEVICES"],times=times,wall_s=time.monotonic()-start,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  kv_max_abs=drift))
            del m
            torch.cuda.empty_cache()

if __name__=="__main__":
    run(sys.argv[1])
