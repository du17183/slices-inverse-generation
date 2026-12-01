"""Only generate the sealed P97 condition grid with the exact P93 causal decoder."""
import os
import socket
import sys
import time

from common97 import *


def bootstrap(card):
    verify(M/"formal_requests.sha256")
    assert read(M/"admission.json")["status"]=="PASS"
    authorization=read(M/"authorization.json")
    assert socket.gethostname().split(".")[0]==authorization["host"]=="compute-2" and card in CARDS
    assert os.environ["CUDA_VISIBLE_DEVICES"]==CARDS[card]
    assert sha(M/"user_protocol.md")==authorization["user_sha"]
    assert authorization["max_gpu_s"]==14400
    return authorization


def run(card):
    authorization=bootstrap(card)
    import torch
    import generate86 as engine
    import validation86
    from data45 import BOS, STOI, SYSTEMS
    from models92 import cache_for, StructuredCache
    from recover92 import TelemetryView

    torch.set_num_threads(1)
    import trainx
    trainx.OUT=H
    trainx.bind()
    engine.cache_for=lambda m: TelemetryView(z) if isinstance((z:=cache_for(m)),StructuredCache) else z
    validation86.cache_for=engine.cache_for
    grammar=engine.genx.Grammar(STOI)
    assert (engine.genx.p16.PLAN["t"],engine.genx.p16.PLAN["k"],engine.genx.p16.PLAN["p"],engine.genx.p16.PLAN["horizon"])==(.9,50,.9,415)
    device=torch.device(engine.genx.p16.p15.DEVICE)
    assert device.type=="cuda" and device.index in (None,0)
    with torch.inference_mode():
        cases=read(M/"cases.json")
        for model_key,c in cases.items():
            if c["card"]!=card:
                continue
            seed=c["training_seed"]
            jobs=[cell_id(seed,c["method"],i) for i in range(4)]
            if all((T/"generation"/key/"done.json").is_file() for key in jobs):
                continue
            t=time.monotonic()
            model=native_model(c).cuda().eval()
            torch.cuda.synchronize()
            loading=time.monotonic()-t
            prompt=torch.tensor([[BOS,*[STOI[w] for w in ("Si","O","Li","O","0","1","+oo","0","2","o+o","1","3","oo+")]]],
                                device="cuda").repeat(4,1)
            p=torch.tensor([[x] for x in TARGETS],device="cuda")
            sx=torch.eye(7,device="cuda")[:1].repeat(4,1)
            err,_=validation86.differences(model,prompt,p,sx)
            assert err<=1e-4,(model_key,err)
            dump(T/"generation"/f"{model_key}_model.json",dict(checkpoint_sha256=c["sha256"],load_s=loading,
                 cached_full_maxabs=err,card=card,device=torch.cuda.get_device_name(0),ar_main_head_only=True))
            for i,key in enumerate(jobs):
                root=T/"generation"/key
                started=time.monotonic()
                roster=read(M/f"requests_{seed}_T{i+1}.json")
                assert len(roster)==N
                _,actual,sy=engine.genx.p16.p15.inputs(roster[:1],grammar)
                assert actual.item()==TARGETS[i]
                prop=model.prop_nn(actual[:,None,:])+model.type_emb(torch.zeros(1,1,device="cuda",dtype=torch.long))
                assert torch.isfinite(prop).all()
                emb_path=root/"conditioning_embedding.json"
                dump(emb_path,dict(raw_eV_atom=TARGETS[i],actual_input=actual.cpu().tolist(),dtype=str(actual.dtype),embedding=prop[0,0].cpu().tolist(),
                      embedding_dim=int(prop.shape[-1]),checkpoint_sha256=c["sha256"],property_type_emb_added=True))
                emb_sha=sha(emb_path)
                times=[]
                torch.cuda.reset_peak_memory_stats()
                for lower in range(0,len(roster),BATCH):
                    part=roster[lower:lower+BATCH]
                    file=root/f"block_{lower:03d}.json"
                    if file.is_file():
                        block=read(file)
                        assert block["weight_sha"]==c["sha256"] and [q["request_id"] for q in block["records"]]==[q["request_id"] for q in part]
                        assert all(q["condition_embedding_sha256"]==emb_sha for q in block["records"])
                    else:
                        block=engine.batch(model,grammar,part,"P97",key,c,"C2")
                        for q,a in zip(block["records"],part,strict=True):
                            q.update(sample_id=f"P97:{key}:{a['candidate_id']:04d}",cohort_seed=seed,method=c["method"],target_id=i+1,
                                     condition_embedding_sha256=emb_sha,physical_card=card)
                        dump(file,block)
                    times.append(block["timing"])
                    print("GEN",key,lower+BATCH,N,round(block["timing"]["held_segment_s"],3),flush=True)
                dump(root/"done.json",dict(count=len(roster),weight_sha=c["sha256"],card=card,kv_parity=err,
                     times=times,wall_s=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                     peak_reserved_bytes=torch.cuda.max_memory_reserved(),embedding_sha256=emb_sha))
            del model
            torch.cuda.empty_cache()
        print("GPU DONE",card,flush=True)


if __name__=="__main__":
    run(int(sys.argv[1]))
