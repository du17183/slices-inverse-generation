"""Frozen P100 heads installed into the native incremental PRA decoder."""
import math
import os
import socket
import sys
import time

from common101 import *
import torch
from torch.nn import functional as F

from data45 import BOS, EOS, STOI, SYSTEMS
from models92 import MAX_NODES, IncrementalState, Structured, StructuredCache, cache_for as native_cache, full_state
from reference100 import ReferenceHead
from recover92 import TelemetryView


class HeadCache(StructuredCache):
    def streams(self, h, s, position):
        for i, layer in enumerate(self.base.blocks_1, 1):
            h = self.step_block(h, layer, 0, i, position)
        for i, layer in enumerate(self.base.blocks_2, 1):
            s = self.step_block(s, layer, 1, i, position)
        hidden = self.base.ln_f(self.base.linear(torch.cat((h, s), -1)))
        z = self.base.head(hidden)
        if position == 0:
            return z
        if self.state is None:
            self.state = IncrementalState(self.word)
        meta = self.state.append(self.word, self.base)
        head = self.base.p101_reference
        cache = self.secondary["structure"]
        if "keys" not in cache:
            cache["keys"] = hidden.new_zeros((len(hidden), MAX_NODES, 96))
        keys = cache["keys"]
        val = F.linear(hidden, head.k)
        if head.e is not None:
            pos = torch.full_like(self.word, position - 1)
            residual = head.residual_memory(head.e, hidden, self.word)
            residual = residual + head.residual_memory(head.d, hidden, pos)
            val = val + .25 * (F.layer_norm(val + residual, (96,)) - F.layer_norm(val, (96,)))
        slot = (meta["n"]-1).clamp(0, MAX_NODES-1).unsqueeze(-1).expand_as(val)
        keys.scatter_(1, slot, torch.where(meta["declare"].unsqueeze(-1), val, keys.gather(1, slot)))
        return self.base.structure.combine(hidden, z, keys, meta, self.base.node_ids)


def cache_for(model):
    if hasattr(model, "p101_reference"):
        return TelemetryView(HeadCache(model))
    cache = native_cache(model)
    return TelemetryView(cache) if isinstance(cache, StructuredCache) else cache


def prepared(case):
    model = native_model(case)
    if case["head_path"] is not None:
        p = Path(case["head_path"])
        assert sha(p) == case["head_sha256"]
        data = torch.load(p, weights_only=True, map_location="cpu")
        arm = case["arm"]
        assert (data["seed"],data["variant"],data["steps"],data["base_sha256"]) == (
            case["training_seed"],arm,case["training_steps"],case["sha256"])
        assert model.structure.key.weight.shape == model.structure.query.weight.shape == (96,512)
        ref = ReferenceHead(arm, model.structure.key.weight, model.structure.query.weight)
        ref.load_state_dict(data["state"], strict=True)
        assert all(v.dtype == torch.float32 and torch.isfinite(v).all() for v in ref.parameters())
        assert sum(v.numel() for v in ref.parameters()) == case["trained_parameters"]
        # Native combine projects with the frozen head's Q. Keep all other original weights.
        model.structure.query.weight.copy_(ref.q)
        model.p101_reference = ref
    return model.eval()


@torch.inference_mode()
def check(model, grammar, sample):
    import generate86 as engine
    device = model.head.weight.device
    _,p,s = engine.genx.p16.p15.inputs(sample[:3],grammar)
    raw = [
        ["Si","O","Li","O","0","1","+oo","0","2","o+o","1","3","oo+","2","3","ooo"],
        ["O","O","Fe","Li","0","2","o+o","1","3","oo+","0","3","+oo","1","2","ooo"],
        ["C","Fe","O","O","0","2","oo+","0","1","+oo","1","2","o+o","0","3","ooo"]]
    x = torch.tensor([[BOS,*[STOI[w] for w in words]] for words in raw],device=device)
    sub = getattr(model,"p101_reference",None)
    is_pra = isinstance(model,Structured)
    trace=[]
    if sub is None:
        full = model(x,prop=p,sym=s)[0]
    else:
        hidden=[]
        hook = model.head.register_forward_pre_hook(lambda _m, args: hidden.append(args[0]))
        try:
            model(x,prop=p,sym=s)
        finally:
            hook.remove()
        h = hidden[0]
        z = model.head(h).float()
        meta = full_state(x,model.roles,model.endpoint,model.periods)
        slots = (meta["first"][:,None] + torch.arange(MAX_NODES,device=device)).clamp_max(x.shape[1]-1)
        declarations = h.gather(1,slots.unsqueeze(-1).expand(-1,-1,h.shape[-1]))
        ids = x.gather(1,slots)
        outputs=[]
        for t in range(x.shape[1]):
            m = {k:v[:,t:t+1] for k,v in meta.items() if k in ("n","good","phase")}
            n,good,phase = (m[k] for k in ("n","good","phase"))
            route = good & (n>0) & (phase!=2)
            legal = torch.arange(MAX_NODES,device=device)[None]<n
            scores = sub(h[:,t],declarations,ids,slots,None,None,legal)
            normalized = scores.masked_fill(~(legal | (~route & (torch.arange(MAX_NODES,device=device)[None]==0))),-torch.inf)
            normalized = torch.where(legal,normalized,torch.where(route,normalized,torch.zeros_like(normalized)))
            lp = F.log_softmax(normalized,dim=-1).unsqueeze(1)
            v = z[:,t:t+1]
            gate = model.structure.gate(h[:,t:t+1]).float()
            keep = v + F.logsigmoid(-gate)
            nodes = torch.logaddexp(keep.index_select(-1,model.node_ids),v.logsumexp(-1,keepdim=True)+F.logsigmoid(gate)+lp)
            out = torch.where(route[:,:,None],keep.scatter(-1,model.node_ids.expand_as(nodes),nodes),v)
            if t == 7:
                trace.append(dict(source="synthetic causal engineering fixture",prefix=raw[0][:t],position=t,
                    visible_nodes=int(n[0,0]),vocab_logits=v[0,0].tolist(),
                    pointer_logp=[float(w) if math.isfinite(w) else None for w in lp[0,0].tolist()],
                    gate=float(gate[0,0].sigmoid()),fused_logits=out[0,0].tolist()))
            outputs.append(out)
        full = torch.cat(outputs,1)
    z = cache_for(model)
    recovered = torch.cat([z(x[:,:t+1],prop=p,sym=s)[0] for t in range(x.shape[1])],1)
    e = float((full-recovered).abs().max())
    assert e <= 1e-4, e
    altered=x.clone()
    altered[:,4]=STOI["Mg"]
    a,b = cache_for(model),cache_for(model)
    for t in range(4):
        assert torch.equal(a(x[:,:t+1],prop=p,sym=s)[0],b(altered[:,:t+1],prop=p,sym=s)[0])
    if is_pra:
        assert z.cache.secondary["structure"]["keys"].shape == (3,20,96)
    return dict(logit_parity_maxabs=e,no_future_token=True,native_gate=True,main_head_only=True,
                full_reference_trace=trace)


def run(card, mode):
    assert mode in ("smoke","formal")
    verify(M/"formal.sha256",H)
    auth=read(M/"authorization.json")
    assert auth["user_sha256"]==sha(M/"user_protocol.md") and auth["total_gpu_s"]==7200
    assert socket.gethostname().split(".")[0]==auth["host"]
    assert os.environ["CUDA_VISIBLE_DEVICES"]==auth["cards"][str(card)]==CARDS[card]
    if mode=="formal":
        assert read(M/"smoke_acceptance.json")["status"]=="PASS"
    import generate86 as engine
    import trainx
    trainx.OUT=H
    trainx.bind()
    engine.cache_for=cache_for
    torch.set_num_threads(1)
    grammar=engine.genx.Grammar(STOI)
    assert (engine.genx.p16.PLAN["t"],engine.genx.p16.PLAN["k"],engine.genx.p16.PLAN["p"],
            engine.genx.p16.PLAN["horizon"]) == (.9,50,.9,415)
    rosters=rowsets()
    with torch.inference_mode():
        for case,c in read(M/"cases.json").items():
            if c["card"]!=card:
                continue
            started=time.monotonic()
            seed,arm=c["training_seed"],c["arm"]
            roster=rosters[str(seed)][mode]
            root=paths(mode,case)
            assert not (root/"done.json").exists()
            model=prepared(c).cuda()
            torch.cuda.synchronize()
            pcount=sum(p.numel() for p in model.parameters())
            # The frozen original key remains resident but the adapted path does not call it.
            if c["head_path"] is not None:
                pcount -= 2*512*96
            receipt=check(model,grammar,roster) if mode=="smoke" else read(paths("smoke",case)/"model.json")["checks"]
            dump(root/"model.json",dict(checks=receipt,parameter_count=pcount,card=card,variant=arm,
                head_sha=c["head_sha256"],checkpoint_sha256=c["sha256"],load_s=time.monotonic()-started))
            torch.cuda.reset_peak_memory_stats()
            start=time.monotonic()
            times=[]
            for lo in range(0,len(roster),BATCH):
                file=root/f"block_{lo:03d}.json"
                assert not file.exists()
                batch=roster[lo:lo+BATCH]
                out=engine.batch(model,grammar,batch,"P101",case,c,"C2")
                for g,q in zip(out["records"],batch,strict=True):
                    assert g["request_id"]==q["request_id"] and g["rng_seed"]==q["rng"] and g["condition"]==q["condition"]
                    g.update(sample_id=f"{q['request_id']}:{arm}",method=arm,cohort_seed=seed,physical_card=card,
                             head_sha256=c["head_sha256"],native_gate=True,probability_order="native fusion, T, C2, top-k, top-p, multinomial")
                dump(file,out)
                times.append(out["timing"])
                print("GEN",mode,case,lo+BATCH,len(roster),round(out["timing"]["held_segment_s"],3),flush=True)
            dump(root/"done.json",dict(count=len(roster),card=card,sha256=c["sha256"],times=times,wall_s=time.monotonic()-start,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved()))
            del model
            torch.cuda.empty_cache()


if __name__=="__main__":
    run(int(sys.argv[1]),sys.argv[2])
