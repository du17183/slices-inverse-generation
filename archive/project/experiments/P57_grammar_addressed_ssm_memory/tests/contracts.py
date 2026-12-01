"""Deterministic replay only. No token sampling, reconstruction or training."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import socket
import time

import torch

from attachment import Attached, addresses
from constraints import State
from io27 import BOS, EOS, STOI, SYSTEMS, VOCAB, WINDOW
from model_cache import Engine, GrammarTrack, conditioned_prefix, load_model, readout
from memory import Adapter, NodeMemory
from recurrence import projection, reference, ssd_oracle

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
CONF = json.loads((HERE / "configs/contract.json").read_text())
CASES = HERE / "data/frozen_prefixes.json"


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def data_paths():
    return [ROOT / f"experiments/P46_mtp_k2_replication/runs/seed_{seed}/M3/C2/raw.json"
            for seed in CONF["history_train_seeds"]]


def load_history():
    for path in data_paths():
        for row in json.loads(path.read_text()):
            ids = row["token_ids"]
            assert len(ids) == WINDOW and BOS not in ids
            first = row["first_eos"]
            desired = [BOS, *(ids if first is None else ids[:first + 1])]
            if first is not None:
                assert desired[-1] == EOS
            tokens = desired[:WINDOW]
            yield dict(id=row["sample_id"], tokens=tokens, system=row["target_system"],
                       energy=row["condition"]["formation_energy_per_atom"], provenance=str(path.relative_to(ROOT)),
                       full_length=len(desired))


def conditions(row, device):
    # Original P46/P15 decoder passes the physical target directly.
    energy = row["energy"]
    p = torch.tensor([[energy]], device=device, dtype=torch.float32)
    s = torch.eye(7, device=device)[[SYSTEMS.index(row["system"])]]
    return p, s


def delta(a, b, limit, label):
    if a.shape != b.shape:
        raise AssertionError(f"{label}: {a.shape} versus {b.shape}")
    err = float((a.float()-b.float()).abs().max()) if a.numel() else 0.
    assert torch.isfinite(a).all() and torch.isfinite(b).all(), f"{label}: nonfinite"
    if err > limit:
        raise AssertionError(f"{label} max delta {err:.9g} > {limit:.9g}")
    return err


def exact(a, b, label):
    if not torch.equal(a, b):
        raise AssertionError(f"{label} is not bitwise equal")


def touch(ledger, test, **metrics):
    ledger[test] = {"status": "PASS", **metrics}
    directory = HERE / "data" if "CUDA_VISIBLE_DEVICES" not in os.environ or not os.environ["CUDA_VISIBLE_DEVICES"] else HERE / "benchmarks"
    save_json(directory / ("cpu_tests_partial.json" if directory.name == "data" else "gpu_tests_partial.json"), ledger)
    print(test, metrics, flush=True)


def parameter_counts(model, adapter):
    by = {}
    for name, p in adapter.named_parameters():
        tag = "ssm" if name.split(".")[1:2] and name.split(".")[1] in {"x","b","c","dt","log_decay"} else name.split(".")[0]
        if name.startswith("core.") and tag != "ssm":
            tag = "retrieval" if name.startswith("core.read") else "fusion"
        by[tag] = by.get(tag, 0) + p.numel()
    return dict(base=sum(v.numel() for v in model.parameters()), total_adapter=sum(by.values()),
                trainable_adapter=sum(v.numel() for v in adapter.parameters() if v.requires_grad),
                parameterless_memory=0, groups=by)


def mask_eq(track, state, toks, testset):
    reference_parser = State(track.grammar)
    for tok in toks[1:]:
        reference_parser.append(VOCAB[tok])
    native = set(track.grammar.stoi[word] for word in reference_parser.allowed(WINDOW-len(toks)+1, 2))
    assert set(track.allowed(state, len(toks))) == native
    testset.add(state.phase)


def coverage(track, ledger):
    labels = [(0,32), (33,64), (65,128), (129,256), (257,10000)]
    summary = [dict(lo=a, hi=min(b, 415), u=0, v=0, reads=0, aligned=0, latency_ns=0, requests=set(), nodes=set())
               for a,b in labels]
    rows, phases, bad = [], set(), []
    for row in load_history():
        tokens = row["tokens"]
        try:
            parser, events = track.parse(tokens)
        except ValueError as exc:
            bad.append({"id": row["id"], "reason": str(exc)})
            continue
        mask_eq(track, parser, tokens, phases)
        memory = NodeMemory(torch.zeros(4), 4, track.slots)
        aligned = []
        for e in events:
            if e.write >= 0:
                memory.write(e.write, torch.tensor([e.write, e.position, e.declared, 1.], dtype=torch.float32),
                             e.position, e.element)
            if e.role not in {"U","V"}:
                continue
            i = int(VOCAB[tokens[e.position]])
            d = e.position - memory.metadata[i].position
            group = next(j for j,(a,b) in enumerate(labels) if a <= d <= b)
            summary[group][e.role.lower()] += 1
            if e.role == "U":
                aligned.append((i, group, memory.metadata[i].position))
                summary[group]["requests"].add(row["id"])
                summary[group]["nodes"].add((row["id"], i))
        if aligned:
            start = time.perf_counter_ns()
            got, mask = memory.read([i for i, *_ in aligned])
            elapsed = time.perf_counter_ns()-start
            assert mask.all()
            for read, (i, group, pos) in zip(got.tolist(), aligned, strict=True):
                summary[group]["reads"] += 1
                assert read[:2] == [i, pos]
                summary[group]["aligned"] += 1
                summary[group]["latency_ns"] += elapsed/len(aligned)
        rows.append((row, events))
    assert len(rows) >= 9
    for g in summary:
        g["requests"] = len(g["requests"])
        g["nodes"] = len(g["nodes"])
    save_json(HERE/"data/history_coverage.json", {"rows":len(rows), "failures":bad, "ref_bins":summary,
              "max_length":max(len(r["tokens"]) for r,e in rows),
              "max_nodes":max(max(e.declared for e in events) for _,events in rows),
              "systems":sorted({r["system"] for r,e in rows}), "scope":"frozen P46 C2 only"})
    # Representative traces chosen by deterministic input coverage, not by outputs/latency.
    shortlist = {}
    for n in (32,64,128,256):
        for record, events in rows:
            if len(record["tokens"]) >= n and max(e.declared for e in events[:n]) >= 2:
                shortlist[str(n)] = dict(record, tokens=record["tokens"][:n])
                break
    longest, _ = max(rows, key=lambda a: len(a[0]["tokens"]))
    longest_lag, _ = max(rows, key=lambda a: max((e.position-next(x.position for x in a[1] if x.write==e.query)
                                                 for e in a[1] if e.query>=0), default=0))
    closure = next(r for r, es in rows if es[-1].role=="EOS" and 45 < len(es) < 100)
    shortlist.update(longest=longest, long_reference=longest_lag, closure=closure)
    for k in ("32", "64", "128", "256", "longest", "long_reference", "closure"):
        assert k in shortlist
    save_json(CASES, shortlist)
    touch(ledger, "historical_coverage", parsed=len(rows), rejected=len(bad), max_length=len(longest["tokens"]),
          groups=[(g["u"],g["v"]) for g in summary], tested_final_phases=sorted(phases))
    return shortlist


def baseline(eng, cases, ledger, device):
    direct = Engine(eng.model, None, eng.tracker, False)
    hid = []
    def record(_, args, output):
        hid.append(output.detach().clone())
    hook = eng.model.linear.register_forward_hook(record)
    tested_roles = set()
    try:
        for name in ("32","64","long_reference","closure","longest"):
            row=cases[name]
            p,s = conditions(row, device)
            state, events = eng.tracker.parse(row["tokens"])
            ids=eng.tokens(row["tokens"])
            orig=eng.model(ids, prop=p, sym=s)[0]
            off=direct.forward(ids,p,s)
            exact(orig,off,"disabled logits")
            exact(hid[-2],hid[-1],"disabled hidden")
            saved_gate=eng.adapter.alpha.clone()
            eng.adapter.alpha.zero_()
            try:
                gate=eng.forward(ids,p,s,events)
                exact(orig,gate,"enabled hook with scalar gate set to zero")
            finally:
                eng.adapter.alpha.copy_(saved_gate)
            exact(orig.softmax(-1),off.softmax(-1),"disabled probabilities")
            exact(orig.topk(30).indices,off.topk(30).indices,"disabled top-k")
            def nucleus(logits):
                p, seq = logits.sort(descending=True)
                limits=(p.softmax(-1).cumsum(-1)>0.9).roll(1,-1)
                limits[...,0]=False
                return seq.masked_fill(limits,-1)
            exact(nucleus(orig),nucleus(off),"disabled top-p")
            for event in events:
                tested_roles.add(event.role)
            for length in {1,len(events),*[e.position+1 for e in events if e.role in ("U","V","PERIOD","EOS")][:9]}:
                sub=eng.tracker.parse(row["tokens"][:length])[0]
                mask_eq(eng.tracker,sub,row["tokens"][:length],set())
    finally:
        hook.remove()
    assert {"NODE","U","V","PERIOD","EOS"} <= tested_roles
    touch(ledger,"baseline_identity",examples=5,roles=sorted(tested_roles),bitwise=True,scalar_zero_bitwise=True,extra_adapter_calls=0)


def mathematical(eng, cases, ledger, device):
    from recurrence import make_backend
    adapter = eng.adapter
    torch.manual_seed(570011)
    checks=[]
    for T in (32,64,128,256,512,len(cases["longest"]["tokens"])):
        h=torch.randn(2,T,128,device=device)*.45
        for q in (False, True):
            values=projection(adapter.core,h,q)
            a,l,dt,b,c=values
            z=adapter.initial(h).expand(2,-1,-1,-1).contiguous()
            yh,sh=reference(a.float(),l,dt,b.float(),c.float(),z)
            ys,ss=ssd_oracle(a.float(),l,dt,b.float(),c.float(),z)
            tol=CONF["bf16_projection_fp32_state_abs" if q else "fp32_recurrence_abs"]
            s1=delta(yh,ys,tol,"author SSD output")
            s2=delta(sh,ss,tol,"author SSD state")
            y,g=eng.adapter.backend(*values,z)
            err=delta(yh,y,tol,"engine recurrence")
            err2=delta(sh,g,tol,"engine state")
            if q:
                fp=projection(adapter.core,h,False)
                fp_y,_=reference(*fp,z)
                assert torch.allclose(fp_y,y,atol=CONF["bf16_change_vs_fp32_atol"],
                                      rtol=CONF["bf16_change_vs_fp32_rtol"])
            parts=[];state=z
            for t in range(T):
                result,state=eng.adapter.backend(*(x[:,t:t+1] for x in values),state)
                parts.append(result)
            tmp=delta(y,torch.cat(parts,1),tol,"kernel prefill vs step")
            tmp2=delta(g,state,tol,"kernel final state")
            checks.append(dict(length=T,projection_precision="BF16" if q else "FP32",author_value_abs=s1,
                author_state_abs=s2,kernel_reference_value_abs=err,kernel_reference_state_abs=err2,
                step_abs=tmp,step_state_abs=tmp2))
    touch(ledger, "recurrence", matrix=checks, conv_state="identity and zero storage in P56")


def memory_equal(a,b,limit):
    assert a.version == b.version and a.metadata == b.metadata
    return delta(a.bank,b.bank,limit,"node bank")


def arch_equivalence(eng, cases, ledger, device):
    B=CONF["fp32_backbone_abs"]
    R=CONF["fp32_recurrence_abs"]
    values=[]
    for name in ("32","64","128","256","longest","closure"):
        row=cases[name]
        tokens=row["tokens"]
        p,s=conditions(row,device)
        full, output, events=eng.prefill(name, tokens, p, s)
        cur, _, _=eng.prefill(name, tokens[:1], p, s)
        direct=eng.forward(eng.tokens(tokens),p,s,events)
        xn=delta(direct,output,B,"separate native full prefix")
        full_hidden,_=conditioned_prefix(eng.model,eng.tokens(tokens),p,s)
        updates,_,bank,got,_,_=eng.adapter.complete(full_hidden[0],events)
        # Compare native P56 reference end-to-end on a frozen prefix.
        old=Attached().eval()
        old.load_state_dict(eng.adapter.state_dict(),strict=True)
        # Exercise this same path in both CPU and GPU testing. P56 address
        # construction stays on CPU even when the fused features come from H20.
        w,r=addresses(torch.tensor([tokens]))
        z,_=old.core(old.dn(full_hidden.cpu()),w,r)
        cpu_delta=old.up(z).to(full_hidden.device)
        reference_logits=readout(eng.model,full_hidden + eng.adapter.alpha * cpu_delta)
        if device == "cpu":
            exact(reference_logits,old.run(eng.model,eng.tokens(tokens),p,s),"independent P56 hook")
        xr=delta(direct,reference_logits,CONF["fp32_adapter_abs"],"frozen P56 adapter")
        xx=dx=gg=ss=pp=0.
        # A second SSM history uses full-prefix fused features, isolating backbone rounding.
        step_ref=eng.adapter.initial(full_hidden)
        for i, token in enumerate(tokens[1:],1):
            cur,e=eng.step(cur,token)
            assert e==events[i]
            z=eng.adapter.dn(full_hidden[:,i:i+1])
            if i==1:
                _,step_ref=eng.adapter.core_sequence(eng.adapter.dn(full_hidden[:,:1]),step_ref)
            _,step_ref=eng.adapter.core_sequence(z,step_ref)
            if e.role in ("NODE","U","V","PERIOD","EOS") or i==len(tokens)-1:
                xx=max(xx,delta(cur.logits,output[:,i],B,"incremental logits"))
                pp=max(pp,delta(cur.logits.softmax(-1),output[:,i].softmax(-1),CONF["fp32_probability_abs"],"incremental probability"))
                dx=max(dx,delta(cur.last_retrieved,got[i],B,"retrieved historical vector"))
                ss=max(ss,delta(cur.ssm,step_ref,B,"adapter after distinct attention reduction"))
                expected=bank.clone()
                for j, m in enumerate(expected.metadata):
                    if m is not None and m.position > i:
                        expected.bank[j].zero_()
                        expected.metadata[j]=None
                        expected.version-=1
                gg=max(gg,memory_equal(cur.memory, expected, B))
                mask_eq(eng.tracker,cur.parser,cur.tokens,set())
        finale=delta(cur.ssm, full.ssm, B,"ssm final")
        try:
            eng.tracker.parse(tokens+[EOS]) if len(tokens)==WINDOW else None
        except ValueError:
            pass
        else:
            assert len(tokens)!=WINDOW
        values.append(dict(case=name,tokens=len(tokens),native_abs=xn,p56_logits_abs=xr,step_logits_abs=xx,
                           probability_abs=pp,memory_abs=gg,retrieved_abs=dx,ssm_abs=ss,ssm_final_abs=finale))
        print("architecture",name,values[-1],flush=True)
    touch(ledger,"full_vs_incremental",cases=values,full_512="SSM standalone; MatterGPT maximum is 415")


def cache_equal(a,b):
    assert (a.request,a.generation,a.tokens,a.eos,a.parser.phase,a.parser.n,a.parser.covered,
            a.parser.u,a.parser.v,a.parser.keys,a.parser.words,a.parser.coverage_bits)==(
            b.request,b.generation,b.tokens,b.eos,b.parser.phase,b.parser.n,b.parser.covered,
            b.parser.u,b.parser.v,b.parser.keys,b.parser.words,b.parser.coverage_bits)
    exact(a.logits,b.logits,"rollback logits")
    exact(a.ssm,b.ssm,"rollback SSM")
    exact(a.last_hidden,b.last_hidden,"rollback hidden")
    exact(a.last_retrieved,b.last_retrieved,"rollback retrieval")
    memory_equal(a.memory,b.memory,0.)
    for pa,pb in zip(a.cache,b.cache,strict=True):
        for x,y in zip(pa,pb,strict=True):
            exact(x,y,"rollback kv")


def denied(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError("Expected safe refusal")


def branch(eng, cases, ledger, device, tag):
    row=cases["closure"]
    seq=row["tokens"];p,s=conditions(row,device)
    _,events=eng.tracker.parse(seq)
    before=next(e.position for e in events if e.role=="NODE")
    after=next(e.position for e in events if e.role=="U")
    root,_,_=eng.prefill("root",seq[:before],p,s)
    first=eng.snapshot(root)
    alt=next(i for i in sorted(eng.tracker.allowed(root.parser,len(root.tokens)))
             if VOCAB[i] in eng.tracker.grammar.elements and i!=seq[before])
    A,ae=eng.step(eng.snapshot(root),seq[before]);B,be=eng.step(eng.snapshot(root),alt)
    assert ae.write == be.write == 0 and A.memory.metadata[0].element != B.memory.metadata[0].element
    assert A.memory.bank.data_ptr()!=B.memory.bank.data_ptr()
    assert A.ssm.data_ptr()!=B.ssm.data_ptr()
    assert A.cache[0][0].data_ptr()!=B.cache[0][0].data_ptr()
    assert root.memory.version==0
    denied(lambda: eng.step(root,EOS))
    denied(lambda: eng.step(A,BOS))
    second=eng.snapshot(A)
    nested=A
    for token in seq[before+1:after+1]:
        nested,_=eng.step(nested,token)
    assert nested.parser.phase=="second"
    denied(lambda: eng.step(nested,EOS))
    old=eng.restore(nested,second);cache_equal(old,A)
    eng.tracker.allowed(root.parser,len(root.tokens))
    restored=eng.restore(old,first);cache_equal(restored,root)
    again=A
    for token in seq[before+1:after+1]:
        again,_=eng.step(again,token)
    cache_equal(nested,again)
    picked=next((i for i, e in enumerate(events) if e.role=="PERIOD" and i>after),after+2)
    job,_,_=eng.prefill("root",seq[:picked+1],p,s)
    # EOS uses the original C2 acceptance, preserving frozen padding outside the model cache.
    almost,_,_=eng.prefill("eos",seq[:-1],p,s)
    ended,_=eng.step(almost,EOS)
    assert ended.eos and ended.parser.phase=="ended" and set(eng.tracker.allowed(ended.parser,len(ended.tokens)))=={EOS}
    denied(lambda: eng.step(ended,EOS))
    cross,_=eng.prefill("new",seq[:1],p,s)[:2];denied(lambda:eng.restore(cross, first))
    request,generation=eng.reset(ended)
    new,_,_=eng.prefill(request,[BOS],p+.5,s.roll(1,-1),generation)
    assert new.memory.version==0 and not any(new.memory.metadata) and not new.eos
    denied(lambda:eng.restore(new,eng.snapshot(ended)))
    # Mixed length, chemistry, condition and progress, as request-local scatter in a scheduler batch.
    other_row=cases["longest"]; tokens=other_row["tokens"]
    op,osy=conditions(other_row,device)
    start=next(e.position for e in eng.tracker.parse(tokens)[1] if e.role=="U")
    x,_,_=eng.prefill("other",tokens[:start],op,osy)
    grouped=eng.step_batch([root,x],[alt,tokens[start]])
    singles=(eng.step(root,alt)[0],eng.step(x,tokens[start])[0])
    batch_delta=[]
    for (group,event),single in zip(grouped,singles,strict=True):
        assert group.tokens==single.tokens and group.parser.words==single.parser.words
        batch_delta.append(delta(group.logits,single.logits,CONF["fp32_backbone_abs"],"ragged batch logits"))
        delta(group.last_retrieved,single.last_retrieved,CONF["fp32_backbone_abs"],"ragged retrieval")
        memory_equal(group.memory,single.memory,CONF["fp32_backbone_abs"])
        delta(group.ssm,single.ssm,CONF["fp32_backbone_abs"],"ragged recurrent state")
    changed,_,_=eng.prefill("other",tokens[:start],op+2,osy.roll(1,-1))
    second_batch=eng.step_batch([root,changed],[alt,tokens[start]])
    cache_equal(grouped[0][0],second_batch[0][0])
    assert not torch.equal(grouped[1][0].logits,second_batch[1][0].logits)
    denied(lambda:eng.step_batch([root,root],[alt,alt]))
    snapshot_dir=HERE/("data" if tag=="cpu" else "benchmarks")
    payload={}
    for name,cp in (("base",root),("branch_a",A),("branch_b",B),("nested",nested),("restored",restored),("ended",ended)):
        payload[name]=dict(tokens=list(cp.tokens),metadata=[asdict(m) if m is not None else None for m in cp.memory.metadata],
            memory=cp.memory.bank.cpu(),ssm=cp.ssm.cpu(),kv=[[a.cpu(),b.cpu()] for a,b in cp.cache],
            memory_version=cp.memory.version, validity=[m is not None for m in cp.memory.metadata],
            parser=dict(phase=cp.parser.phase,n=cp.parser.n,covered=sorted(cp.parser.covered),
                        header=cp.parser.header,u=cp.parser.u,v=cp.parser.v,keys=sorted(cp.parser.keys),
                        words=cp.parser.words,coverage_bits=cp.parser.coverage_bits,duplicates=cp.parser.duplicates),
            prop=cp.prop.cpu(),sym=cp.sym.cpu(),hidden=cp.last_hidden.cpu(),retrieved=cp.last_retrieved.cpu(),
            logits=cp.logits.cpu(),position=len(cp.tokens),eos=cp.eos,request=cp.request,generation=cp.generation)
    torch.save(payload,snapshot_dir/f"{tag}_branch_snapshots.pt")
    touch(ledger,"branch_rollback_batch_eos",forks=2,nested=2,bitwise=True,cross_request="refused",unmasked_illegal="refused",
          closed_terminal=True,batch_dispatch="masked batched Attention, request-local SSM and Node Memory",
          batch_logits_abs=max(batch_delta),unrelated_condition_bitwise=True,sampled_new_tokens=0)
    return root,alt,job


def causal(eng,cases,ledger,device,tag):
    row=cases["long_reference"]; seq=row["tokens"];p,s=conditions(row,device)
    _,events=eng.tracker.parse(seq)
    target=next(e.position for e in events if e.role=="U")
    fixed=seq[:target]
    candidates=sorted(eng.tracker.allowed(eng.tracker.parse(fixed)[0],len(fixed)))
    alternatives=[i for i in candidates if VOCAB[i].isdigit()][:2]
    assert len(alternatives)==2
    n=target+1
    x=[*fixed,alternatives[0]]
    y=[*fixed,alternatives[1]]
    a,ao,ea=eng.prefill("causal",x,p,s)
    b,bo,eb=eng.prefill("causal",y,p,s)
    exact(ao[:,:target],bo[:,:target],"future endpoint cannot change previous outputs")
    assert ea[:target]==eb[:target] and ea[-1].query!=eb[-1].query and ea[-1].role=="U"
    memory_equal(a.memory,b.memory,0.)
    z,zo,ez=eng.prefill("causal",fixed,p,s)
    delta(zo,ao[:,:target],CONF["fp32_backbone_abs"],"prefix vs full shape")
    assert ez[-1].query==-1 and not z.last_retrieved.any()
    invalid,eligible=z.memory.read([-1,eng.tracker.slots,99])
    assert not invalid.any() and not eligible.any()
    early,_,_=eng.prefill("early",[BOS],p,s)
    hole,hole_ok = early.memory.read([0,1])
    assert not hole.any() and not hole_ok.any()
    first=min(m.position for m in z.memory.metadata if m is not None)
    assert not z.memory.read([0],before=first)[1].any()
    slots=[i for i,v in enumerate(z.memory.metadata) if v is not None][:3]
    v1,_=z.memory.read(slots)
    denied(lambda: z.memory.write(slots[0], v1[0], first, "Si"))
    exact(z.memory.read(slots[::-1])[0],v1.flip(0),"batch read ordering")
    changed=NodeMemory(z.memory.bank,128,eng.tracker.slots)
    for i in slots:
        m=z.memory.metadata[i]
        changed.write(eng.tracker.slots-1-i,z.memory.bank[i],m.position,m.element)
    exact(changed.read([eng.tracker.slots-1-i for i in slots])[0],v1,"relabel address")
    z2,_,_=eng.prefill("causal",fixed,p,s);cache_equal(z,z2)
    log=HERE/("data" if tag=="cpu" else "benchmarks")
    torch.save(dict(prefix=fixed,A=x,B=y,events_a=[asdict(q) for q in ea],events_b=[asdict(q) for q in eb],
                    prefix_logits=zo.cpu(),full_a=ao.cpu(),full_b=bo.cpu(),ssm=z.ssm.cpu(),
                    bank=z.memory.bank.cpu(),later_selected=[ea[-1].query,eb[-1].query],
                    retrieved_a=a.last_retrieved.cpu(),retrieved_b=b.last_retrieved.cpu()),
               log/f"{tag}_causal_raw.pt")
    touch(ledger,"causal_prefix",tested_t=target,raw_scope="two injected test suffix endpoints, no sampling",
          query_before_target=-1,illegal_slot_zero=True,all_slots_relabelled=len(slots))


def main():
    assert socket.gethostname()=="compute-2"
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(1)
    torch.manual_seed(560042)
    tracker=GrammarTrack()
    ledger={}
    cases=coverage(tracker,ledger)
    eng=Engine(load_model(),Adapter("torch").eval(),tracker)
    eng.adapter.alpha.fill_(1.)
    baseline(eng,cases,ledger,"cpu")
    mathematical(eng,cases,ledger,"cpu")
    arch_equivalence(eng,cases,ledger,"cpu")
    branch(eng,cases,ledger,"cpu","cpu")
    causal(eng,cases,ledger,"cpu","cpu")
    assert not torch.cuda.is_initialized()
    save_json(HERE/"data/cpu_tests.json",dict(status="PASS",tests=ledger,parameters=parameter_counts(eng.model,eng.adapter),
                                           device="cpu",torch=torch.__version__,cuda_initialized=False))


if __name__=="__main__":
    with torch.inference_mode():
        main()
