"""CPU-only replay of saved C2 tokens and scores. No model is instantiated."""
import hashlib
from collections import Counter, defaultdict

import numpy as np
from benchmark import p16
from mask30 import Masks, Prefix
from request_state_manager import stream

from core114 import *


class Replay:
    def __init__(self, vocab):
        self.vocab=vocab
        self.grammar=p16.p15.Grammar(vocab)
        self.mask=Masks(self.grammar)
        self.indices={vocab[str(n)]: n for n in range(20)}
        self.eos=vocab["<"]

    def states(self, ids):
        state=Prefix(self.grammar)
        for i, tok in enumerate(ids):
            legal=self.mask.allowed_ids(state,415-i)
            yield i,tok,state,legal
            if tok not in legal:
                return
            state.append(self.grammar.itos[tok])
            if tok==self.eos:
                return

    def request(self,r):
        n=r["logical_tokens"]
        tokens=r["token_ids"]
        assert len(r["prompt"])<n<=415 and tokens[:len(r["prompt"])]==r["prompt"]
        assert all(type(t) is int and 0<=t<len(self.vocab) for t in tokens)
        end=r["terminal"]
        violations=endpoint_n=endpoint_bad=natural=eos_invalid=sentinel=0
        covered=False
        nodes=None
        positions=0
        for i,t,p,support in self.states(tokens[:n]):
            positions += 1
            if i==len(r["prompt"]):
                assert p.phase=="second" and p.coverage_bits==0
            if t in self.indices and p.phase in ("atoms","edge","second") and i>=len(r["prompt"]):
                endpoint_n += 1
                endpoint_bad += self.indices[t]>=p.n or t not in support
            complete=p.phase=="edge" and p.coverage_bits.bit_count()==p.n and p.n>0
            if t==self.eos:
                if end=="C2_TERMINATED" and not support and i==n-1:
                    sentinel+=1
                elif end=="EOS_FINISHED" and t in support and complete and i==n-1:
                    natural+=1
                    covered=True
                else:
                    eos_invalid+=1
                assert r["first_eos"]==i and all(z==self.eos for z in tokens[i:])
                nodes=p.n
            elif t not in support:
                violations+=1
            elif i==n-1:
                nodes=p.n
                if p.phase=="image" and self.grammar.itos[t] in self.grammar.labels:
                    covered=(((1<<p.u)|(1<<p.v)|p.coverage_bits).bit_count()==p.n)
        assert positions==n and (end=="EOS_FINISHED")==bool(natural) and (end=="C2_TERMINATED")==bool(sentinel)
        assert end in ("EOS_FINISHED","C2_TERMINATED","TOKEN_LIMIT")
        assert end!="TOKEN_LIMIT" or (n==415 and r["first_eos"] is None)
        return dict(record_id=r["record_id"],target=r["target_id"],seed=r["training_seed"],model=r["method"],
                    draw=r["draw_index"],terminal=end, natural_eos=natural, complete_prefix=int(covered),
                    eos_invalid=eos_invalid,empty_support=sentinel,endpoint_n=endpoint_n,endpoint_bad=endpoint_bad,
                    illegal_tokens=violations,nodes=nodes,generated_tokens=n-len(r["prompt"]))

    def teacher_row(self,meta,h1,h2,seed,arm):
        tokens=meta["reference_t1"]
        assert len(tokens)==meta["token_count"]==len(h1) and tokens[-1]==self.eos
        assert np.isfinite(h1).all() and h1.shape[1]==len(self.vocab)
        assert np.array_equal(h1.argmax(1),meta["t1_top1"])
        if h2 is not None:
            assert h2.shape==h1.shape and np.isfinite(h2).all()
            assert np.array_equal(h2[:-1].argmax(1),meta["t2_top1"])
        support=[]
        for i,t,state,legal in self.states(tokens):
            assert t in legal, (meta["target_id"],i,t)
            support.append(legal)
        assert len(support)==len(tokens)
        endpos=set(meta["endpoint_positions"])
        assert endpos and all(tokens[j] in self.indices for j in endpos)
        totals=Counter()
        for i,(t,valid) in enumerate(zip(tokens,support,strict=True)):
            unrestricted=meta["t1_top1"][i]
            restricted=max(valid,key=lambda j:(h1[i,j],-j))
            totals["h1_n"]+=1
            totals["h1_raw_correct"]+=unrestricted==t
            totals["h1_masked_correct"]+=restricted==t
            totals["h1_outside_c2"]+=unrestricted not in valid
            if i in endpos:
                totals["endpoints"]+=1
                totals["endpoint_raw_correct"]+=unrestricted==t
                totals["endpoint_masked_correct"]+=restricted==t
            if t==self.eos:
                totals["eos_positive_n"]+=1
                totals["eos_raw_true_positive"]+=unrestricted==self.eos
                totals["eos_masked_true_positive"]+=restricted==self.eos
            elif self.eos in valid:
                totals["eos_eligible_continue_n"]+=1
                totals["eos_raw_true_negative"]+=unrestricted!=self.eos
                totals["eos_masked_true_negative"]+=restricted!=self.eos
            else:
                totals["eos_forbidden_continue_n"]+=1
                totals["eos_raw_forbidden_false_positive"]+=unrestricted==self.eos
            if h2 is not None and i+1<len(tokens):
                actual=tokens[i+1]
                top=meta["t2_top1"][i]
                totals["h2_n"]+=1
                totals["h2_raw_correct"]+=top==actual
                totals["h2_outside_after_true_intervening"]+=top not in support[i+1]
        if h2 is not None:
            assert totals["h2_n"]==len(tokens)-1
        return dict(model=arm,seed=seed,target=meta["target_id"],**totals)


def main():
    lock=locked()
    assert read(MANIFESTS/"source_identities.json")["status"]=="PASS"
    policy=(P108/lock["config"]["files"]["vocabulary"]).resolve()
    rp=Replay(read(policy))
    raw=read(TEST/"generated.json")
    endpoint={r["row_id"]:r for r in read(TEST/"evaluation/work/endpoint_records.json")}
    target={r["target_id"]:r for r in read(P113/"manifests/test_targets.json")}
    assert len(target)==104 and len({r["composition"] for r in target.values()})==104
    assert len(raw)==len(endpoint)==9984
    rng={}
    bin_count=defaultdict(set)
    out=[]
    for r in raw:
        t=target[r["target_id"]]
        key=(r["training_seed"],r["target_id"],r["draw_index"])
        assert r["method"]==r["policy"] and r["training_seed"]==r["sampling_seed"]
        assert (r["prompt"],r["prompt_sha256"],r["condition"],r["reference_gap"],r["target_system"],
                r["atom_symbols"],r["composition"],r["reconstruction_seed"])==(
                t["prompt"],t["prompt_sha256"],{"formation_energy_per_atom":t["target"]},t["reference_gap"],t["system"],
                t["atom_symbols"],t["composition"],t["reconstruction_seed"])
        if key not in rng:
            rng[key]=(r["rng_stream_id"],r["rng"],hashlib.sha256(stream(r).astype("<f8").tobytes()).hexdigest())
        assert rng[key]==(r["request_id"],r["rng"],r["tape_sha256"])
        assert r["method"] not in bin_count[key]
        bin_count[key].add(r["method"])
        v=endpoint[r["record_id"]]
        assert all(v[k]==r[k] for k in ("token_ids","rng","tape_sha256","condition"))
        assert v["terminal"]==("NATURAL_EOS" if r["terminal"]=="EOS_FINISHED" else r["terminal"])
        computed=rp.request(r)
        geom=v["geometry"]
        out.append(computed | dict(request_id=r["request_id"],tape_sha256=r["tape_sha256"],
            cif=geom["cif"],cif_sha=geom["cif_sha256"],native_graph=geom["native_valid"] is True,
            parsed=geom["parsed"],reconstruction_status=geom["status"],structure_sha256=geom["structure_sha256"]))
    assert len(rng)==2496 and len({r[2] for r in rng.values()})==2496
    assert all(v==set(ARMS) for v in bin_count.values())
    assert len(out)==len({r["record_id"] for r in out})
    assert not any(r["illegal_tokens"] or r["endpoint_bad"] or r["eos_invalid"] for r in out)
    emit(OUT/"candidate_c2_replay_and_cif_index.csv",out)

    train=read(EXPERIMENTS/"P81_supervised_data_scaling/manifests/D20000_rows.json")
    off=[]
    for r in train:
        ids=r["ids"][1:]
        seen=0
        for i,t,p,legal in rp.states(ids):
            seen += 1
            if t not in legal:
                off.append(dict(group=r["group"],location=i,phase=p.phase,illegal_label=rp.grammar.itos[t]))
                break
        else:
            assert seen==len(ids)
    if off:
        emit(OUT/"training_c2_exceptions.csv",off)

    teacher=[]
    for s in SEEDS:
        for arm in ARMS:
            p=TEST/f"{s}_{arm}_teacher"
            rows_=read(p.with_suffix(".json"))
            assert len(rows_)==104 and {r["target_id"] for r in rows_}==set(target)
            with np.load(p.with_suffix(".npz"),allow_pickle=False) as z:
                offsets=z["offsets"]
                h1=z["t1"]
                h2=z["t2"] if "t2" in z else None
            for r,a,b in zip(rows_,offsets[:-1],offsets[1:],strict=True):
                st=" ".join(rp.grammar.itos[t] for t in r["reference_t1"][:-1])
                assert text_sha(st)==target[r["target_id"]]["reference_slices_sha256"]
                teacher.append(rp.teacher_row(r,h1[a:b],h2[a:b] if h2 is not None else None,s,arm))
    assert len(teacher)==1248
    emit(OUT/"teacher_c2_replay_diagnostic.csv",teacher)
    save(MANIFESTS/"replay_verification.json",dict(status="PASS",candidate_requests=9984,paired_tapes=2496,
          unique_targets=104,teacher_cases=len(teacher),training_distinct_examples=len(train),
          training_not_replayed_under_c2=len(off),
          raw_terminals=dict(Counter(r["terminal"] for r in out)),
          training_seed_roles="Three P93 snapshots per method; C2 seed paired within target x draw.",
          additional_model_forwards=0))
    print("Replayed", len(out), "requests and",len(teacher),"teacher cases. Training C2 exceptions",len(off),flush=True)


if __name__=="__main__":
    main()
