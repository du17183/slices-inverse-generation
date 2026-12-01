"""Build fixed request and equal-exposure training manifests before CUDA."""
from collections import Counter
from itertools import chain
from common104 import *
from equivalent_view_validator import TOKENS, BOS, EOS, text
from equivalence_sampler import *
import numpy as np

def ids(raw):
    return [BOS,*(TOKENS[k] for k in raw.split()),EOS]

def main():
    census=load(D/"leakage.json")
    assert not census["collisions"] and not any(census["exact_identity_cross_splits"].values())
    assert load(D/"baseline.json")["summary"]["n"]==238
    assert load(D/"canonical.json")["decision"]=="BLOCKED_OPTIONAL_ARM"
    views=load(D/"P104_valid_view_sets.json")
    rows20=load(asset(81,"manifests/D20000_rows.json"))
    vtrain=[]
    vp={}
    train_count=0
    for row in rows20:
        group=row["group"]
        options=tuple(dict.fromkeys((tuple(row["ids"]),*(tuple(ids(v)) for v in views.get(group,[])))))
        assert all(Counter(s)==Counter(options[0]) and len(s)==(len(row["ids"])-1)+1 for s in options)
        if len(options)>1:
            vp[group]=options
            train_count+=len(options)-1
        vtrain.append(dict(structure_id=group,length_including_eos=(len(row["ids"])-1),eligible_views=len(options),
                           view_sha256=[th(text(list(o))) for o in options],n_occurrences_per_full_epoch=1,
                           formation_energy=row["energy"],system=row["system"],split="train",allocation="BOTH_MLE_REVA"))
    assert train_count==1869 and len(vp)==1844
    emit(M/"P104_training_manifest.csv",vtrain)
    save(D/"P104_training_views_token_ids.json",vp)
    schedules={}
    for seed in SEEDS:
        order=epoch_order(seed,20000,0)
        assert sorted(order.tolist())==list(range(20000))
        w=np.array([(len(rows20[j]["ids"])-1) for j in order])
        v=0
        for ordinal,j in enumerate(order):
            row=rows20[j]
            o=view_for(row,vp,"REVA",seed,ordinal)
            assert len(o)==len(row["ids"]) and Counter(o)==Counter(row["ids"])
            v+=tuple(o)!=tuple(row["ids"])
        path=D/f"training_order_{seed}.npy"
        np.save(path,order.reshape((-1,BATCH)))
        schedules[str(seed)]=dict(tape_sha256=sha(path),main_tokens=int(w.sum()),structure_exposures=20000,
                                  reva_alternative_exposures=int(v),updates=625,each_group_once=True)
    old_ids=set()
    old_rng=set()
    seed_aliases=set()
    scanned=[]
    for stagepath in sorted(EXP.glob("P*_*")):
        match=re.match(r"P(\d+)_",stagepath.name)
        if not match or int(match[1])>=104:
            continue
        for f in chain(stagepath.glob("manifests/*request*.json"),stagepath.glob("runs/*/manifests/*request*.json"),
                       stagepath.glob("manifests/rosters.json"),stagepath.glob("configs/protocol.json")):
            scanned.append(str(f))
            try:
                z=load(f)
            except (ValueError,UnicodeDecodeError):
                continue
            def inspect(obj):
                if isinstance(obj,dict):
                    if isinstance(obj.get("request_id"),str): old_ids.add(obj["request_id"])
                    if type(obj.get("rng")) is int: old_rng.add(obj["rng"])
                    if type(obj.get("training_seed")) is int: seed_aliases.add(obj["training_seed"])
                    for q in obj.values(): inspect(q)
                elif isinstance(obj,list):
                    for q in obj: inspect(q)
            inspect(z)
    assert not set(SEEDS)&seed_aliases
    systems=("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")
    manifest=[]
    plan={}
    used=set()
    for si,seed in enumerate(SEEDS):
        packets=[]
        for bid in range(15):
            rng=seed_for("formal-generation",seed,bid) % (2**31-1)
            assert rng not in old_rng and rng not in used
            used.add(rng)
            sys=systems[(bid+si)%7]
            for j in range(20):
                i=20*bid+j
                rid=f"P104-{seed}-formal-{i:04d}"
                assert rid not in old_ids
                request=dict(request_id=rid,candidate_id=i,batch_id=bid,rng=rng,target_system=sys,
                             crystal_group=f"P104-{seed}-{bid:03d}",condition={"formation_energy_per_atom":-1.0})
                packets.append(request)
                for arm in ("MLE","REVA"):
                    manifest.append(dict(training_seed=seed,arm=arm,sample_id=f"P104:{seed}:{arm}:{i:04d}",
                                    decode="C2",temperature=.9,top_k=50,top_p=.9,max_tokens=415,**request))
        plan[str(seed)]=dict(formal=packets)
    emit(M/"P104_generation_manifest.csv",manifest)
    save(M/"rosters.json",plan)
    save(M/"training_contract.json", dict(
         seeds=SEEDS,batch_size=BATCH,schedules=schedules,planned_max_updates_per_arm=625,
         early_saves=[0,250,500,625],source=load(asset(63,"manifests/input_lock.json"))["initial"],
         arms=["MLE","REVA"],validation_checkpoint_rule="minimum canonical validation nll, ties earliest",
         dataset_asset_sha256=sha(asset(81,"manifests/D20000_rows.json")), treatment_views=1869,
         matching="same row order each seed, identical per-row token count, with replacement across epochs only",
         normalization="physically valid token mean with ignore_index=-100, same as P82/P93",
         GPU_authorization=dict(host="compute-2",allowed_physical_cards=[0,6],shared=True,total_GPU_seconds=7200,
                                budgets_GPU_seconds={"smoke":360,"training":4680,"sampling":1440,"reserve":720})))
    save(D/"request_collision_audit.json",dict(scanned=sorted(scanned),historical_requests=len(old_ids),
         historical_block_rng=len(old_rng),new_blocks=len(used),new_requests=900,new_arm_requests=1800,
         collision_flags=[]))
    print(schedules,flush=True)

if __name__=="__main__":
    main()
