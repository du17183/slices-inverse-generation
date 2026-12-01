"""P80 frozen identities, paired study groups, and artifact I/O."""
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
import math

import numpy as np

from common79 import OUT as P79, P78, P77, OLD, sha, dump, read

OUT=Path(__file__).resolve().parents[1]
GPU="GPU-REDACTED"
SETTINGS=read(P79/"configs/execution_lock.json")
GROUPS=(1,2,3)
STEPS=(0,250,500,1000,1500,2000)
METHODS={"1":"Full25","2":"LoRA25","3":"Full100"}
ARMS=tuple(f"{g}{k}" for g in GROUPS for k in METHODS)
BOOT_SEED=801410
BOOT=4000


def train_seed(arm):
    return 800+int(arm[0])


def method(arm):
    return METHODS[arm[1]]


def family(arm):
    return "A4" if method(arm)=="LoRA25" else "A2"


def training(arm):
    group=arm[0]
    key="D100" if method(arm)=="Full100" else f"D25_S{group}"
    rows=read(OUT/"manifests"/f"{key}_rows.json")
    order=np.load(OUT/"manifests"/f"S{group}_{'D100' if key=='D100' else 'D25'}_tape.npy",allow_pickle=False)
    assert order.shape==(2000,SETTINGS["batch"]) and order.min()>=0 and order.max()<len(rows)
    return rows,order


def getval():
    return read(OUT/"manifests/validation_rows.json")


def uid(*a):
    return int.from_bytes(sha256(("P80-20261127-v1:"+":".join(map(str,a))).encode()).digest()[:8],"big")


def permute(n,seed,shape):
    rng=np.random.default_rng(seed)
    count=math.prod(shape)
    return np.concatenate([rng.permutation(n) for _ in range(math.ceil(count/n))])[:count].reshape(shape).astype(np.int32)


def prepare():
    from shutil import copy2
    from data45 import START, START_SHA
    historical=read(P79/"manifests/data_budget.json")
    assert sha(START)==historical["source_sha256"]==START_SHA
    sealed={name.removeprefix("./"):digest for digest,name in (
        line.split(maxsplit=1) for line in (P79/"SHA256SUMS").read_text().splitlines())}
    files=["manifests/D100_rows.json","manifests/D25_rows.json","manifests/validation_rows.json",
           "src/lora79.py","src/train79.py","src/stats79.py","src/match79.py","configs/execution_lock.json",
           "reports/P79_final_decision.md","reports/P79_lora_capacity_analysis.md","logs/gpu_budget.json"]
    assert all(sha(P79/name)==sealed[name] for name in files)
    for name in ("D100_rows.json","validation_rows.json"):
        copy2(P79/"manifests"/name,OUT/"manifests"/name)
    rows=read(OUT/"manifests/D100_rows.json")
    assert len(rows)==1847 and len({r["cif_sha256"] for r in rows})==1847
    assert len({r["group"] for r in rows})==1847 and len(getval())==238
    assert not {r["group"] for r in rows}&{r["group"] for r in getval()}
    bins=defaultdict(list)
    for i,r in enumerate(rows):
        k=(r["system"],int(np.searchsorted(historical["energy_cutoffs"],r["energy"])),
            int(np.searchsorted(historical["length_cutoffs"],len(r["ids"]))),int(np.searchsorted([4,8],r["nodes"])))
        bins[k].append(i)
    sets={"P79":{r["group"] for r in read(P79/"manifests/D25_rows.json")}}
    summary={}
    for g in GROUPS:
        sample_seed=80025+g*100
        rng=np.random.default_rng(sample_seed)
        totals={k:len(v)//4 for k,v in bins.items()}
        ties={k:float(rng.random()) for k in bins}
        order=sorted(bins,key=lambda k:(-(len(bins[k])%4),ties[k],k))
        for k in order[:462-sum(totals.values())]:
            totals[k]+=1
        selected=[rows[i] for i in sorted(i for k,v in sorted(bins.items()) for i in rng.permutation(v)[:totals[k]])]
        sets[f"S{g}"]={r["group"] for r in selected}
        assert len(sets[f"S{g}"])==462 and sets[f"S{g}"]!=sets["P79"]
        dump(OUT/"manifests"/f"D25_S{g}_rows.json",selected)
        tape_seed=80100+g
        for k,n in (("D25",462),("D100",1847)):
            np.save(OUT/"manifests"/f"S{g}_{k}_tape.npy",permute(n,tape_seed,(2000,SETTINGS["batch"])),allow_pickle=False)
        summary[f"S{g}"]=dict(sample_seed=sample_seed,tape_seed=tape_seed,train_seed=800+g,structures=462,
             composition_count=len({r["composition"] for r in selected}),
             crystal_systems=Counter(r["system"] for r in selected),
             energy_quantiles=np.quantile([r["energy"] for r in selected],[0,.25,.5,.75,1]).tolist(),
             length_quantiles=np.quantile([len(r["ids"]) for r in selected],[0,.25,.5,.75,1]).tolist())
    from itertools import combinations
    overlaps={a+"-"+b:dict(n=len(sets[a]&sets[b]),of_462=len(sets[a]&sets[b])/462,
                        jaccard=len(sets[a]&sets[b])/len(sets[a]|sets[b]))
              for a,b in combinations(sets,2)}
    assert all(q["n"]<462 for q in overlaps.values())
    dump(OUT/"manifests/data_lock.json",dict(source_sha256=START_SHA,P79_inputs={f:sealed[f] for f in files},
         data=summary,overlap=overlaps,historical_cutoffs=dict(energy=historical["energy_cutoffs"],length=historical["length_cutoffs"],nodes=[4,8])))
    keys=("batch","lr","betas","weight_decay","clip","rank","alpha","adapter_dropout","conditions_trainable")
    dump(OUT/"configs/settings.json",dict(host="compute-2",device=0,uuid=GPU,total_gpu_s=14400,
         training={k:SETTINGS[k] for k in keys},targets=["attn.query","attn.key","attn.value","attn.proj","mlp.0","mlp.2"],
         times_tolerance=.05,n_dev=100,n_test=500,n_equal=100,boot=BOOT,boot_seed=BOOT_SEED))


if __name__=="__main__":
    prepare()
