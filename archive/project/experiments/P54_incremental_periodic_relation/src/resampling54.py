"""Archive the actual preregistered resampling distributions for the primary tests."""
import numpy as np

from common53 import dump,load
from prefix54 import OUT,STAGES
from probe54 import SEED
from report54 import holm

def main():
    arrays={}
    for stage in STAGES:
        data=load(OUT/f"stage_{stage}_results.json")
        crystal=data["crystal_delta"]
        groups=sorted(crystal)
        effects=np.asarray([crystal[g] for g in groups])
        rng=np.random.default_rng(SEED)
        draws=rng.choice(effects,size=(2000,len(effects)),replace=True).mean(1)
        null=(effects*rng.choice((-1,1),size=(5000,len(effects)))).mean(1)
        expected=data["B4_B3"]
        assert effects.mean()==expected["delta"]
        assert np.array_equal(np.quantile(draws,[.025,.975]),expected["ci"])
        assert (1+(abs(null)>=abs(effects.mean())).sum())/5001==expected["signflip_p"]
        arrays.update({f"s{stage}_crystals":np.asarray(groups),f"s{stage}_delta":effects,
                       f"s{stage}_bootstrap":draws,f"s{stage}_signflip":null})
    correction=holm({str(k):load(OUT/f"stage_{k}_results.json")["B4_B3"]["signflip_p"] for k in STAGES})
    assert correction==load(OUT/"decision.json")["primary_holm_p"]
    np.savez_compressed(OUT/"crystal_resampling_primary.npz",**arrays)
    dump(OUT/"crystal_resampling_metadata.json",dict(status="PASS",stages=STAGES,seed=SEED,bootstrap_draws=2000,
        permutations=5000,method="Within-stage resample/sign-flip paired crystal macro-AP effects; percentile, two-sided",holm_p=correction))

if __name__=="__main__":
    main()
