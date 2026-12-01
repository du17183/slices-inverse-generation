"""Post-training CPU parity at the full 415-token context on real 2M snapshots."""
import torch

from architecture85 import ARCHES,build,cache_for
from data45 import STOI,START_SHA
from core85 import OUT,SEED,dump,read
from validation85 import data

def main():
    torch.set_num_threads(2)
    x,_,p,s=data("cpu")
    gen=torch.Generator().manual_seed(859015)
    x=torch.cat((x[:1],torch.randint(len(STOI),(1,394),generator=gen)),dim=1)
    answers={}
    with torch.inference_mode():
        for name in ARCHES:
            weight=OUT/"training"/name/"tokens.pt"
            obj=torch.load(weight,weights_only=True,map_location="cpu")
            assert obj["source_sha256"]==START_SHA and obj["arm"]==name and obj["seed"]==SEED
            assert obj["statistics"]["totals"]["tokens"]==2_000_000
            m=build(name).eval()
            m.load_state_dict(obj["model"],strict=True)
            z=m.base(x,prop=p[:1],sym=s[:1])[0]
            cache=cache_for(m.base)
            watch={}
            largest=0.
            for k in range(1,x.shape[1]+1):
                y=cache(x[:,:k],p[:1],s[:1])[0]
                delta=float((y[:,0]-z[:,k-1]).abs().max())
                largest=max(largest,delta)
                if k in (1,64,255,415):
                    watch[k]=delta
            assert largest<=1e-4,(name,largest)
            answers[name]=dict(max_abs=largest,selected_positions=watch,context=x.shape[1],tokens=2_000_000)
            dump(OUT/"manifests/long_context_replay.json",answers)
            print(name,largest,flush=True)

if __name__=="__main__":
    main()
