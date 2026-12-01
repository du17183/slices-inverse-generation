"""Check last absolute positions and unequal right padding with the real checkpoint."""
from pathlib import Path
import torch
from cache33 import BlockCache
from gate33 import conditions
from io33 import DATA,D,BOS,STOI,EOS,dump
from model24 import load_m1

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    model,_=load_m1("eform",D["checkpoint_seed"])
    model.eval()
    p,s=conditions([dict(condition={"formation_energy_per_atom":-1},target_system="cubic")]*2,"cpu")
    ids=[BOS,STOI["Si"],*[STOI[x] for x in ("0","0","+oo")]*138][:415]
    c=BlockCache(model,p,s)
    base=model(torch.tensor([ids]),prop=p[:1],sym=s[:1])[0][0]
    # Inactive second row freezes at cache index 2 while the first reaches 416.
    diffs=[]
    for i in range(0,len(ids),8):
        chunk=ids[i:i+8]
        raw=c.verify([chunk,[BOS] if i==0 else []])
        diffs.append(float((raw[0,:len(chunk)]-base[i:i+len(chunk)]).abs().max()))
        c.settle([len(chunk),int(i==0)])
    assert c.next==[416,2]
    assert max(diffs)<=D["max_logits_error"]
    raw=c.verify([[],[STOI["Si"],STOI["0"]]])
    assert torch.isfinite(raw).all()
    c.settle([0,2])
    assert c.next==[416,4]
    dump(DATA/"cache_horizon_boundary.json",dict(passed=True,width=415,
             max_logits_error=max(diffs),row_positions=c.next,other_request_beyond_retired_row=True))
    print("Full-window KV parity and retired row PASS")
if __name__=="__main__":
    main()
