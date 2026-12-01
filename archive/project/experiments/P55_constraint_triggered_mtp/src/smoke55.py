"""Synthetic and archived-mask API tests on CPU."""
import numpy as np
import torch

from metrics55 import summary_logits
from io27 import VOCAB,EOS
from stat55 import compare,holm,ridge_free_cluster

def main():
    torch.set_num_threads(1)
    v=len(VOCAB)
    logits=np.zeros((4,v),np.float32)
    logits[0,10]=16
    logits[1,10]=16
    logits[2,10]=16
    logits[3,EOS]=16
    good=np.ones_like(logits,dtype=bool)
    good[1,10]=False
    good[2,:]=False
    good[3,EOS]=False
    rec,_=summary_logits(logits,good,np.array([10,10,10,EOS]),detail=True)
    assert rec["r"][0]==0 and rec["sample_tv"][0]==0
    assert rec["r"][1]>.99 and rec["sample_tv"][1]>.99
    assert rec["score_c2"][1]==0 and rec["p_blocked"][1]==1
    assert rec["r"][2]>.999999999 and np.isnan(rec["sample_tv"][2])
    assert rec["eos_sampler_c2"][3]==0 and rec["top1_blocked"].tolist()==[False,True,True,True]
    x=np.tile((0.,1.,2.),10)
    groups=np.repeat(np.arange(10),3)
    result=compare(x,x>1,x<=1,groups,4)[0]
    assert result["delta"]==1.5 and result["groups"]==10 and result["n_high"]==10
    assert holm({"a":.01,"b":.02,"c":.9})=={"a":.03,"b":.04,"c":.9}
    y=np.tile((0.,1.,2.),10)+np.repeat(np.arange(10),3)/10
    m=ridge_free_cluster(y,x[:,None],groups)
    assert abs(m["beta"]-1)<1e-10 and m["groups"]==10
    print("PASS mask/temperature/filter/empty, cluster comparison, cluster regression, Holm",flush=True)

if __name__=="__main__":
    main()
