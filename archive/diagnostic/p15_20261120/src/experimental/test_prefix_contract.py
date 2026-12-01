"""CPU fixtures for completion, prefix causality, edge aliasing and native sampler parity."""
import argparse
import json
import sys
from pathlib import Path

import torch

from constrained_sampler import sample
from prefix_state_machine import PrefixState,TokenSchema


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",type=Path,required=True)
    ap.add_argument("--split",type=Path,required=True)
    a=ap.parse_args()
    vocab={w:i for i,w in enumerate(json.loads(a.split.read_text())["vocab"])}
    schema=TokenSchema(vocab)
    st=PrefixState(schema)
    history="Na Cl 0 1 ooo 0 1 +oo 0 1 o+o 0 1 oo+".split()
    for n,w in enumerate(history):
        assert w in st.allowed(415-n),(st.phase,w)
        if n==5:
            assert "<" not in st.allowed(410)
        st.accept(w)
    assert st.periodic_rank==3 and "<" in st.allowed(2)
    st.accept("1");st.accept("0")
    allowed=st.allowed(12)
    assert "ooo" not in allowed and "-oo" not in allowed and "++o" in allowed
    assert len(st.edges)==4
    st.accept("++o")
    assert len(st.edges)==5
    sys.path.insert(0,str(a.source.resolve()))
    import model
    torch.set_num_threads(1)
    m=model.MatterGPT(model.MatterGPTConfig(len(vocab),16,num_props=2,sym_dim=7,n_layer=1,n_head=2,n_embd=32)).eval()
    p=torch.tensor([[-2.,1.],[-1.,2.]])
    s=torch.eye(7)[:2]
    x=torch.full((2,1),vocab[">"],dtype=torch.long)
    with torch.no_grad():
        torch.manual_seed(912)
        native=m.sample(x,16,temperature=.9,do_sample=True,top_k=50,top_p=.9,prop=p,sym=s)
        same, outcomes=sample(m,vocab,p,s,16,912,False,"float32")
        assert native.tolist()==same
    print("PASS grammar completion, no future edge, periodic rank, native M0 sampling parity")


if __name__=="__main__":
    main()
