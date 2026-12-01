"""Equal-budget autoregression with an optional causal mask before native top-k/top-p."""
import torch

from prefix_state_machine import PrefixState,TokenSchema


def filter_logits(logits,top_k=50,top_p=.9):
    if top_k>0:
        top_k=min(top_k,logits.size(-1))
        logits[logits < torch.topk(logits,top_k)[0][...,-1,None]]=-float("inf")
    if top_p>0:
        sorted_logits,indices=torch.sort(logits,descending=True)
        above=torch.cumsum(torch.softmax(sorted_logits,dim=-1),dim=-1)>top_p
        above[...,1:]=above[...,:-1].clone()
        above[...,0]=0
        logits[above.scatter(dim=1,index=indices,src=above)]=-float("inf")
    return logits


@torch.no_grad()
def sample(model,vocab,conditions,systems,steps,seed,constrained=False,dtype="bfloat16"):
    torch.manual_seed(seed)
    device=conditions.device
    names={v:k for k,v in vocab.items()}
    x=torch.full((len(conditions),1),vocab[">"],device=device,dtype=torch.long)
    schema=TokenSchema(vocab) if constrained else None
    states=[PrefixState(schema) for _ in conditions] if schema else []
    eos=vocab["<"]
    with torch.autocast(device.type,dtype=torch.bfloat16,enabled=dtype=="bfloat16"):
        for step in range(steps):
            prefix=x if x.shape[1]<=model.block_size else x[:,-model.block_size:]
            logits=model(prefix,targets=None,prop=conditions,sym=systems)[0][:,-1,:]/.9
            if constrained:
                mask=torch.zeros((len(states),len(vocab)),dtype=torch.bool)
                for i,st in enumerate(states):
                    allowed=st.allowed(steps-step)
                    if not allowed:
                        if st.phase!="dead":
                            st.phase="dead"
                        allowed={"<"}
                    mask[i,[vocab[k] for k in allowed]]=True
                logits=logits.masked_fill(~mask.to(device),-torch.inf)
            y=torch.multinomial(torch.softmax(filter_logits(logits),dim=-1),1)
            if constrained:
                for st,word in zip(states,y.flatten().tolist(),strict=True):
                    st.accept(names[word])
            x=torch.cat((x,y),dim=1)
    ids=x[:,1:].tolist()
    outcomes=[s.result() for s in states] if constrained else ["NATIVE_FIXED_WINDOW"]*len(ids)
    return ids,outcomes
