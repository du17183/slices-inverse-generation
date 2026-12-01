"""Demonstrate the lookahead dependency in the original routing operators."""
import torch

from common91 import D,dump


def expert_choice(hidden,router,capacity):
    score=(hidden @ router.T).softmax(-1)
    # Each expert selects positions with the highest original token-to-expert scores.
    indices=score.T.topk(capacity,dim=-1).indices
    membership=torch.zeros_like(score.T,dtype=torch.bool)
    return membership.scatter_(-1,indices,True)


def soft_slots(hidden,router):
    logits=hidden @ router.T
    requested=logits.softmax(0).T @ hidden
    return logits.softmax(-1) @ torch.tanh(requested)


def main():
    hidden=torch.tensor([[1.,1.],[0.,1.],[-1.,1.]],requires_grad=True)
    altered=torch.tensor([[1.,1.],[4.,1.],[-1.,1.]])
    router=torch.tensor([[1.,0.],[-1.,0.]])
    expert=expert_choice(hidden,router,1)
    moved=expert_choice(altered,router,1)
    assert bool(expert[0,0]) and not bool(moved[0,0])
    shift=float((soft_slots(hidden,router)[0]-soft_slots(altered,router)[0]).abs().max())
    assert shift>.01
    soft_slots(hidden,router)[0].sum().backward()
    leak=float(hidden.grad[1:].norm())
    assert leak>0
    dump(D/"native_router_causality.json",dict(ExpertChoice=dict(status="BLOCKED FOR CAUSAL LM",
         invariant_prefix=[1.,1.],expert_assignment_before=expert.tolist(),after=moved.tolist(),
         result="Replacing a future token changes first token capacity membership"),
         SoftMoE=dict(status="BLOCKED FOR CAUSAL LM",prefix_delta=shift,future_input_gradient_norm=leak,
         result="Original slot summary uses the complete sequence"),device="cpu"))
    print("Native Expert Choice and SoftMoE counterexamples verified")

if __name__=="__main__":
    main()
