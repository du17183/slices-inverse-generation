"""Padded-KV admission in a bounded window, with optional C2 closure information."""
from continuous_batching import fifo_key
from request_state_manager import WINDOW

MAX_AGE = 3
CLOSURE_WEIGHT = .5
EOS_BONUS = 4
BUCKET = 16

def choose(running, count, iteration, use_c2=True):
    if len(running)<=count:
        return sorted(running,key=fifo_key)
    fifo=sorted(running,key=fifo_key)
    required=[r for r in fifo if iteration-fifo_key(r)[0]>=MAX_AGE][:count]
    required_ids={r.identity for r in required}
    pending=[r for r in fifo if r.identity not in required_ids]
    budget=count-len(required)
    if not budget:
        return required

    def state_score(r):
        if not use_c2:
            return 0.
        needed,eos_ready,phase=r.closure()
        # Small slack increases urgency. Already-eligible EOS frees a slot stochastically.
        slack=max(0,WINDOW-r.position-needed)
        return BUCKET/(BUCKET+slack)+(EOS_BONUS/BUCKET if eos_ready else 0.)

    utility={r.identity:state_score(r) for r in pending}
    candidates=sorted({r.position//BUCKET for r in pending})
    plans=[]
    for g in candidates:
        midpoint=g*BUCKET+BUCKET/2
        ranked=sorted(pending,key=lambda r:(abs(r.position-midpoint)/BUCKET-CLOSURE_WEIGHT*utility[r.identity],fifo_key(r)))
        group=required+ranked[:budget]
        maxpos=max(r.position for r in group)
        padding=sum(maxpos-r.position for r in group)
        score=padding/(BUCKET*count)-CLOSURE_WEIGHT*sum(utility.get(r.identity,0.) for r in group)/count
        plans.append((score,g,group))
    return min(plans,key=lambda a:a[:2])[2]

