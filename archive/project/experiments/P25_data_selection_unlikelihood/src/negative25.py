"""Certificate-based negative labels. Ambiguous validity is kept unlabelled."""
from collections import Counter
import re

import torch

from constraints import State

BOS, EOS = ">", "<"
IMAGE = re.compile(r"[+o-]{3}\Z")
DIGITS = re.compile(r"(0|[1-9][0-9]*)\Z")


def endpoint(word):
    return int(word) if DIGITS.fullmatch(word) else None


def state_reason(state, word):
    role=state.phase
    if role in ("header","ended","unknown"):
        return None
    if word==EOS:
        return "premature_eos" if role!="edge" or len(state.covered)!=state.n else None
    if role in ("atoms","edge","second"):
        if role=="atoms" and word in state.g.elements:
            return None
        i=state.g.indices.get(word)
        if i is None:
            return "endpoint_token_type"
        return "endpoint_out_of_range" if i>=state.n else None
    if role=="image" and word not in state.g.labels:
        return "translation_token_type"
    return None


def independent_reason(prefix, word, elements):
    """Independent partial triad parser, with no dependence on State or C2."""
    start=next((i for i,v in enumerate(prefix) if v in elements),None)
    if start is None:
        return None
    border=next((i for i in range(start,len(prefix)) if prefix[i] not in elements),len(prefix))
    n=border-start
    body=prefix[border:]
    if word==EOS:
        covered={endpoint(v) for j,v in enumerate(body) if j%3!=2}
        return "premature_eos" if not body or len(body)%3 or len(covered)!=n else None
    if not body and word in elements:
        return None
    if len(body)%3==2:
        return None if IMAGE.fullmatch(word) else "translation_token_type"
    i=endpoint(word)
    if i is None:
        return "endpoint_token_type"
    return "endpoint_out_of_range" if i>=n else None


def certified(grammar, state, prefix, word):
    primary=state_reason(state,word)
    if state.phase not in ("header","ended","unknown"):
        secondary=independent_reason(prefix,word,grammar.elements)
        if secondary!=primary:
            raise AssertionError((state.phase,word,primary,secondary,list(prefix)))
    return primary


def negative_mass(logits, target_ids, mask):
    """Stable -log(1-p) on marked targets, with the official token-level floor."""
    logp=torch.log_softmax(logits.float(),dim=-1).gather(-1,target_ids.unsqueeze(-1)).squeeze(-1)
    # expm1 preserves the 1-p calculation in the neighbourhood of logp=0.
    penalty=-torch.log((-torch.expm1(logp)).clamp_min(1e-5))
    return (penalty*mask).sum()


def scan_gold(grammar, truth, top, probability, spot_rng, cap):
    state=State(grammar)
    prefix=[]
    labelled=[]
    top_counts=Counter()
    for position,(tr,candidates,ps) in enumerate(zip(truth,top,probability,strict=True)):
        gold=grammar.itos[int(tr)]
        if state.phase=="unknown":
            raise AssertionError((position,prefix,gold))
        if state.phase=="header" and gold not in grammar.elements and gold not in grammar.header_children[state.header]:
            raise AssertionError(("unrecognized frozen header", prefix,gold))
        reason=certified(grammar,state,prefix,gold)
        if reason is not None:
            raise AssertionError(("false positive",position,gold,reason,prefix))
        winner=None
        for index,score in zip(candidates,ps,strict=True):
            word=grammar.itos[int(index)]
            why=certified(grammar,state,prefix,word)
            if why:
                top_counts[why]+=1
                if winner is None:
                    winner=(int(index),float(score),why)
        if winner is not None:
            high,score,why=winner
            candidates=[
                int(i) for i,word in grammar.itos.items() if i!=high and state_reason(state,word)]
            if candidates:
                other=int(spot_rng.choice(candidates))
                other_reason=certified(grammar,state,prefix,grammar.itos[other])
                assert other_reason is not None
                labelled.append(dict(pos=position,high=high,high_probability=score,reason=why,
                                     random=other,random_reason=other_reason))
        state.append(gold)
        prefix.append(gold)
    return sorted(sorted(labelled,key=lambda a:(-a["high_probability"],a["pos"]))[:cap],
                  key=lambda a:a["pos"]),top_counts


def sequence_label(grammar, body, given):
    state=State(grammar)
    prefix=[]
    for i,token in enumerate(body):
        word=grammar.itos[int(token)]
        why=certified(grammar,state,prefix,word)
        if why:
            # The first unsupported token may only be marked in the generated suffix.
            if i<given:
                raise AssertionError(("bad real prefix",i,word,why))
            return dict(pos=i,reason=why,token=int(token))
        old=state.phase
        state.append(word)
        prefix.append(word)
        if state.phase=="unknown":
            # The source does not certify phase transitions in header, retain outcome only.
            return None
        if state.phase=="ended":
            break
    return None
