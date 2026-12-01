"""Logit-mask inputs for a CPU replay. Shared EOS never depends on an ablation."""
from reachability import certificate

ARMS = {"A0": (), "A1": ("m1",), "A2": ("full",), "A3": ("m1","full"),
        "syntax": ("syntax",), "node": ("node",), "edge": ("edge",)}


def rejects_candidate(parser, token, arm):
    if token=="<":
        return None
    for mode in ARMS[arm]:
        reason=certificate(parser,token,mode)
        if reason:
            return reason
    return None


def masks(parser, arm, *, check_eos=True):
    candidates = parser.content_candidates()
    if not ARMS[arm]:
        allowed = candidates
    else:
        elements = parser.grammar.elements & candidates if parser.state.phase in ("header","atoms") else set()
        allowed = {token for token in candidates-elements if not rejects_candidate(parser,token,arm)}
        if elements and not rejects_candidate(parser,next(iter(elements)),arm):
            allowed.update(elements)
    if check_eos and parser.state.remaining>0 and parser.can_finish():
        allowed.add("<")
    return allowed
