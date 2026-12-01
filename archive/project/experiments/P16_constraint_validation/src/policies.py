"""P16 ablations reuse the frozen P15 prefix state and complete policies."""
from constraints import State

P15_ARMS = {"C1": 1, "C2": 2, "C3": 3}


def capped(state):
    return state.phase == "atoms" and state.n >= len(state.g.indices)


def allowed(state: State, remaining, arm):
    if arm in P15_ARMS:
        return state.allowed(remaining, P15_ARMS[arm])
    if arm == "C0":
        return None
    if arm == "N1":
        return state.g.stoi.keys() - state.g.elements if capped(state) else None
    if arm != "N2":
        raise ValueError(arm)
    if state.phase == "ended":
        return {"<"}
    if state.phase == "unknown":
        return None

    # Penalize budget-exhausting recognized moves. An unrecognized move stays
    # available, so grammar membership is not a hard generation constraint.
    possible = state.allowed(415, 2)
    feasible = state.allowed(remaining, 2)
    forbidden = possible - feasible
    if capped(state):
        forbidden.update(state.g.elements)
    if "<" not in feasible:
        forbidden.add("<")
    return state.g.stoi.keys() - forbidden if forbidden else None
