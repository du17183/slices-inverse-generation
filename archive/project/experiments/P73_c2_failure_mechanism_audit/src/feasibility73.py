"""Exact length-to-EOS in the original C2 language, plus a native necessary bound."""

from constraints import normalized


def pairs_cost(uncovered):
    return 3 * ((uncovered + 1) // 2)


def continuation_cost(state):
    """Costs count sampled EOS and are exact for identifiable source-reachable C2 states."""
    phase = state.phase
    missing = state.n - len(state.covered)
    if phase == "header":
        distance = state.g.header_distance.get(state.header)
        return None if distance is None else distance + 5
    if phase == "atoms":
        return max(3, pairs_cost(missing)) + 1
    if phase == "edge":
        return pairs_cost(missing) + 1
    if phase == "second":
        missing -= int(state.u not in state.covered)
        return 2 + pairs_cost(max(0, missing - 1)) + 1
    if phase == "image":
        return 1 + pairs_cost(missing - len({state.u, state.v} - state.covered)) + 1
    if phase == "ended":
        return 0
    return None


def status(state, remaining):
    cost = continuation_cost(state)
    if cost is None or remaining < 0:
        return "UNKNOWN"
    return "FEASIBLE" if remaining >= cost else "INFEASIBLE"


def action_cost(state, word):
    """Minimum additional tokens after consuming a known C2-allowed candidate."""
    if word == "<":
        return 0
    phase = state.phase
    missing = state.n - len(state.covered)
    if phase == "header":
        if word in state.g.elements:
            return 4
        return state.g.header_distance[state.header + word] + 5
    if phase == "atoms" and word in state.g.elements:
        return pairs_cost(missing + 1) + 1
    if phase in ("atoms", "edge"):
        missing -= int(state.g.indices[word] not in state.covered)
        return 2 + pairs_cost(max(0, missing - 1)) + 1
    if phase == "second":
        missing -= len({state.u, state.g.indices[word]} - state.covered)
        return 1 + pairs_cost(missing) + 1
    if phase == "image":
        missing -= len({state.u, state.v} - state.covered)
        return pairs_cost(missing) + 1
    return None


def graph_parts(n, keys):
    parents = list(range(n))
    def find(i):
        while i != parents[i]:
            i = parents[i]
        return i
    for u, v, _ in keys:
        parents[find(u)] = find(v)
    components = len({find(i) for i in range(n)})
    return components, len(keys) - n + components


def max_added_edges(state, remaining):
    """Upper bound reserving EOS with pending edge slots handled exactly."""
    if state.phase in ("header", "unknown", "ended"):
        return None
    offset = {"atoms": 0, "edge": 0, "second": 1, "image": 2}[state.phase]
    return max(0, (remaining - 1 + offset) // 3)


def native_dead(state, remaining):
    """A reject witness only. The native checker has other necessary tests."""
    additions = max_added_edges(state, remaining)
    if additions is None:
        return None
    _, cycles = graph_parts(state.n, state.keys)
    return cycles + additions < 3


def next_step(state, masks, remaining):
    """Pick a minimal-length witness from actual allowed actions."""
    candidates = masks.allowed_ids(state, remaining)
    if not candidates:
        return None
    costs = ((action_cost(state, state.g.itos[i]), i) for i in candidates)
    return min((item for item in costs if item[0] is not None), default=(None, None))[1]


def shortest_witness(state, masks, remaining):
    for _ in range(remaining):
        token = next_step(state, masks, remaining)
        if token is None:
            return False
        word = state.g.itos[token]
        state.append(word)
        if word == "<":
            return True
        remaining -= 1
    return False


def classify_candidate(state, remaining, legal_ids, token):
    """Read-only candidate comparison. Call with a frozen Prefix and its legal mask."""
    if token not in legal_ids or remaining < 1:
        return "UNKNOWN"
    following = action_cost(state, state.g.itos[token])
    if following is None:
        return "UNKNOWN"
    return "FEASIBLE" if following <= remaining - 1 else "INFEASIBLE"
