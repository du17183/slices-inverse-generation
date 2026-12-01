"""Safe lower bounds evaluated without mutating the current parser state."""
from functools import lru_cache

from prefix_state import edge_key


def native_pattern_relaxation(patterns):
    active = [p for p in range(8) if patterns & (1 << p)]
    return (all(any(p & bit for p in active) for bit in (1,2,4))
            and any(bool(p & 1) != bool(p & 2) for p in active)
            and any(bool(p & 3) != bool(p & 4) for p in active))


@lru_cache(maxsize=8)
def pattern_distances(available):
    """Exact shortest path in a relaxed eight-pattern set lattice."""
    distance = [256]*256
    for mask in range(255,-1,-1):
        if native_pattern_relaxation(mask):
            distance[mask]=0
        else:
            next_masks=(mask | (1<<p) for p in available if not (mask & (1<<p)))
            distance[mask]=min((distance[m]+1 for m in next_masks),default=256)
    return tuple(distance)


def pair_open(state, grammar, u, v):
    # With the old 27-vector table distinct directed vectors are distinct
    # physical edges for u != v. Self loops are grouped with their inverse.
    pair=(min(u,v),max(u,v))
    cap=grammar.self_capacity if u==v else len(grammar.labels)
    if state.pair_counts.get(pair,0)<cap:
        return True
    return any(edge_key(u,v,t) not in state.keys for t in grammar.labels.values())


def completion_record(phase, header, grammar):
    """Tokens required before reaching an edge boundary capable of EOS."""
    if phase=="header":
        return grammar.header_distance[header]+4
    return {"atoms":3,"edge":0,"second":2,"label":1}[phase]


def certificate(parser, token, mode):
    """Return a necessary-condition failure, or None (which can mean unknown).

    The caller applies shared grammar and EOS first. Mode names are ablations.
    When token already fixes a voltage, the next-edge state is computed without
    mutating the graph. Partial endpoints use an optimistic edge bound.
    """
    s,g=parser.state,parser.grammar
    q=s.phase
    r=s.remaining-1
    n=len(s.nodes)
    uncovered=n-len(s.covered)
    b=s.cycles
    pats=s.patterns
    header=s.header
    adding_node= q in ("header","atoms") and token in g.elements
    if adding_node:
        q="atoms"
        n+=1
        uncovered+=1
    elif q=="header":
        header += (token,)
    elif q in ("atoms","edge"):
        q="second"
        u=g.indices[token]
    elif q=="second":
        q="label"
        u,v=s.u,g.indices[token]
    elif q=="label":
        u,v=s.u,s.v
        uncovered-=int(u not in s.covered)+int(v!=u and v not in s.covered)
        b+=int(s.find(u)==s.find(v))
        pats |= 1 << g.pattern[token]
        q="edge"
    if mode in ("syntax","full") and r < completion_record(q,header,g):
        return "SYNTAX_FIELDS"
    if mode in ("node","full") and n > g.first_missing_index:
        return "INDEX_COVERAGE"
    if mode in ("edge","full"):
        if q=="second" and not any(pair_open(s,g,u,j) for j in range(min(n,g.first_missing_index))):
            return "ALL_SECOND_ENDPOINTS_EXHAUSTED"
        if q=="label" and not pair_open(s,g,u,v):
            return "ALL_PHYSICAL_LABELS_EXHAUSTED"
    if mode=="m1":
        if q in ("header","label"):
            return None
        m=(r+1)//3 if q=="second" else r//3
        if (uncovered+1)//2 > m:
            return "M1_COVERAGE"
        return None
    if mode!="full":
        return None
    if q=="header":
        # Reserve shortest group suffix and a required element token. Remain
        # optimistic about node counts until they are observed.
        m=(r-g.header_distance[header]-1)//3
        uncovered=1
    elif q=="second":
        m=(r+1)//3
    elif q=="label":
        m=(r+2)//3
    else:
        m=r//3
    delta=max(0,3-b)
    if delta > m:
        return "CYCLE_DEFICIT"
    if (uncovered+delta+1)//2 > m:
        return "JOINT_CYCLE_COVERAGE"
    if pattern_distances(tuple(sorted(g.label_patterns)))[pats] > m:
        return "AXIS_PATTERN_DEFICIT"
    return None
