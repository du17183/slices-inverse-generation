"""Mechanism verification using the frozen grammar, with no model or CIF creation."""
from collections import Counter
from contextlib import redirect_stdout
from copy import copy
from functools import lru_cache
import io
import resource
import time

import numpy as np

from common73 import *
from constraints import Grammar
from mask30 import Prefix, Masks
from feasibility73 import action_cost, continuation_cost, shortest_witness, status
from audit73 import graph_check


def clone(state):
    branch = copy(state)
    branch.covered = state.covered.copy()
    branch.keys = state.keys.copy()
    branch.words = state.words.copy()
    return branch


def from_prefix(ids, grammar, masks):
    state = Prefix(grammar)
    for t, i in enumerate(ids):
        assert i in masks.allowed_ids(state, WINDOW-t)
        state.append(grammar.itos[i])
    return state


def abstract_oracle(grammar, masks):
    """Enumerate finite abstract C2 states, using real transitions and no future graph."""
    def compact(state):
        return (state.phase, state.header if state.phase == "header" else "",
                state.n, state.coverage_bits,
                state.u if state.phase in ("second", "image") else None,
                state.v if state.phase == "image" else None)

    def expand(key):
        phase, header, n, bits, u, v = key
        state = Prefix(grammar)
        state.phase, state.header, state.n = phase, header, n
        state.coverage_bits, state.u, state.v = bits, u, v
        state.covered = {i for i in range(n) if (bits >> i) & 1}
        return state

    @lru_cache(maxsize=None)
    def reachable(key, left):
        state = expand(key)
        if state.phase == "ended":
            return True
        if left == 0:
            return False
        for token in masks.allowed_ids(state, left):
            branch = clone(state)
            branch.append(grammar.itos[token])
            new = compact(branch)
            if reachable(new, left-1):
                return True
        return False

    keys = {("header", h, 0, 0, None, None) for h in grammar.header_distance}
    keys.add(("ended", "", 1, 1, None, None))
    for n in range(1, 5):
        keys.add(("atoms", "", n, 0, None, None))
        for cover in range(1 << n):
            if cover:
                keys.add(("edge", "", n, cover, None, None))
            for u in range(n):
                keys.add(("second", "", n, cover, u, None))
                for v in range(n):
                    keys.add(("image", "", n, cover, u, v))
    by_phase = Counter()
    for key in keys:
        state = expand(key)
        for r in range(14):
            calc = status(state, r)
            assert calc != "UNKNOWN"
            assert bool(calc == "FEASIBLE") == reachable(key, r), (key, r, calc)
            by_phase[key[0]] += 1
    return dict(cases=sum(by_phase.values()), phases=dict(by_phase), states_memoized=reachable.cache_info().currsize)


def archive_crosschecks(grammar, masks):
    p55_count = 0
    p55_paths = []
    for seed in (42, 43, 44):
        prefix = P55 / f"data/rollout_{seed}"
        mp = prefix.with_name(prefix.name + "_manifest.jsonl.gz")
        ar = prefix.with_name(prefix.name + "_masks.npz")
        p55_paths += [mp, ar]
        with np.load(ar, allow_pickle=False) as data:
            keys = data["keys"]
            offsets = data["offsets"]
            legal = data["legal"]
        rows = [x for x in lines(mp)]
        assert len(rows) == len(keys)
        chosen = [i for i,row in enumerate(rows) if row["dec"] == "C2"][::31]
        for i in chosen:
            row = rows[i]
            assert keys[i] == row["key"]
            state = Prefix(grammar)
            start, finish = offsets[i:i+2]
            assert finish-start == len(row["ids"])-1
            for t, token in enumerate(row["ids"][1:]):
                exact = masks.allowed_ids(state, WINDOW-t)
                frozen = set(np.flatnonzero(np.unpackbits(legal[start+t], bitorder="little")))
                assert set(exact) == frozen, (row["key"], t)
                state.append(grammar.itos[token])
                p55_count += 1
    p57 = P57 / "data/frozen_prefixes.json"
    p57_count = {}
    for name,row in read(p57).items():
        assert row["tokens"][0] == grammar.stoi[">"]
        state = from_prefix(row["tokens"][1:], grammar, masks)
        left = WINDOW-(len(row["tokens"])-1)
        p57_count[name] = dict(sample_id=row["id"], phase=state.phase, remaining=left,
                               cost=continuation_cost(state), result=status(state,left))
    return dict(P55_mask_positions=p55_count, P57_cases=p57_count,
                sources=[archive(p) for p in [*p55_paths,p57]])


def native_accept(text, seed, grammar):
    out = io.StringIO()
    with redirect_stdout(out):
        ok, line, exc = graph_check(text, seed, grammar)
    return ok, line, exc


def short_native_search(state, masks, remaining, seed, grammar):
    """Enumerate a declared finite family of ≤18 suffix trials. Exhaustion means UNKNOWN."""
    if state.phase != "edge" or state.n != len(state.covered):
        return dict(verdict="UNKNOWN", trials=0, added=None)
    axis = ["+oo","o+o","oo+"]
    triple = [axis, ["-oo","o-o","oo-"]]
    trials = 0
    for v in list(dict.fromkeys([0, state.n-1, state.n//2])):
        for batch in [[w] for w in axis] + triple + [axis[:2]]:
            added = [w for lab in batch for w in (str(v),str(v),lab)]
            if len(added)+1 > remaining or any(w not in grammar.stoi for w in added):
                continue
            candidate = clone(state)
            for j,word in enumerate([*added,"<"]):
                if grammar.stoi[word] not in masks.allowed_ids(candidate,remaining-j):
                    break
                candidate.append(word)
            else:
                trials += 1
                ok, line, _ = native_accept(" ".join(candidate.words),seed,grammar)
                if ok:
                    return dict(verdict="FEASIBLE", trials=trials, added=added, checker_line=line)
    return dict(verdict="UNKNOWN", trials=trials, added=None)


def main():
    check_cpu()
    start = time.monotonic()
    g = Grammar(vocabularies()[0])
    masks = Masks(g)
    reduced = abstract_oracle(g, masks)
    historical = archive_crosschecks(g, masks)
    raw = {x["sample_id"]: x for x in lines(H / "manifests/C0_C2_original_generation.jsonl.gz") if x["arm"]=="C2"}
    census = read(H / "failure_funnel/request_records.json")
    outcomes = {r["sample_id"]:r for r in census if r["arm"]=="C2"}
    ntime = []
    for record in lines(H / "prefix_replay/C2_states.jsonl.gz"):
        if record["token"] == g.stoi["<"]:
            assert outcomes[record["sample_id"]]["token_replay_complete"]
        else:
            assert record["c2_feasibility"] == "FEASIBLE" or not outcomes[record["sample_id"]]["token_replay_complete"]
        ntime.append((record["c2_feasibility"], record["c2_tokens_to_eos"],
                      record["native_cycle_bound_excludes"], record["remaining"]))
    failures = []
    for sid, r in outcomes.items():
        if r["first_failure"] == "PASS":
            continue
        row = raw[sid]
        ids = row["token_ids"]
        seed = row["rng_seed"] + row["candidate_id"]
        base = dict(sample_id=sid, first_failure=r["first_failure"], reason=r["terminal_reason"],
                    first_d1_after=r["c2_first_impossible_after"], native_bound_at=r["c2_native_bound_position"])
        when = r["c2_lethal_position"] if "c2_lethal_position" in r else None
        if when is not None:
            state = from_prefix(ids[:when],g,masks)
            left = WINDOW-when
            assert status(state,left) == "FEASIBLE" and action_cost(state,g.itos[ids[when]]) > left-1
            legal = masks.allowed_ids(state,left)
            sibling = [token for token in legal if action_cost(state,g.itos[token]) <= left-1]
            assert len(sibling) == r["c2_first_action_alternatives"]
            assert shortest_witness(clone(state),masks,left)
            branch = clone(state)
            branch.append(g.itos[ids[when]])
            assert status(branch,left-1) == "INFEASIBLE"
            before_keys = tuple(state.words)
            certified = clone(state)
            assert shortest_witness(certified,masks,left)
            tail = certified.words[len(before_keys):] + ["<"]
            ok, ln, _ = native_accept(" ".join(certified.words),seed,g)
            base.update(diagnostic="D1_C2_LENGTH_TO_EOS", t=when, r=left,
                        phase=state.phase, chosen=g.itos[ids[when]], siblings=sibling,
                        eos_allowed=g.stoi["<"] in legal, c2_witness=tail, native_witness=ok,
                        native_check_line=ln, shortest_cost=continuation_cost(state))
        elif r.get("native_replay") is False:
            eos = row["first_eos"]
            state = from_prefix(ids[:eos],g,masks)
            assert status(state,WINDOW-eos) == "FEASIBLE"
            search = short_native_search(state,masks,WINDOW-eos,seed,g)
            base.update(diagnostic="D2_NATIVE_ALTERNATIVE_WITNESS" if search["verdict"]=="FEASIBLE"
                        else "NATIVE_UNRESOLVED", native_terminal="REJECTED_AT_ABSORBING_EOS",
                        t=eos, r=WINDOW-eos, **search)
        elif r["original_status"] == "WATCHDOG_TIMEOUT":
            base.update(diagnostic="D3_TIMEOUT_SUBSTAGE_UNKNOWN")
        else:
            assert r["S3"]=="PASS" and r["S4"]=="PASS"
            base.update(diagnostic="D3_DOWNSTREAM")
        failures.append(base)
    assert len(failures)==253
    checks = Counter(x[0] for x in ntime)
    write("feasibility_verifier/results.json",
          dict(abstract=reduced, crosschecks=historical,
               diagnostics=dict(Counter(x["diagnostic"] for x in failures)), states=len(ntime),
               local_states=dict(checks), native_bound_states=sum(x[2] for x in ntime),
               native_bound_requests=sum(r["c2_native_bound_position"] is not None for r in outcomes.values()),
               mean_remaining_closure=float(np.mean([x[1]-1 for x in ntime])),
               total_wall_s=time.monotonic()-start, max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               max_search_trials=max(x.get("trials",0) for x in failures),
               horizon_native_witnesses=sum(x.get("native_witness",False) for x in failures)))
    write("feasibility_verifier/per_failed_request.json",failures)
    tabular("prefix_replay/failed_prefix_witnesses.csv",failures)
    print("Verifier complete", checks, Counter(x["diagnostic"] for x in failures), flush=True)


if __name__ == "__main__":
    main()
