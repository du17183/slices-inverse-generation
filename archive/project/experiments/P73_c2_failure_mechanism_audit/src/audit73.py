"""Reconcile original generation, downstream receipts, and P72 physical identities."""
from collections import Counter, defaultdict
from itertools import groupby
import gzip
import math
from pathlib import Path
import re
import sys
import time
import warnings

import numpy as np
from constraints import Grammar, State, normalized
from mask30 import Masks, Prefix
from pymatgen.core import Structure
from common73 import *
from feasibility73 import action_cost, continuation_cost, graph_parts, max_added_edges, status

CORE = ROOT / "repositories/SLICES-v4.0.2/src/slices/core.py"
GRAPH_RETURNS = {496: "PARSER_REJECT", 504: "CYCLE_COUNT_LT3", 511: "UNCOVERED_NODE",
                 520: "PERIOD_AXIS_ABSENT", 536: "DUPLICATE_EDGE",
                 548: "AXIS_SUPPORT_PATTERN", 558: "EMBEDDING_BASIS_EXCEPTION"}
STAGE_NAMES = {
    "S0": "INPUT_ERROR", "S1": "NO_COMPLETE_GENERATION", "S2": "TOKEN_SYNTAX",
    "S3": "REPLAY_MISMATCH", "S4": "PARSER_OR_NATIVE_GRAPH", "S5": "CIF_RECONSTRUCTION",
    "S6": "GEOMETRY_OPTIMIZATION", "S7": "REASONABLENESS", "S8": "UNIQUE_AND_NOVELTY",
}
PROPS = {"eform": ["formation_energy_per_atom"], "bandgap": ["band_gap"],
         "joint": ["formation_energy_per_atom", "band_gap"]}


def training_ranges():
    train = csv_read(ROOT / "data/splits/train.csv")
    collect = defaultdict(list)
    for row in train:
        for key in PROPS["joint"]:
            try:
                value = float(row[key])
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                collect["all", key].append(value)
                collect[row["crystal_system"], key].append(value)
    return {scope: {key: dict(min=min(collect[scope, key]), max=max(collect[scope, key]),
                              n=len(collect[scope, key]))
                    for key in PROPS["joint"]} for scope, _ in sorted(collect)}


def original_records():
    plan = read(P71 / "manifests/formal_freeze.json")
    p72gen = {x["sample_id"]: x for x in lines(P72 / "historical_audit/P71_natural_generation.jsonl.gz")}
    p72rec = {x["sample_id"]: x for x in lines(P72 / "historical_audit/P71_natural_outcomes.jsonl.gz")}
    weights = read(P71 / "manifests/input_lock.json")["weights"]
    rows, files = [], []
    for group in plan["natural_roster"]:
        weight = weights[group["run"]]["checkpoint"]["sha256"]
        for arm in ARMS:
            origin = P71 / f"generation/natural/{group['id']}/{arm}.json"
            data = read(origin)
            assert data["timing"]["physical_steps"] == WINDOW
            assert data["weight"] == weight
            files.append(origin)
            for req, gen in zip(group["requests"], data["records"], strict=True):
                file = P71 / f"reconstruction/results/natural/{group['id']}/{arm}/{req['candidate_id']:03d}.json"
                out = read(file)
                ident = gen["sample_id"]
                assert p72gen.pop(ident) == {"source": str(origin), **gen}
                assert p72rec.pop(ident) == {"source": str(file), **out}
                assert gen["rng_seed"] == group["rng"] and gen["weight_sha"] == weight
                assert all(gen[k] == v for k, v in req.items())
                assert all(out[k] == v for k, v in gen.items())
                rows.append((gen, out, file, origin))
                files.append(file)
    assert not p72gen and not p72rec and len(rows) == 3000
    return rows, files


def graph_check(text, seed, grammar):
    """Re-run original Parser/checker only, tracing the return and caught exceptions."""
    parser = grammar.parser
    code = parser.check_SLICES.__code__
    events = []
    def trace(frame, event, value):
        if frame.f_code is not code:
            return None
        if event == "return":
            events.append((frame.f_lineno, value))
        if event == "exception":
            kind, exc, _ = value
            events.append((frame.f_lineno, f"{kind.__name__}: {exc}"))
        return trace

    np.random.seed(seed)
    sys.settrace(trace)
    try:
        ok = parser.check_SLICES(text, strategy=4, dupli_check=False)
    finally:
        sys.settrace(None)
    line, returned = events[-1]
    assert returned is ok
    return ok, line, events[:-1]


def parser_data(row, grammar):
    phase = row["status"]
    if phase in {"SYNTAX_FAIL", "PARSER_FAIL"}:
        return {}
    parser = grammar.parser
    seed = row["rng_seed"] + row["candidate_id"]
    parser.from_SLICES(row["slices"], strategy=4, fix_duplicate_edge=True)
    n = len(parser.atom_symbols)
    keys = {(int(u), int(v), "".join("-o+"[int(i)+1] for i in im))
            for (u, v), im in zip(parser.edge_indices, parser.to_jimages, strict=True)}
    comp, cycles = graph_parts(n, keys)
    counts = dict(graph_nodes=n, graph_edges=len(keys), graph_components=comp, graph_cycle_count=cycles,
                  graph_selfloops=sum(u == v for u, v, _ in keys),
                  graph_parallel_edges=len(keys) - len({(u, v) for u, v, _ in keys}),
                  graph_axis_support=[sum(k[2][j] != "o" for k in keys) for j in range(3)])
    if phase in {"NATIVE_GRAPH_REJECTED", "WATCHDOG_TIMEOUT"}:
        passed, branch, exc = graph_check(row["slices"], seed, grammar)
        if phase == "NATIVE_GRAPH_REJECTED" and passed:
            counts["graph_replay_disagreement"] = True
        counts.update(native_replay=passed, native_return_line=branch,
                      native_reason="PASS" if passed else GRAPH_RETURNS.get(branch, "UNKNOWN_REJECT"),
                      native_caught=exc)
    return counts


def lexical_location(tokens, first, grammar, primary, error):
    if primary not in {"S2", "S4"}:
        return {}
    words = [grammar.itos[i] for i in tokens[:first]]
    first_elem = next((i for i,w in enumerate(words) if w in grammar.elements), None)
    first_edge = next((i for i,w in enumerate(words) if w in grammar.indices), None)
    if first_elem is None or first_edge is None or first_elem >= first_edge:
        j = first_edge if first_edge is not None else first
        kind = "NODE_DECLARATION_OR_NO_EDGE"
    elif "space_group_num" in error:
        j, kind = None, "INVALID_HEADER_SPAN"
    elif primary == "S4" and "edge indices" not in error:
        return {}
    else:
        n = first_edge - first_elem
        for j in range(first_elem, len(words)):
            w = words[j]
            if j < first_edge:
                if w in grammar.elements:
                    continue
                kind = "ELEMENT_TOKEN"
            else:
                role = (j - first_edge) % 3
                if role == 2 and w not in grammar.labels:
                    kind = "PERIOD_LABEL"
                elif role in (0, 1) and w not in grammar.indices:
                    kind = ("U_TOKEN", "V_TOKEN")[role]
                elif role in (0, 1) and primary == "S4" and grammar.indices[w] >= n:
                    kind = ("U_ADDRESS", "V_ADDRESS")[role]
                else:
                    continue
            break
        else:
            if primary == "S4":
                return {}
            kind = "EDGE_EVENT_TRUNCATED" if (len(words)-first_edge) % 3 else "OTHER_SYNTAX"
            j = first if kind == "EDGE_EVENT_TRUNCATED" else None
    return dict(first_parser_token=j, parser_token_id=tokens[j] if j is not None else None,
                parser_token=grammar.itos[tokens[j]] if j is not None else None,
                parser_diagnosis=kind)


def replay(gen, grammar, masks, recorder):
    s = Prefix(grammar)
    old = State(grammar)
    arm = gen["arm"]
    tokens = gen["token_ids"]
    output = dict(token_replay_complete=False, token_replay_exclusion=None,
                  token_replay_eos=None, c2_first_impossible_after=None, c2_native_bound_position=None,
                  c2_first_native_bad_eos=None, c2_final_completion_cost=None, c2_first_action_alternatives=None)
    past = []
    counts = Counter()
    eos_refused = []
    timing = []
    for t, token in enumerate(tokens):
        r = WINDOW-t
        word = grammar.itos[token]
        allowed = masks.allowed_ids(s, r)
        if set(allowed) != {grammar.stoi[w] for w in old.allowed(r, 2)}:
            raise AssertionError((gen["sample_id"], t, "optimized/reference mask mismatch"))
        assert s.phase == old.phase and s.n == old.n and s.covered == old.covered
        assert s.coverage_bits == sum(1 << i for i in s.covered)
        if token not in allowed:
            output.update(token_replay_exclusion=t, replay_excluded_id=token,
                          replay_excluded_word=word, replay_excluded_phase=s.phase)
            break
        before_phase = s.phase
        before = status(s, r)
        valid_eos_count = grammar.stoi["<"] in allowed
        if not valid_eos_count:
            eos_refused.append(t)
        closed = len(s.keys)
        entries = {}
        if recorder is not None:
            start = time.perf_counter_ns()
            min_after = action_cost(s, word)
            spent = time.perf_counter_ns() - start
            timing.append(spent)
            a = max_added_edges(s, r)
            components, cycles = graph_parts(s.n, s.keys) if a is not None else (None, None)
            native_insufficient = a is not None and cycles + a < 3
            if native_insufficient and output["c2_native_bound_position"] is None:
                output["c2_native_bound_position"] = t
            cost = continuation_cost(s)
            record = dict(t=t, token=token, word=word, phase=s.phase, remaining=r,
                          legal_ids=sorted(allowed), eos_allowed=valid_eos_count, header=s.header,
                          nodes=s.n, elements=past[:s.n] if len(past) == s.n else None,
                          covered_bits=s.coverage_bits, uncovered=s.n-len(s.covered),
                          u=s.u, v=s.v, distinct_edges=closed, duplicate_edges=s.duplicates,
                          native_cycle_count=cycles, quotient_components=components,
                          native_cycle_bound_excludes=native_insufficient, c2_tokens_to_eos=cost,
                          c2_feasibility=before, graph_tokens_without_eos=cost-1,
                          reference_counts=[counts[v] for v in range(s.n)],
                          selected_future_cost=min_after)
            if min_after is not None and min_after > r-1 and output["c2_first_impossible_after"] is None:
                alternative = [k for k in allowed if action_cost(s, grammar.itos[k]) <= r-1]
                output.update(c2_first_impossible_after=t+1, c2_lethal_action=word, c2_lethal_position=t,
                              c2_lethal_phase=s.phase, c2_lethal_remaining=r,
                              c2_first_action_alternatives=len(alternative),
                              c2_eos_was_available=valid_eos_count)
                entries["feasible_sibling_ids"] = sorted(alternative)
            elif min_after is not None and before == "FEASIBLE" and min_after <= r-1:
                entries["selected_keeps_c2_route"] = True
        s.append(word)
        old.append(word)
        if before_phase in ("header", "atoms") and word in grammar.elements:
            past.append(word)
            entries["node_declaration"] = word
        if before_phase == "image" and s.phase == "edge":
            e = (s.u, s.v, word)
            counts.update(e[:2])
            entries["committed_directed_edge"] = e
            output["last_committed_edge"] = [t, *e]
        if recorder is not None:
            emit(recorder, dict(sample_id=gen["sample_id"], **record, **entries))
        if word == "<":
            output.update(token_replay_complete=True, token_replay_eos=t)
            break
    output.update(c2_final_completion_cost=continuation_cost(s), replay_final_phase=s.phase,
                  replay_nodes=s.n, replay_covered=len(s.covered), replay_edge_keys=len(s.keys),
                  replay_legal_actions=sorted(masks.allowed_ids(s, max(0, WINDOW-len(tokens)))),
                  replay_actual_eos_exclusions=len(eos_refused))
    if arm == "C2":
        assert gen["dead_step"] is None and eos_refused == gen["eos_rejected_steps"]
        assert output["token_replay_exclusion"] is None
        assert output["token_replay_eos"] == gen["first_eos"]
        assert gen["masked_steps"] == (gen["first_eos"]+1 if gen["first_eos"] is not None else WINDOW)
    return output, timing


def recon_reason(out, log):
    status0 = out["status"]
    err = out.get("error", "")
    if status0 == "NO_REFINED_ENDPOINT":
        if "cell collapsed to" in log:
            return "S6", "REFINEMENT_CELL_COLLAPSE_LOG"
        return "S6", "REFINEMENT_RETURNED_TWO_STAGES"
    if status0 == "WATCHDOG_TIMEOUT":
        return "S5", "CPU_WATCHDOG_SUBSTAGE_UNKNOWN"
    if status0 == "RECONSTRUCTION_FAIL":
        if "not aligned" in err and "shapes (" in err:
            return "S5", "PERIODIC_MATRIX_DIMENSION_MISMATCH"
        if "NoneType" in err and "multiply" not in err and "linearly independent cocycle basis" in log:
            return "S5", "COCYCLE_BASIS_NONE_WITH_EXCEPTION"
        if "cannot unpack non-iterable NoneType" in err:
            return "S5", "BACKEND_RETURNED_NONE"
        if "unsupported operand" in err:
            return "S5", "BACKEND_NONE_ARITHMETIC"
        return "S5", "BACKEND_EXCEPTION_OTHER"
    if status0 == "FULL_ENDPOINT":
        return ("PASS", "REASONABLE") if out["reasonable"] else ("S7", "REASONABLENESS_FILTER")
    if status0 == "SYNTAX_FAIL":
        return ("S1", "HORIZON_NO_EOS") if out["first_eos"] is None else ("S2", "HISTORICAL_SYNTAX_FAIL")
    if status0 in {"NATIVE_GRAPH_REJECTED", "PARSER_FAIL"}:
        return "S4", status0
    raise ValueError(status0)


def reasonable_components(out, cif_obj, parser):
    if not out["full_reconstruction"]:
        return {}
    expected = {}
    for word in parser.atom_symbols:
        expected[word] = expected.get(word, 0) + 1
    # Stored numerical values take precedence over rounded CIF coordinates.
    return dict(rule_volume=2 <= out["volume_per_atom_A3"] <= 150,
                rule_condition=out["lattice_condition"] <= 30,
                rule_no_collision=not out["collision"],
                rule_finite_cif=bool(np.isfinite(cif_obj.frac_coords).all()),
                rule_composition=expected == cif_obj.composition.get_el_amt_dict(),
                rule_connected=NA, rule_coordination=NA)


def assemble():
    start = time.monotonic()
    check_cpu()
    records, files = original_records()
    print(f"Reconciled {len(records)} archived tapes in {time.monotonic()-start:.2f}s.", flush=True)
    stoi, vocab_paths = vocabularies()
    grammar = Grammar(stoi)
    masks = Masks(grammar)
    library = {r["sample_id"]: r for r in read(P72 / "structure_identity/natural_catalogue.json")}
    inventories = read(P72 / "structure_identity/arms.json")
    aliases = {r["sample_id"]: r for r in csv_read(P72 / "structure_identity/E3_request_aliases.csv")}
    representative = set().union(*(set(v["unique"]) for v in inventories.values()))
    cif_index = {r["sample_id"]: r for r in csv_read(P72 / "structure_identity/CIF_index.csv")}
    old_replay = {r["sample_id"]: r for r in csv_read(P72 / "structure_identity/request_lineage.csv")}
    old_group = {r["sample_id"]: r for r in read(P71 / "geometry/catalogue.json") if r["part"] == "natural"}
    index = {r["sample_id"]: i for i, r in enumerate(library.values())}
    ranges = training_ranges()
    write("source_audit/training_label_ranges.json", ranges)
    result = []
    failures = []
    raw_index = []
    timepoints = []
    flags = Counter()
    all_logs = []
    with gzip.open(H / "prefix_replay/C2_states.jsonl.gz", "wt") as statefile, gzip.open(
        H / "manifests/C0_C2_original_generation.jsonl.gz", "wt") as genfile, gzip.open(
        H / "manifests/C0_C2_original_outcomes.jsonl.gz", "wt") as recfile:
        for gen, out, path, origin in records:
            sid = gen["sample_id"]
            arm = gen["arm"]
            ids = gen["token_ids"]
            assert len(ids) == WINDOW and all(i in grammar.itos for i in ids)
            first = next((t for t, k in enumerate(ids) if k == stoi["<"]), None)
            assert first == gen["first_eos"]
            props = PROPS[gen["task"]]
            cond = gen["condition"]
            assert list(cond) == props and all(math.isfinite(cond[k]) for k in props)
            assert gen["target_system"] in ranges and 0 <= gen["rng_seed"] < 2**32 and gen["prefix_tokens"] == []
            scoped = ranges[gen["target_system"]]
            outside = [k for k in props if not scoped[k]["min"] <= cond[k] <= scoped[k]["max"]]
            emit(genfile, {"source": str(origin), **gen})
            emit(recfile, {"source": str(path), **out})
            replayed, times = replay(gen, grammar, masks, statefile if arm == "C2" else None)
            old = old_replay[sid]
            assert replayed["token_replay_complete"] == (old["pass_eos"] == "True")
            assert replayed["token_replay_exclusion"] == (int(old["first_blocked"]) if old["first_blocked"] else None)
            timepoints.extend(times)
            log_path = Path(out["evidence_dir"]) / f"worker_logs/{gen['candidate_id']:04d}.log"
            log = log_path.read_text(errors="replace") if log_path.is_file() else ""
            gd = parser_data(out, grammar)
            primary, reason = recon_reason(out, log)
            if primary != "PASS":
                if log_path.is_file():
                    all_logs.append(dict(sample_id=sid, path=str(log_path), sha256=sha(log_path), text=log))
                failures.append(dict(sample_id=sid, source=str(path), loss_stage=primary, reason=reason,
                                     error=out.get("error"), traceback=out.get("traceback"),
                                     worker_log_path=str(log_path) if log_path.is_file() else None,
                                     worker_log=log, cpu_time=out.get("worker_cpu_s"),
                                     wall_s=out.get("wall_external_s"), graph=gd))
            md = lexical_location(ids, first, grammar, primary, out.get("error", ""))
            rules = {}
            cif = cif_index.get(sid)
            if cif:
                asset = Path(cif["path"])
                assert asset == Path(out["evidence_dir"]) / Path(out["structure_json"]).with_suffix(".cif")
                assert sha(asset) == cif["sha256"]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    st = Structure.from_file(asset, primitive=False)
                rules = reasonable_components(out, st, grammar.parser)
                assert bool(all(rules[k] for k in ("rule_volume","rule_condition","rule_no_collision",
                                                     "rule_finite_cif","rule_composition"))) == out["reasonable"]
            assert bool(cif) == out["full_reconstruction"]
            e3 = "NO_ENDPOINT"
            tnovel, enovel, e3_index = NA, NA, None
            if out["reasonable"]:
                entry = library[sid]
                e3_index = entry["i"]
                e3 = "UNIQUE_REPRESENTATIVE" if index[sid] in representative else "E3_DUPLICATE"
                if e3 == "E3_DUPLICATE":
                    assert sid in aliases
                match, unknown = entry["matches"], entry["ref_unknown"]
                tnovel = "MATCH" if match["supervised"] else "UNKNOWN" if unknown["supervised"] else "ABSENT"
                enovel = "MATCH" if any(match.values()) else "UNKNOWN" if any(unknown.values()) else "ABSENT"
            assert sid in old_group if out["reasonable"] else sid not in old_group
            error_tags = []
            if first is None:
                error_tags.extend(["EOS_MISSING", "MAX_LENGTH_REACHED"])
            if gen["early_eos_uncovered"]:
                error_tags.append("EARLY_EOS_UNCOVERED")
            if replayed["token_replay_exclusion"] is not None:
                error_tags.append("C2_TOKEN_EXCLUDED")
            if not gen["valid_envelope"]:
                error_tags.append("NONSTANDARD_ENVELOPE")
            if gen["first_unaddressable_node"]:
                error_tags.append("NODE_LIMIT_EXCEEDED")
            if out.get("relax_converged") is False:
                error_tags.append("OPTIMIZER_NONCONVERGED_ENDPOINT_RETAINED")
            if out.get("native_graph_ok") and gd["graph_components"] > 1:
                error_tags.append("DISCONNECTED_QUOTIENT_GRAPH")
            if md:
                error_tags.append(md["parser_diagnosis"])
            if gd.get("native_replay") is False:
                error_tags.append(gd["native_reason"])
            for k,v in rules.items():
                if v is False:
                    error_tags.append(k)
            if primary != "PASS":
                error_tags.append(reason)
            early = replayed["c2_first_impossible_after"] is not None
            if arm == "C2" and early:
                error_tags.append("PROVEN_C2_NO_EOS_ROUTE")
            if arm == "C2" and replayed["c2_native_bound_position"] is not None:
                error_tags.append("PROVEN_NATIVE_CYCLE_BOUND")
            if e3 == "E3_DUPLICATE":
                error_tags.append("E3_DUPLICATE")
            flags.update((arm, tag) for tag in set(error_tags))
            historical = out["status"]
            s0 = "PASS"
            s1 = "EOS" if first is not None else "HORIZON_NO_EOS"
            s2 = ("UNEVALUATED_TIMEOUT" if historical == "WATCHDOG_TIMEOUT" else
                  "PASS" if out["syntax_valid"] else "BLOCKED_S1" if first is None else "FAIL")
            s3 = ("PASS" if replayed["token_replay_complete"] else "FAIL_ILLEGAL_TOKEN"
                  if replayed["token_replay_exclusion"] is not None else "INCOMPLETE_NO_EOS")
            if arm == "C0":
                s3 = "DIAGNOSTIC_" + s3
            s4 = ("PASS" if out["native_graph_ok"] else "PARSER_FAIL" if historical == "PARSER_FAIL"
                  else "NATIVE_REJECT" if historical == "NATIVE_GRAPH_REJECTED" else "NOT_RECORDED")
            s5 = ("CIF_AVAILABLE_VERIFIED" if cif else "FAIL" if primary == "S5" else
                  "INITIAL_STAGE_RETURNED_NO_FINAL_CIF" if primary == "S6" else "NOT_REACHED")
            s6 = ("ENDPOINT_RETAINED_CONVERGED" if out.get("relax_converged") is True else
                  "ENDPOINT_RETAINED_NOT_CONVERGED" if out.get("relax_converged") is False else
                  "ENDPOINT_RETAINED_CONVERGENCE_UNKNOWN" if cif else
                  "REFINEMENT_NO_ENDPOINT" if primary == "S6" else "NOT_RECORDED")
            s7 = ("PASS" if out["reasonable"] else "FAIL" if cif else "NOT_REACHED")
            result.append(dict(request_id=gen["request_id"], sample_id=sid, arm=arm,
                group=gen["request_group"], task=gen["task"], train_seed=gen["train_seed"],
                sample_seed=gen["rng_seed"], target=cond, system=gen["target_system"],
                source=str(path), generation_file=str(origin), original_status=historical,
                in_condition_range=not outside, outside_per_label=outside,
                S0=s0, S1=s1, S2=s2, S3=s3, S4=s4, S5=s5, S6=s6, S7=s7, S8=e3,
                first_failure=primary, terminal_reason=reason, tags=sorted(set(error_tags)),
                first_eos=first, length=len(ids), generated_content=gen["content_tokens"],
                first_special_id=next((t for t,k in enumerate(ids) if k==stoi[">"]), None),
                finite_logits=NA, dead_step=gen["dead_step"], early_eos_uncovered=gen["early_eos_uncovered"],
                eos_prefix_intact=gen["valid_envelope"], argmax_masked=gen["changed_top_choice"],
                worker_log=str(log_path) if log_path.is_file() else None, error=out.get("error"),
                stages=out.get("stages"), relax_converged=out.get("relax_converged"), cif=cif["path"] if cif else None,
                cif_sha=cif["sha256"] if cif else None, e3_index=e3_index, strict_novelty=tnovel,
                expanded_novelty=enovel, **md, **gd, **rules, **replayed))
    write("failure_funnel/request_records.json", result)
    tabular("reports/P73_per_request_failure_attribution.csv", result)
    with gzip.open(H / "failure_funnel/failure_logs.jsonl.gz", "wt") as handle:
        for row in failures:
            emit(handle, row)
    write("manifests/CIF_index.json", list(cif_index.values()))
    write("manifests/assets.json", [archive(p) for p in [*vocab_paths, *files, ROOT/"data/splits/train.csv",
                                                         P71/"SHA256SUMS", P72/"SHA256SUMS"]])
    write("failure_funnel/receipt.json", dict(wall_s=time.monotonic()-start, counts=Counter(r["arm"]+":"+r["first_failure"] for r in result),
          tags={a:{tag:count for (arm,tag),count in flags.items() if arm==a} for a in ARMS},
          verdict_counts=Counter(r["arm"]+":"+r["S3"] for r in result),
          timing_action_cost_ns=dict(n=len(timepoints), mean=float(np.mean(timepoints)),
                                     p95=float(np.quantile(timepoints,.95)),
                                     max=max(timepoints))))
    print("Audit complete", len(result), "CIFs", len(cif_index), "elapsed", time.monotonic()-start, flush=True)


if __name__ == "__main__":
    assemble()
