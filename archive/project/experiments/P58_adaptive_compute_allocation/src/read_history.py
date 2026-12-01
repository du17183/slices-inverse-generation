"""Load the frozen evidence without importing a sampling or GPU runtime."""
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
EXP = HERE.parent
P46 = EXP / "P46_mtp_k2_replication"
P55 = EXP / "P55_constraint_triggered_mtp"
P38 = EXP / "P38_token_level_diversity_attribution"
P39 = EXP / "P39_eos_boundary_branching"
P56 = EXP / "P56_innovation_discovery"
P57 = EXP / "P57_grammar_addressed_ssm_memory"
P39_RUN = P39 / "runs/pilot_v1_s42"
SEEDS = (42, 43, 44)
DECODERS = ("C0", "C2")
LIMITS = (16, 24, 64, 128)

INPUTS = {}
SEALS = {}


def sha(p):
    digest=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            digest.update(chunk)
    return digest.hexdigest()


def track(p):
    p = Path(p)
    stage = EXP / p.relative_to(EXP).parts[0]
    if stage not in SEALS:
        orig = stage / "SHA256SUMS"
        if orig.exists():
            INPUTS[str(orig.relative_to(EXP))] = (sha(orig), "seal")
        SEALS[stage] = dict((row[1].removeprefix("./"), row[0]) for line in
                            orig.read_text().splitlines() if len(row := line.split(maxsplit=1)) == 2) if orig.exists() else {}
    if p.is_relative_to(P57 / "P57B"):
        local = P57 / "P57B"
        if local not in SEALS:
            orig = local / "SHA256SUMS"
            INPUTS[str(orig.relative_to(EXP))] = (sha(orig), "seal")
            SEALS[local] = dict((row[1].removeprefix("./"), row[0]) for line in
                                orig.read_text().splitlines() if len(row := line.split(maxsplit=1)) == 2)
        stage = local
    k = str(p.relative_to(EXP))
    if k not in INPUTS:
        found = sha(p)
        expected = SEALS[stage].get(str(p.relative_to(stage)))
        if expected and expected != found:
            raise ValueError(f"Frozen input mismatch: {k}: actual {found}; expected {expected}")
        INPUTS[k] = (found, "verified historical digest" if expected else "current input digest only")
    return p


def stable(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load(p):
    return json.loads(track(p).read_text())


def load_csv(p):
    with track(p).open(newline="") as f:
        return list(csv.DictReader(f))


def json_out(rel, data):
    (HERE / rel).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def csv_out(rel, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    with (HERE / rel).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def group_split(names):
    ordered = sorted(set(names), key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    first, second = len(ordered) * 3 // 5, len(ordered) * 4 // 5
    return {g: ("train" if i < first else "validation" if i < second else "test") for i, g in enumerate(ordered)}


def features(a, p, m, j, end, actual):
    # P55 row t is parser state BEFORE consuming token t. Index 64 therefore
    # describes the state after exactly 64 observed actions, when it exists.
    alive = actual > 64 and end - j > 64
    consumed = min(64, actual, end - j)
    if consumed <= 0:
        raise ValueError("Empty P55 state coverage")
    idx = j + consumed if alive else j + consumed - 1
    z = p[idx]
    simple = [consumed, *map(int, z[[1, 2, 3]]), int(not alive)]
    rich = simple + list(map(int, z[[4, 5, 6, 7, 8, 11]]))
    extra = {}
    for key, arr in m.items():
        seq = arr[j:j+consumed]
        v = seq[np.isfinite(seq) & (p[j:j+consumed, 8] > 0)]
        extra[key] = [float(v.mean()), float(v[-1]), float(v.max())] if len(v) else [None]*3
        rich.extend(x if x is not None else 0.0 for x in extra[key])
    before_decision = {}
    for key, arr in m.items():
        val = arr[idx] if alive else np.nan
        before_decision[key] = float(val) if np.isfinite(val) else None
    return simple, rich, {
        "active": alive, "consumed": consumed,
        "state_before_position": int(idx-j),
        "role_before_position": None,  # P55 role uses the next observed token
        "phase_code": int(z[1]), "nodes": int(z[2]), "edges": int(z[3]), "covered": int(z[4]),
        "token_budget": int(z[6]), "minimum_tokens_to_closure": int(z[7]), "c2_legal_size": int(z[8]),
        "probability_diagnostics": before_decision,
        "past_probability_summaries": extra,
    }


def p46():
    cells, manifest, coverage, costs = {}, [], [], []
    metric_names = ("M3_r", "M3_entropy", "M3_top1_blocked", "M3_candidate_xor", "M3_sample_tv")
    for seed in SEEDS:
        with gzip.open(track(P55 / f"data/rollout_{seed}_manifest.jsonl.gz"), "rt") as f:
            order = [json.loads(line) for line in f]
        with np.load(track(P55 / f"data/rollout_{seed}_masks.npz"), allow_pickle=False) as d:
            p, off, keys = (d[k] for k in ("positions", "offsets", "keys"))
        with np.load(track(P55 / f"data/metrics_{seed}_rollout.npz"), allow_pickle=False) as d:
            m = {k: d[k] for k in metric_names}
        assert keys.tolist() == [row["key"] for row in order]
        by_id = {r["key"]: (r, int(off[i]), int(off[i+1])) for i, r in enumerate(order) if r["arm"] == "M3"}
        for dec in DECODERS:
            directory = P46 / f"runs/seed_{seed}/M3/{dec}"
            rows = load(directory / "outcomes.json")
            raw = load(directory / "raw.json")
            matching = load(directory / "matching.json")
            geometry = load(directory / "geometry_clusters.json")
            decode = load(directory / "decode_timing.json")
            cpu = load(directory / "cpu_timing.json")
            with np.load(track(directory / "distances.npz"), allow_pickle=False) as d:
                dist = d["p30"]
            # Preserve absolute values and source identity for historical costs.
            blocks = decode["blocks"]
            parts = Counter()
            for row in rows:
                parts.update({k:float(v) for k, v in row.get("stage_wall", {}).items()})
            costs.append(dict(seed=seed, decoder=dec, rows=len(rows),
                              reported_decode_seconds=decode["seconds"], generation_interval_s=decode["wall_end"]-decode["wall_start"],
                              physical_steps=sum(b["physical_steps"] for b in blocks),
                              padded_row_tokens=sum(b["calculated_row_tokens"] for b in blocks),
                              recorded_batch_wall_s=sum(b["wall_s"] for b in blocks), batches=len(blocks),
                              worker_service_s=cpu["worker_service_s"], cpu_wall_s=cpu["seconds"], worker_count=cpu["workers"],
                              match_workflow_wall_s=matching.get("matching_wall_s"), summed_stage_wall=dict(parts)))
            by_limit = {l:Counter() for l in LIMITS}
            suffixes = {l:defaultdict(set) for l in LIMITS}
            no_group_prefixes = {l:defaultdict(set) for l in LIMITS}
            simple, full = [], []
            for i, (row, rr) in enumerate(zip(rows, raw, strict=True)):
                h, start, end = by_id[row["sample_id"]]
                assert i == row["candidate_id"] == rr["candidate_id"] and h["group"] == row["crystal_group"]
                assert rr["token_ids"] == row["token_ids"] == h["token_horizon"]
                assert h["request_id"] == row["request_id"] and rr["weight_sha"] == row["weight_sha"]
                eos, dead = rr["first_eos"], rr.get("dead_step")
                ids = rr["token_ids"]
                actual = min(len(ids), eos+1 if eos is not None else len(ids), dead if dead is not None else len(ids))
                s, f, state = features(rr, p, m, start, end, actual)
                simple.append(s); full.append(f)
                prefix_ids = {}
                for l in LIMITS:
                    if actual <= l:
                        continue
                    stem = [seed, dec, row["weight_sha"], rr["condition"], rr["target_system"], ids[:l]]
                    ungrouped = stable(stem)
                    no_group_prefixes[l][ungrouped].add(h["group"])
                    key = stable([ungrouped, h["group"]])
                    prefix_ids[str(l)] = key
                    by_limit[l][key] += 1
                    suffixes[l][key].add(tuple(ids[l:actual]))
                manifest.append(dict(source="P46/P55", request_id=row["request_id"], sample_id=row["sample_id"],
                                     crystal_group=h["group"], seed=seed, decoder=dec, weight_sha=row["weight_sha"],
                                     condition=rr["condition"], system=rr["target_system"], batch_id=rr["batch_id"],
                                     prefix_ids=prefix_ids, prefix_length=state["consumed"], prefix_tokens=ids[:state["consumed"]],
                                     observed_token_ids=ids[:actual], historical_batch_rng_seed=rr["rng_seed"],
                                     outcome_archive=str((directory/"outcomes.json").relative_to(EXP)),
                                     structure_evidence_dir=row.get("evidence_dir"),
                                     actual_positions=actual, parser=state, continuation_instrumented=False,
                                     candidate_gpu_active_s=None, prefill_gpu_s=None, suffix_gpu_s=None, parser_s=None,
                                     cache_snapshot_s=None, cache_restore_s=None, matching_s=None,
                                     stage_wall=row.get("stage_wall"), worker_cpu_s=row["worker_cpu_s"], reasonable=row["reasonable"],
                                     reconstructed=row["full_reconstruction"], status=row["status"],
                                     eligible=row["eligible"], frozen_unique=row["unique"], training_match=row["training_match"],
                                     structure_json=row.get("structure_json"), eform_proxy=row.get("eform_proxy"),
                                     history_counts_kind="not logged online"))
            for l, counts in by_limit.items():
                vals = suffixes[l]
                coverage.append(dict(seed=seed, decoder=dec, prefix_len=l, active_observations=sum(counts.values()),
                                     distinct_prefixes=len(counts), same_prefix_multiple_rows=sum(n>1 for n in counts.values()),
                                     same_prefix_distinct_suffixes=sum(len(v)>1 for v in vals.values()),
                                     same_prefix_at_least_three_distinct_suffixes=sum(len(v)>=3 for v in vals.values()),
                                     max_multiplicity=max(counts.values(), default=0), instrumented_resumptions=0,
                                     identical_context_across_crystal_groups=sum(len(v)>1 for v in no_group_prefixes[l].values())))
            cells[seed,dec] = dict(rows=rows, x=np.asarray(simple), rich=np.asarray(full), matching=matching, geometry=geometry,
                                   distances=dist)
    return cells, manifest, coverage, costs


def p39():
    prefixes = load(P39_RUN / "prefix_manifest.json")
    expected = track(P39_RUN / "prefix_SHA256").read_text().split()[0]
    assert expected == sha(P39_RUN / "prefix_manifest.json")
    manifest = {r["unit_id"]: r for r in prefixes}
    assert len(manifest) == 128 and len({r["prefix_id"] for r in prefixes}) == 128
    contexts = {(r["checkpoint"], r["target_system"], stable(r["condition"]),tuple(r["ids"])) for r in prefixes}
    assert len(contexts) == 128 and len({r["parent_request_id"] for r in prefixes}) == 128
    for r in prefixes:
        assert r["prefix_id"] == stable([r["checkpoint"],r["condition"],r["target_system"],r["ids"]])
        assert r["state_sha"] == stable(r["state"])
    splits = {k:v for task in sorted({r["task"] for r in prefixes}) for k,v in
              group_split(r["unit_id"] for r in prefixes if r["task"]==task).items()}
    attributes = {r["sample_id"]: r for r in load_csv(P39 / "data/pilot_v1_s42_per_endpoint.csv")}
    assert len(attributes) == 1024
    blocks = load(P39_RUN / "generation_receipt.json")["batches"]
    cpu_receipt = load(P39_RUN / "evaluation_receipt.json")
    outputs = defaultdict(list)
    all_rows = []
    rngs = set()
    for out_file in sorted(P39_RUN.glob("B*/*/outcomes.json")):
        rr = load(out_file)
        raw = load(out_file.parent / "raw.json")
        for r, initial in zip(rr, raw, strict=True):
            pid = r["unit_id"]
            pr = manifest[pid]
            side = attributes[r["sample_id"]]
            assert initial["sample_id"] == r["sample_id"] and initial["token_ids"] == r["token_ids"]
            assert side["unit_id"] == pid and r["condition"] == pr["condition"] and r["weight_sha"] == pr["weight_sha"]
            assert (side["reasonable"] == "True") == bool(r["reasonable"])
            arm = r["arm"]
            if arm in ("B1","B2"):
                assert r["token_ids"][:len(pr["ids"])] == pr["ids"] and r["prefix_id"] == pr["prefix_id"]
            else:
                assert r["prefix_id"] is None
            if arm == "B1":
                sid = r["sampling_rng_seed"]
                assert sid not in rngs
                rngs.add(sid)
                assert sid == int(stable(["P39_EBBD_v1", "pilot_v1", 42, pid, "PAIR", r["replicate"]])[:15], 16)
                outputs[pid].append(r)
            r.update(class_id=side["structure_class"] or None, novel=side["novel"] == "True",
                     observed_suffix_positions=int(r["generated_positions"]-r["prefix_positions"]), split=splits[pid])
            assert r["first_eos"] is None or r["token_ids"][r["first_eos"]] == 39
            all_rows.append(r)
    assert len(all_rows) == 1024 and len(outputs) == 128
    assert len({r["sample_id"] for r in all_rows}) == 1024
    for rows in outputs.values():
        rows.sort(key=lambda r: r["replicate"])
        assert [r["replicate"] for r in rows] == [0,1]
    with np.load(track(P39 / "data/geometry_cache/pilot_v1_s42_fingerprints.npz"), allow_pickle=False) as f:
        profile = {k:f[k] for k in ("sample_id","rdf","element","volume")}
    return prefixes, outputs, all_rows, profile, splits, blocks, cpu_receipt


def p38():
    plan = load(P38 / "data/counterfactual_selection.json")
    observations, roles = [], defaultdict(Counter)
    for path in sorted((P38 / "runs/intervention").glob("*/outcomes.json")):
        pairs = load(path)
        initial = load(path.parent / "raw.json")
        for r, source in zip(pairs, initial, strict=True):
            assert r["sample_id"] == source["sample_id"] and r["token_ids"] == source["token_ids"]
            role = r["action_role"]
            roles[r["prefix_id"]][role] += 1
            observations.append({k:r.get(k) for k in ("sample_id","prefix_id","action_role","replicate","action","checkpoint","position",
                                             "task","train_seed","first_eos","worker_cpu_s","status","reasonable","full_reconstruction")})
    assert len(plan["positions"]) == len(roles) and len(observations) == plan["planned_branches"]
    return observations, roles, load(P38 / "data/intervention_receipt.json")


def historical_policy():
    out = load(P56 / "adaptive_inference/cpu.json")
    pick = load(P56 / "adaptive_inference/selected_requests.json")
    track(P56 / "adaptive_inference/budget_curves.csv")
    track(P56 / "src/adaptive.py")
    return out, pick


def preserve_manifest():
    csv_out("manifests/inputs_sha256.csv", [dict(path=k,sha256=v[0],provenance=v[1]) for k,v in sorted(INPUTS.items())])
