"""Independent input files outside the P1 replay corpus. No model or reconstruction."""
from collections import Counter
import ast

from test_common_policy import (
    COUNTS, FACTORS, GRAMMAR, ROOT, UP, EndpointPolicy, check, csv, failures, graph_state,
    json, native_check, native_m1, parse_text, replay, results,
)

existing = set()
for split in ("train", "val"):
    with (UP / f"0_dataset/{split}_data.csv").open() as f:
        existing.update(r["SLICES"].strip() for r in csv.DictReader(f))
bank = UP.parent.parent
path = bank / "p16_20261120/results/p16/B_samples/samples.csv"
with path.open() as f:
    rows = list(csv.DictReader(f))
screen = Counter()
kept = Counter()
seen = set(existing)
for row in rows:
    group = row["arm"]
    if group not in {"Base", "Reserve"} or kept[group] >= 6:
        continue
    text = row["SLICES"].strip()
    words = text.split(" ")
    if not text or text in seen or len(words) > 415:
        screen["empty_duplicate_or_too_long"] += 1
        continue
    if set(words) - set(GRAMMAR.indices) - set(GRAMMAR.elements) - set(GRAMMAR.translations) - {
        token for vals in GRAMMAR.header_next.values() for token in vals
    } or not native_check(text):
        screen["out_of_vocab_or_native_reject"] += 1
        continue
    graph = parse_text(text)
    stats = graph_state(graph.symbols, graph.edges)
    seen.add(text)
    kept[group] += 1
    replay(row["candidate_id"], words, EndpointPolicy(3, native_check), 415, True,
           "historical_samples_outside_P1", {"source": str(path), "arm": group,
           "rank": stats["periodic_rank"], "components": stats["components"],
           "native_m1": native_m1(text)})
check("archive_target_per_arm", kept == {"Base": 6, "Reserve": 6}, dict(kept))
sample_file = UP / "1_train_generate/test_slices.py"
assignment = next(node for node in ast.parse(sample_file.read_text()).body
                  if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                  and node.targets[0].id == "slices")
example = ast.literal_eval(assignment.value).strip()
check("official_example_strict", native_check(example), str(sample_file))
replay("official_test_slices_literal", example.split(), EndpointPolicy(3, native_check),
       415, True, "code_fixture", {"source": str(sample_file), "source_line": assignment.lineno,
       "also_in_P1_csv": example in existing})
with (ROOT / "results/archive_cases.jsonl").open("x") as f:
    for row in results:
        f.write(json.dumps(row) + "\n")
summary = {"outside_P1_archived_cases": dict(kept), "screen": dict(screen),
           "checks": dict(COUNTS), "failures": failures, "gpu_used": False, "models_called": 0}
with (ROOT / "results/archive_summary.json").open("x") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
if failures:
    raise SystemExit(1)
