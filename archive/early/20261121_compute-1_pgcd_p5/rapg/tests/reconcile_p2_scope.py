"""Separate P2 graph-only test contracts from the common native endpoint."""
from collections import Counter
import json

from common_policy import CommonPolicyPrefix, EndpointPolicy
from inputs import GRAMMAR, P2, ROOT, digest, get_csv, write_csv, write_json
from prefix_parser import Terminator
import test_common_policy as frozen

native = Terminator()
generated = []
frozen.native_m1 = lambda text: {}
frozen.replay = lambda case, words, endpoint, cap, expected, bucket, details=None: (
    generated.append((case, words, endpoint, cap, expected, bucket)))
frozen.run()
receipts = {
    row["id"]: row for row in map(json.loads, (P2 / "results/prefix_cases.jsonl").read_text().splitlines())
}
p5 = {row["id"]: row for row in get_csv(ROOT / "replay/boundary_replay.csv")}
rows = []
for case, words, historical, cap, expected, bucket in generated:
    text = " ".join(words)
    assert digest(text) == receipts[case]["text_sha256"]
    rank_neutral = CommonPolicyPrefix(GRAMMAR, EndpointPolicy(0, native.native), "A0", cap)
    for token in words:
        remaining = cap - len(rank_neutral.words)
        if token == "<" or remaining <= 0 or token not in rank_neutral.state.allowed(remaining):
            actual = False
            break
        rank_neutral.append(token)
    else:
        actual = rank_neutral.endpoint.accepts(rank_neutral)
    p5_accepts = p5[case]["shared_terminal"] == "True"
    row = dict(id=case, bucket=bucket, original_minimum_voltage_rank=historical.minimum_rank,
               original_uses_native=historical.native_check is not None,
               P2_original_expectation=expected, P2_rank_neutral_native=actual,
               P5_rank_neutral_native=p5_accepts, same_endpoint_replay=actual == p5_accepts)
    rows.append(row)
summary = {
    "P2_cases":len(rows),
    "direct_common_endpoint_mismatches":sum(not row["same_endpoint_replay"] for row in rows),
    "different_original_expected_vs_common_native":sum(
        row["P2_original_expectation"] != row["P2_rank_neutral_native"] for row in rows),
    "different_original_cases_by_bucket":dict(Counter(
        row["bucket"] for row in rows
        if row["P2_original_expectation"] != row["P2_rank_neutral_native"])),
    "different_original_cases_using_native":sum(
        row["P2_original_expectation"] != row["P2_rank_neutral_native"] and row["original_uses_native"]
        for row in rows),
}
write_csv(ROOT / "replay/p2_scope_reconciliation.csv", rows)
write_json(ROOT / "replay/p2_scope_reconciliation_summary.json", summary)
print(json.dumps(summary, indent=2), flush=True)
assert len(rows) == 158 and summary["direct_common_endpoint_mismatches"] == 0
