"""Create static input identities and validate the delivered contract and ledgers."""
from collections import Counter
from pathlib import Path
import re

from common73 import *


def source_receipt():
    files = [
        ROOT/"p15_20261122/src/constraints.py",
        ROOT/"p15_20261122/src/infer.py",
        ROOT/"scripts/evaluate.py",
        ROOT/"scripts/audit_graph_rejects.py",
        ROOT/"repositories/SLICES-v4.0.2/src/slices/core.py",
        ROOT/"repositories/SLICES-v4.0.2/src/slices/tobascco_net.py",
        ROOT/"repositories/SLICES-v4.0.2/src/slices/relax_backends.py",
        E/"P17_cross_attention/src/structure_eval.py",
        E/"P30_constrained_curriculum/src/mask30.py",
        E/"P30_constrained_curriculum/src/sample30.py",
        E/"P43_structured_sequence_research/reports/P43_event_representation_audit.md",
        E/"P62_serialization_marginal_likelihood/src/reconstruct62.py",
        P55/"src/masks55.py", P57/"tests/contracts.py",
        P55/"reports/P55_decision.md", P57/"reports/P57A_c2_branch_rollback.md",
        P71/"src/generate71.py", P71/"src/reconstruct71.py", P71/"src/geometry71.py",
        P71/"manifests/input_lock.json", P71/"manifests/formal_freeze.json",
        P71/"reconstruction/receipt.json", P71/"geometry/StructureMatcher_pairs.json.gz",
        P72/"src/audit72.py", P72/"structure_identity/request_lineage.csv",
        P72/"structure_identity/natural_catalogue.json", P72/"structure_identity/arms.json",
        P72/"structure_identity/E3_request_aliases.csv", P72/"structure_identity/CIF_index.csv",
        P72/"historical_audit/P71_natural_generation.jsonl.gz",
        P72/"historical_audit/P71_natural_outcomes.jsonl.gz",
    ]
    pgcd = ROOT.parent/"experiments/20261121_compute-1_pgcd_p5/reports/P5_GO_STOP_Decision.md"
    write("source_audit/source_lock.json", dict(project_sources=[archive(p) for p in files],
          related_archived_method=dict(path=str(pgcd), sha256=sha(pgcd)),
          source_mode="read-only archived sources and run receipts"))
    write("c2_state_machine/schema.json", dict(
        position="Zero-based sampled token index after BOS. State is before token consumption.",
        r="415 minus position, EOS included in feasibility cost.",
        snapshot="Sorted legal ids, phase, header, active endpoints, coverage bitset and incidence counts.",
        reconstruction="Within request accumulate node_declaration and committed_directed_edge. Edge keeps direction and all three integer label components as -o+.",
        file="prefix_replay/C2_states.jsonl.gz",
        terminal_rule="C2 first allowed EOS from a covered completed-edge phase. Ended padding is outside the stored replay.",
        separate_domains=["original_C2_EOS", "original_native_graph_checker", "historical_reconstruction_backend"]))


def validate():
    protocol = (H/"manifests/user_protocol.md").read_text()
    targets = re.findall(r"^\d+\. `(reports/P73_[^\x60]+)`$",protocol,re.M)
    assert len(targets)==24, targets
    extra = {"reports/P73_per_request_failure_attribution.csv","reports/P73_failure_stage_statistics.csv"}
    assert all((H/p).stat().st_size > 0 for p in set(targets)|extra)
    s=(H/"reports/P73_final_decision.md").read_text()
    assert [int(x) for x in re.findall(r"^(\d+)\. ",s,re.M)]==list(range(1,26))
    for md in [H/"README.md",*sorted((H/"reports").glob("*.md"))]:
        for path in re.findall(r"\]\(([^)]+)\)",md.read_text()):
            value=path.split("#")[0]
            if "://" not in value and value!="SHA256SUMS":
                assert (md.parent/value).is_file(), (md,path)

    rows=read(H/"failure_funnel/request_records.json")
    assert len({x["sample_id"] for x in rows})==3000
    assert Counter(x["arm"] for x in rows)=={"C0":1500,"C2":1500}
    c2=[x for x in rows if x["arm"]=="C2"]
    assert Counter(x["first_failure"] for x in c2)=={"PASS":1247,"S1":34,"S4":44,"S5":161,"S6":11,"S7":3}
    assert Counter(x["S3"] for x in c2)=={"PASS":1466,"INCOMPLETE_NO_EOS":34}
    assert Counter(x["S8"] for x in c2)=={"NO_ENDPOINT":253,"UNIQUE_REPRESENTATIVE":1237,"E3_DUPLICATE":10}
    assert sum(x["cif"] is not None for x in rows)==1752
    pairs = csv_read(H/"paired_analysis/pairs.csv")
    assert len({r["request_id"] for r in pairs})==1500
    assert len({r["group"] for r in pairs})==135
    assert Counter(x["pair_type"] for x in pairs)=={"BOTH_OK":498,"C0_ONLY":2,"C2_ONLY":749,"BOTH_FAILED":251}
    assert len(csv_read(H/"statistics/group_bootstrap.csv"))==4000
    assert len(read(H/"feasibility_verifier/per_failed_request.json"))==253

    per_state = Counter()
    for t in lines(H/"prefix_replay/C2_states.jsonl.gz"):
        sid=t["sample_id"]
        assert t["t"]==per_state[sid]
        assert t["remaining"]==WINDOW-t["t"] and t["token"] in t["legal_ids"]
        per_state[sid]+=1
    assert set(per_state)=={x["sample_id"] for x in c2}
    assert sum(per_state.values())==305021
    print("PASS 24 numbered reports, 2 additional CSVs, 25 final answers and internal links")
    print("PASS 3000 raw requests, 1500 pairs, 1752 CIF, 253 classified C2 failures, 305021 C2 states and 4000 bootstrap draws")


if __name__=="__main__":
    check_cpu()
    source_receipt()
    validate()
