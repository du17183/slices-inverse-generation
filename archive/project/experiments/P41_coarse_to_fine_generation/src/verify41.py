"""Offline audit of original identities, grouped statistics and delivered files."""
import re
from collections import Counter

from common41 import *

for record in (HERE/"config/PREREG_SHA256").read_text().splitlines():
    expected,file=record.split(maxsplit=1)
    assert sha(HERE/file)==expected,file
sources=load(DATA/"input_sha256.json")
for file,expected in sources.items():
    assert sha(ROOT/file)==expected,file
labels=read_csv(DATA/"structural_plan_labels.csv")
gids={r["group"] for r in labels}
counts=Counter(r["split"] for r in labels)
assert counts=={"train":1847,"validation":238}
assert len(gids)==2085 and len({r["cif_sha"] for r in labels})==2085
assert all(r["exact_counts"]=="True" and r["invariance"]=="True" for r in labels)
pl=load(DATA/"planner_results.json")
groups=read_csv(DATA/"planner_validation_predictions.csv")
assert len(pl["models"])==17 and len(groups)==17*238
assert {r["group"] for r in groups}=={r["group"] for r in labels if r["split"]=="validation"}
for row in groups:
    p=np.array(json.loads(row["joint_probability"]))
    assert p.shape==(16,) and (p>=0).all() and abs(p.sum()-1)<1e-12
for k,r in pl["models"].items():
    assert sha(HERE/r["checkpoint"])==r["sha256"],k
plans=read_csv(DATA/"oracle_predicted_permuted_plan.csv")
assert len(plans)==len({p["seed"] for p in plans})==128
by={p["group"]:p for p in plans}
for p in plans:
    peer=by[p["permuted_group"]]
    assert p["group"]!=peer["group"] and p["system"]==peer["system"]
    assert p["permuted_density"]==peer["predicted_density"] and p["permuted_n"]==peer["predicted_n"]
end=read_csv(DATA/"closure_historical_endpoints.csv")
assert len(end)==1000 and len({r["sample_id"] for r in end})==1000
cl=load(DATA/"closure_results.json")
drop=set(cl["counts"]["split_shared_train_rows"])
train={r["analysis_group"] for r in end if r["split"]=="historical_train" and r["sample_id"] not in drop}
val={r["analysis_group"] for r in end if r["split"]=="historical_validation"}
assert len(val)==99 and not train.intersection(val)
a=load(DATA/"archived_prefix_plan_diagnostic.json")
assert a["network_calls"]==0 and all(v["n"]==40 for v in a["estimates"].values())
result=load(DATA/"decision.json")
assert result["decision"]=="STOP" and result["gpu_hours"]==0 and result["generation_requests"]==0
assert not result["cpu_gates"]["B_independent_increment"] and not result["cpu_gates"]["C_prefix_closure"]
files=list((HERE/"reports").glob("P41_*"))
assert len(files)==14
for link_path in [f for f in files if f.suffix==".md"]+[HERE/"README.md"]:
    for link in re.findall(r"\]\(([^)]+)\)",link_path.read_text()):
        dst=link.split("#",1)[0]
        if dst and "://" not in dst and dst!="SHA256SUMS":
            assert (link_path.parent/dst).exists(),(link_path,dst)
receipt=dict(status="PASS", frozen_inputs_unchanged=len(sources), frozen_protocol_files=2,
             labelled_crystal_groups=len(gids), cpu_checkpoints_sha_verified=17,
             validation_probability_rows=len(groups), pilot_input_rows=len(plans),
             historical_generated_rows=len(end), historical_nonoverlap_holdout_groups=len(val),
             archived_logit_groups=40, delivery_reports=len(files),gpu_hours=0,new_generations=0)
dump(DATA/"archive_verification.json",receipt)
print(receipt)
