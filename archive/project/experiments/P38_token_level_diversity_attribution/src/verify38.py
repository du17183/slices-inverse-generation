"""Validate deliverable completeness, source identities, token archives and all branches."""
import ast
from collections import Counter
from pathlib import Path
import re

import numpy as np

from core38 import DATA,EOS,HERE,ROOT,RUN,digest,dump,read,stream
from readout28 import decode_completion


def main():
    sources=read(DATA/"historical_lock.json")
    for name,want in sources["frozen_sources"].items():
        assert digest(ROOT/name)==want
    for row in sources["checkpoints"].values():
        assert digest(Path(row["checkpoint"]))==row["sha256"]
    known={v["sample_id"]:v for v in stream(DATA/"request_manifest.jsonl.gz")}
    assert len(known)==1800
    proof=read(DATA/"replay_receipt.json")["batches"]
    assert len(proof)==54
    checked=Counter()
    for m in proof:
        raw=HERE/m["path"]
        assert digest(raw)==m["sha256"]
        ev=list(stream(DATA/"events"/m["arm"]/f"{m['block']}.jsonl.gz"))
        with np.load(raw,allow_pickle=False) as tape:
            assert len(ev)==m["stored_positions"]==len(tape["logits"])
            assert all(x["sample_id"] in known for x in ev)
            idx=np.arange(len(ev))
            action=np.array([r["token_id"] for r in ev])
            np.testing.assert_array_equal(tape["token_ids"],action)
            if m["arm"]=="C2":
                assert tape["legal"][idx,action].all() and (tape["p2"][idx,action]>0).all()
            else:
                assert (tape["p0"][idx,action]>0).all()
            checked.update({m["arm"]:len(ev)})
    expected=read(DATA/"counterfactual_selection.json")
    actual=read(DATA/"intervention_receipt.json")
    branches=set()
    joins={r["prefix_id"]:r for r in expected["positions"]}
    summary=read(DATA/"counterfactual_analysis.json")
    truth={}
    for p in actual["events"]:
        raw=HERE/p["raw"]
        assert p["raw_sha"]==digest(raw)
        assert p["same_probability_support"]==p["support_checks"]
        out={r["sample_id"]:r for r in read(raw.parent/"outcomes.json")}
        for row in read(raw):
            sample=row["sample_id"]
            assert sample not in branches
            branches.add(sample)
            target=joins[row["prefix_id"]]
            step=target["position"]
            assert row["cf_seed"]==target["seeds"][row["replicate"]]
            assert row["weight_sha"]==sources["checkpoints"][row["checkpoint"]]["sha256"]
            assert row["action"]==row["token_ids"][step]
            assert row["action"] in [target["reference"],*target["alternatives"]]
            assert row["token_ids"]==out[sample]["token_ids"]
            body,e,status=decode_completion(row["token_ids"])
            assert (body or "",e,status)==(row["slices"],row["first_eos"],row["readout_status"])
            if out[sample]["full_reconstruction"]:
                assert (Path(out[sample]["evidence_dir"])/out[sample]["structure_json"]).is_file()
            truth[sample]=out[sample]["reasonable"]
        assert len(out)==p["requests"]
    assert len(branches)==expected["planned_branches"]==summary["total_branches"]
    assert sum(truth.values())==summary["reasonable"]
    md=(HERE/"config/user_protocol.md").read_text()
    reports=set(re.findall(r"reports/P38_\w+\.(?:md|csv)",md))
    assert len(reports)==10
    for p in reports:
        assert (HERE/p).stat().st_size>0
    for p in (HERE/"src").glob("*.py"):
        ast.parse(p.read_text(),filename=str(p))
    for p in (HERE/"README.md",*sorted((HERE/"reports").glob("*.md"))):
        for target in re.findall(r"\]\(([^)]+)\)",p.read_text()):
            if target.startswith(("https://","http://","#")):
                continue
            target_path=(p.parent/target.split("#",1)[0]).resolve()
            if target_path not in (HERE/"SHA256SUMS",DATA/"validation.json"):
                assert target_path.exists(),(p,target)
    result=dict(reports=len(reports),source_checkpoints=len(sources["checkpoints"]),replay_tokens_249000=
         sum(r["exact_tokens"] for r in proof),valid_prefixes=dict(checked),requests=len(known),
         verified_interventions=len(branches),reasonable=sum(truth.values()),failure_count=len(truth)-sum(truth.values()),
         shared_action_support_all=True,decision=read(DATA/"decision.json")["decision"])
    dump(DATA/"validation.json",result)
    print(result,flush=True)


if __name__=="__main__":
    main()
