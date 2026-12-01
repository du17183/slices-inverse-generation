"""CPU checks on routing, probability conservation, serialization and historical alignment."""
import gzip
import json

import torch
import torch.nn.functional as F
from constraints import Grammar, State

from heads35 import Head, NODE_IDS, TAU_IDS
from syntax35 import HERE, P26, ROOT, STOI, VOCAB, WINDOW, DESIGN, native_records, parse, serialize, state_query, read_records


def run():
    torch.set_num_threads(2)
    torch.manual_seed(3501)
    grammar = Grammar(STOI)
    checks = {}
    sample = "Na Cl O 0 0 +oo 0 1 o+o 0 1 o+o 1 2 ooo".split()
    header, atoms, edges = parse(sample, grammar)
    checks["self_loop_duplicate_preserved"] = serialize(header,atoms,edges) == sample and native_records(
        grammar,sample) == (atoms,edges) and len(set(edges)) < len(edges)
    state = State(grammar)
    state.append("Na")
    route, mask = state_query(state,WINDOW-1)
    checks["first_endpoint_and_atom_share_prefix"] = route == 1 and STOI["0"] in mask and STOI["Cl"] in mask
    checks["eos_rejected_before_cover"] = STOI["<"] not in mask
    for word in "Cl 0 1 ooo".split():
        state.append(word)
    route, mask = state_query(state,WINDOW-5)
    checks["next_endpoint_and_eos_share_prefix"] = route==1 and STOI["<"] in mask and STOI["0"] in mask
    scarce = State(grammar)
    for word in "Na Cl O 0 1 ooo".split():
        scarce.append(word)
    route, mask = state_query(scarce,3)
    scarce.append("0")
    _, tight_v = state_query(scarce,2)
    checks["budget_constrains_second_endpoint"] = (
        route == 1 and STOI["0"] in mask and tight_v == [STOI["2"]])
    rng = torch.Generator().manual_seed(44)
    h = torch.randn(1,4,64,generator=rng)
    nodes = torch.randn(1,20,64,generator=rng)
    weights = torch.randn(len(VOCAB),64,generator=rng)*.03
    routes = torch.tensor([[0,1,2,3]])
    legal = torch.zeros(1,4,len(VOCAB),dtype=torch.bool)
    legal[0,0,STOI["Na"]] = True
    legal[0,1,NODE_IDS[:3]+[STOI["<"]]] = True
    legal[0,2,NODE_IDS[:3]] = True
    legal[0,3,TAU_IDS] = True
    vis = torch.tensor([[0,3,3,3]])
    committed = torch.tensor([[[-1,-1],[-1,-1],[2,-1],[2,1]]])
    h3=Head("H3",weights)
    before=F.linear(h,weights)
    after=h3(h,nodes,routes,legal,committed,vis)
    role = torch.zeros_like(legal)
    role[0,1,NODE_IDS[:3]] = True
    role[0,2,NODE_IDS[:3]] = True
    role[0,3,TAU_IDS] = True
    checks["unreplaced_logits_exact"] = bool(torch.equal(after[~role],before[~role]))
    def error(a,b):
        return float((a-b).abs().max())
    conserve=error((after.softmax(-1)*role).sum(-1),(before.softmax(-1)*role).sum(-1))
    checks["role_mass_conserved"] = conserve < 1e-6
    future_nodes = nodes.clone()
    future_nodes[:,3:] = 40
    checks["future_keys_do_not_enter_scores"] = bool(torch.equal(
        h3(h,future_nodes,routes,legal,committed,vis),after))
    different=committed.clone()
    different[0,2,0] = 1
    checks["V_depends_on_committed_U"] = error(h3(h,nodes,routes,legal,different,vis)[0,2],after[0,2])>1e-5
    different[0,3,1]=0
    checks["tau_depends_on_committed_V"] = error(h3(h,nodes,routes,legal,different,vis)[0,3],after[0,3])>1e-5
    def rejects(set_,choice):
        try:
            h3(h,nodes,routes,set_,choice,vis)
        except ValueError:
            return True
        return False
    different[0,2,0] = 3
    bad = legal.clone()
    bad[0,1,NODE_IDS[3]]=True
    checks["future_selected_endpoint_rejected"] = rejects(legal,different)
    checks["undeclared_candidate_rejected"] = rejects(bad,committed)
    checks["empty_routed_support_rejected"] = rejects(legal & ~(routes == 2)[...,None],committed)
    checks["H0_original_logits_exact"] = bool(torch.equal(
        Head("H0",weights)(h,nodes,routes,legal,committed,vis),before))
    checks["H0fit_H1_H4_initialize_equivalently"] = all(
        error(Head(a,weights)(h,nodes,routes,legal,committed,vis),before)<1e-6
        for a in ("H0-fit","H1","H4"))
    oracle = ROOT/"experiments/P19_legal_endpoint_loss/data/full_endpoint_metadata.jsonl.gz"
    p19 = {}
    with gzip.open(oracle,"rt") as f:
        for line in f:
            row = json.loads(line)
            identifier = row["split"],row["group"],row["t"]
            if identifier in p19:
                raise ValueError("duplicate endpoint key in P19")
            p19[identifier]=row
    stats={"train":{"same":0,"mismatch":0,"missing":0},"val":{"same":0,"mismatch":0,"missing":0}}
    mismatches = []
    idx={token_id:i for i,token_id in enumerate(NODE_IDS)}
    for split in stats:
        for row in read_records(split):
            for event in row["features"]:
                if event["role"] not in (1,2):
                    continue
                key=(split,row["group"],event["pos"])
                if key not in p19:
                    stats[split]["missing"]+=1
                    continue
                old = p19[key]
                expected = event["role"],event["id"],sum(
                    1<<idx[t] for t in event["candidates"] if t in idx)
                seen=old["role"],old["gold_id"],old["mask_bits"]
                stats[split]["same" if expected == seen else "mismatch"]+=1
                if expected != seen:
                    mismatches.append(key)
    checks["p19_overlap_candidate_identity"] = all(not r["mismatch"] and not r["missing"] for r in stats.values())
    receipt=dict(checks=checks,max_role_mass_error=conserve,p19=stats,p19_count=len(p19),
                 mismatches=mismatches)
    (HERE/"data/contract_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt,indent=2),flush=True)
    if not all(checks.values()):
        raise SystemExit("CPU contract failed")


if __name__=="__main__":
    run()
