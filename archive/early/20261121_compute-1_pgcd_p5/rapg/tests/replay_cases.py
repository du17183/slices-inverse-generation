"""All frozen real sequences and the P2/P3 boundary receipts."""
import csv
import json
import os
from collections import Counter
import time

from inputs import BANK,GRAMMAR,P1,P2,ROOT,corpus,digest,get_csv,write_csv,write_json
from prefix_parser import Parser,Terminator
from safe_pruning import ARMS,rejects_candidate
from periodic_graph_validator import parse_text
from common_policy import CommonPolicyPrefix,EndpointPolicy
from reserve_prefix import ReserveState
from prefix_state_machine import TokenSchema

shared=Terminator()
start=time.monotonic()


def endpoint_matches(text,horizon):
    # Endpoint source is independent of P5's incremental acceptor and graph certificates.
    if not text or "<" in text.split() or len(text.split())>horizon:
        return False
    try:
        g=parse_text(text)
        keys={min((u,v,t),(v,u,tuple(-k for k in t))) for u,v,t in g.edges}
        if len(keys)!=len(g.edges) or {i for e in g.edges for i in e[:2]}!=set(range(len(g.symbols))):
            return False
    except (ValueError,KeyError,IndexError):
        return False
    return shared.native(text)


def replay(source, words,horizon,known_endpoint=None, tag=""):
    text=" ".join(words)
    terminal=shared if known_endpoint is None else type(
        "ReceiptTerminator",(),{"accepts":lambda self,s:s.phase=="edge" and len(s.covered)==len(s.nodes)
                              and " ".join(s.words)==text and known_endpoint})()
    expected=endpoint_matches(text,horizon) if known_endpoint is None else known_endpoint
    p=Parser(GRAMMAR,terminal,horizon)
    if expected and len(words)<horizon:
        words=words+["<"]
    first={}
    gram=None
    count=0
    for i,word in enumerate(words):
        if word not in p.content_candidates() and word!="<":
            gram=(i,word,p.state.phase)
            break
        if word=="<":
            if not p.can_finish():
                gram=(i,word,p.state.phase)
                break
        else:
            for arm in ARMS:
                if arm in first:
                    continue
                why=rejects_candidate(p,word,arm)
                if why:
                    first[arm]=(i,why,word)
        p.append(word,known_legal=True); count+=1
    actual=not gram and (p.state.phase=="closed" or p.can_finish())
    return dict(id=source,scope=tag,sha256=digest(text),horizon=horizon,oracle_terminal=expected,
                shared_terminal=actual,shared_grammar_first=json.dumps(gram),accepted_prefix_tokens=count,
                **{f"{k}_first":json.dumps(first.get(k)) for k in ARMS},
                any_false_prune=bool(expected and (not actual or first)))


real = corpus()
all_real=[replay(ident,txt.split(),415,True,"P1 sealed native strict") for ident,txt,_ in real]
write_csv(ROOT/"replay/valid_prefix_replay.csv",all_real)
assert not any(r["any_false_prune"] for r in all_real)
print(len(all_real),sum(r["accepted_prefix_tokens"] for r in all_real),flush=True)
# Independently refresh official checker and compare P2/P5 common EOS on fixed
# seeded corpus entries. The full corpus uses the positive native receipts.
samples=sorted(real,key=lambda row:digest("rapg-check:"+row[0]))[:64]
vocab=set(GRAMMAR.elements)|set(GRAMMAR.labels)|set(GRAMMAR.indices)|{"<",">"}|{w for part in GRAMMAR.header_next.values() for w in part}
prior=TokenSchema(vocab)
validator_rows=[]
for name,text,_ in samples:
    c=CommonPolicyPrefix(GRAMMAR,EndpointPolicy(0,shared.native),"A1")
    p=Parser(GRAMMAR,shared)
    for t in text.split():
        assert (t in c.state.allowed(415-len(c.words))) == (t in p.content_candidates())
        assert (t in c.allowed()) == (not rejects_candidate(p,t,"A1"))
        p.append(t,known_legal=True);c.append(t)
    assert c.endpoint.accepts(c)==p.can_finish() and p.can_finish()
    validator_rows.append(name)
# P2 exact fixtures from their saved, hash-verified generator. Its replay
# callback is replaced solely to receive original tokens, not to rerun P2.
import test_common_policy as previous
p2_cases=[]
previous.native_m1=lambda text:{}
previous.replay=lambda case,words,endpoint,horizon,expected,bucket,details=None: p2_cases.append(
    (case,words,horizon,expected,bucket))
previous.run()
stored={r["id"]:r for r in map(json.loads,(P2/"results/prefix_cases.jsonl").read_text().splitlines())}
assert len(p2_cases)==len(stored)==158
bounds=[]
for case,words,horizon,original_outcome,bucket in p2_cases:
    assert digest(" ".join(words))==stored[case]["text_sha256"] and horizon==stored[case]["horizon"]
    bounds.append(replay(case,words,horizon,tag=bucket))
    bounds[-1]["P2_endpoint_expectation"]=original_outcome
actual_old={r["candidate_id"]:r["SLICES"].strip() for r in get_csv(BANK/"p16_20261120/results/p16/B_samples/samples.csv")}
example_path=BANK/"upstream/MatterGPT/1_train_generate/test_slices.py"
import ast
t=next(n for n in ast.parse(example_path.read_text()).body if isinstance(n,ast.Assign)
       and isinstance(n.targets[0],ast.Name) and n.targets[0].id=="slices")
actual_old["official_test_slices_literal"]=ast.literal_eval(t.value).strip()
for r in map(json.loads,(P2/"results/archive_cases.jsonl").read_text().splitlines()):
    text=actual_old[r["id"]]
    assert digest(text)==r["text_sha256"]
    bounds.append(replay(r["id"],text.split(),415,tag="P2 archived"))
p3=ROOT.parent/"20261121_compute-1_pgcd_p3"
row=json.loads((p3/"audit/production_horizon_counterexample.json").read_text())
text=row["source"]
assert len(text.split())==413 and digest(text)==row["sha256"]
bounds.append(replay("P3_R0_413",text.split(),415,tag="original rank-0 witness"))
# Smaller real-CIF alternative rank graphs from the P3 identity-verified receipts.
records=json.loads((p3/"audit/rank_gate.json").read_text())["cases"]
for row in records:
    code=row["case"]
    if code in ("original_train_line_280","K4_zero_periodic_voltage_rank") or row["rank"]>=3:
        continue
    bounds.append(replay(code,row["text"].split(),415,tag="P3 ranked controls"))
# Contrasting raw historic M1 on precise shared-valid examples.
witnesses=[("P3_R0_413",text),next((i,s) for i,s,_ in real if i=="train:280")]
for ident,words in witnesses:
    m=ReserveState(prior)
    problems=[]
    for i,word in enumerate(words.split()+["<"]):
        if word not in m.allowed(415-i):
            problems.append({"index":i,"word":word,"phase":m.phase})
            break
        m.accept(word)
    write_json(ROOT/f'replay/raw_M1_{ident.replace(":","_")}.json',
               {"scope":"separate historic/native policy","case":ident,"rejections":problems})
write_csv(ROOT/"replay/boundary_replay.csv",bounds)
write_json(ROOT/"replay/summary.json",{"real_count":len(all_real),
         "real_content_and_EOS_token_checks":sum(r["accepted_prefix_tokens"] for r in all_real),
         "P2_common_EOS_and_A1_resampled_traces":validator_rows,"boundary_total":len(bounds),
         "under_common_terminal":sum(r["oracle_terminal"] for r in bounds),
         "failures":[r for r in all_real+bounds if r["any_false_prune"]],
         "elapsed_s":time.monotonic()-start})
assert not any(r["any_false_prune"] for r in bounds)
