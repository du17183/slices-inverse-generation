"""Check A on real archived graphs and on injected invalid basis returns."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from slices.core import SLICES
from slices.tobascco_net import Net

r=Path(__file__).resolve().parents[1]
p=r.parent/"p15_20261120/results/p15"
old={x["candidate_id"]:x for x in json.loads((r.parent/"results/baseline/graph_audit/generation_diagnostics.json").read_text())}
p15=list(csv.DictReader((p/"rule_comparison_gpu/unified_metrics.csv").open()))
controls=json.loads((p/"checker_control_manifest.json").read_text())
fail=[x for x in p15 if x["arm"]=="M1" and x["status"] in ("RULE_DEAD_END","BUDGET_INCOMPLETE")]
assert len(fail)==4
rows=[]
for kind,d in ([("p0_native_failure",old[i]) for i in ("SP-0618","SP-0677","SP-0965")]
               + [("valid_cif_control",c) for c in controls]+[("p15_budget_failure",x) for x in fail]
               +[("p15_native_failure",next(x for x in p15 if x["candidate_id"]=="M1-0084"))]):
    parser=SLICES(relax_model="none")
    sid=d["candidate_id"]
    row=dict(candidate_id=sid,kind=kind)
    text=d["SLICES"]
    row["patched_gate"]=bool(parser.check_SLICES(text,4))
    row["policies_expected"]=kind=="valid_cif_control"
    try:
        parser.from_SLICES(text,4)
        e,v=parser.convert_graph()
        net=Net(e,dim=3)
        net.voltage=v
        net.simple_cycle_basis()
        row["native_return"]=int(net.get_lattice_basis())
        raw=net.lattice_basis
        row["native_shape"]=str(np.asarray(raw).shape)
        row["native_voltage_product"]=str(np.asarray(raw)@v) if raw is not None else ""
        net.require_lattice_basis()
        row["patched_basis"]=True
    except Exception as exc:
        row["patched_basis"]=False
        row["error"]=f"{type(exc).__name__}: {exc}"
    if kind in ("p0_native_failure","valid_cif_control","p15_native_failure"):
        try:
            parser.SLICES2structure(text)
            row["decode_outcome"]="EMBEDDING_RETURNED"
        except Exception as exc:
            row["decode_outcome"]=f"{type(exc).__name__}: {exc}"
    row["pass"]=row["patched_gate"]==row["policies_expected"]
    if kind!="p15_budget_failure":
        row["pass"]=row["pass"] and row["patched_basis"]==row["policies_expected"]
        row["pass"]=row["pass"] and ((row["decode_outcome"]=="EMBEDDING_RETURNED")==row["policies_expected"])
    rows.append(row)
for label,status,basis,expected in (
    ("return_none",None,np.eye(3),False),("negative_return",-1,np.eye(3),False),
    ("missing_matrix",1,None,False),("empty_matrix",1,np.array([]),False),
    ("rank_deficient",1,np.diag([1,1,0]),False),("nonfinite",1,np.ones((3,3))*np.nan,False),
    ("wrong_volume",1,2*np.eye(3),False),("valid_pcu",1,np.eye(3),True),
):
    obj=SimpleNamespace(get_lattice_basis=lambda:status,lattice_basis=basis,voltage=np.eye(3,dtype=int),ndim=3)
    row=dict(candidate_id=label,kind="synthetic_return_contract",native_return=status,policies_expected=expected)
    try:
        Net.require_lattice_basis(obj)
        row["patched_basis"]=True
    except ValueError as exc:
        row.update(patched_basis=False,error=str(exc))
    row["pass"]=row["patched_basis"]==expected
    rows.append(row)
with (r/"results/p16/lattice_basis_tests.csv").open("x",newline="") as f:
    writer=csv.DictWriter(f,list(dict.fromkeys(k for q in rows for k in q)))
    writer.writeheader()
    writer.writerows(rows)
print("A",sum(q["pass"] for q in rows),len(rows))
assert all(q["pass"] for q in rows)
