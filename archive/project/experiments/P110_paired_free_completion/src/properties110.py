"""Identical local ALIGNN formation-energy and band-gap inference for both views."""
from concurrent.futures import ProcessPoolExecutor
import math
import os
import sys
import time
from io110 import *

def setup():
    global MODELS, META, CONF
    import torch
    torch.set_num_threads(1)
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    repo=E/"P76_bidirectional_structure_property_mattergpt"
    sys.path.insert(0,str(repo/"src"))
    from alignn_eval import load_asset
    old=read(repo/"evaluators/alignn_runtime_identity.json")
    assets={k:load_asset(k) for k in ("ALIGNN_eform","ALIGNN_gap")}
    MODELS={k:v[0] for k,v in assets.items()}
    META={k:{q:v[3][q] for q in ("weights_sha","archive_sha","config_sha")} for k,v in assets.items()}
    assert all(META[k][q]==old[k][q] for k in META for q in META[k])
    fields=("cutoff","max_neighbors","neighbor_strategy","atom_features","use_canonize")
    CONF={f:assets["ALIGNN_eform"][1][f] for f in fields}
    assert CONF=={f:assets["ALIGNN_gap"][1][f] for f in fields}

def job(r):
    import torch
    from pymatgen.core import Structure
    from alignn.graphs import Graph
    from jarvis.core.atoms import Atoms
    out=dict(cif_sha256=r["cif_sha256"],structure_sha256=r["structure_sha256"],eform=None,gap=None,
             eform_error=None,gap_error=None,identity=META)
    assert sha(r["cif"])==r["cif_sha256"] and sha(r["structure_json"])==r["structure_sha256"]
    st=Structure.from_dict(read(r["structure_json"]))
    atoms=Atoms(lattice_mat=st.lattice.matrix,coords=st.frac_coords,
                elements=[site.specie.symbol for site in st],cartesian=False)
    try:
        g,lg=Graph.atom_dgl_multigraph(atoms,**CONF,compute_line_graph=True)
        lat=torch.tensor(atoms.lattice_mat)
    except (ValueError,RuntimeError,TypeError,KeyError,IndexError,ArithmeticError) as e:
        return out|dict(eform_error=repr(e),gap_error=repr(e))
    for k in ("eform","gap"):
        try:
            with torch.inference_mode():value=float(MODELS["ALIGNN_"+k]([g,lg,lat]).reshape(-1).item())
            if not math.isfinite(value):raise ValueError("Nonfinite prediction")
            out[k]=value
        except (ValueError,RuntimeError,TypeError,KeyError,IndexError,ArithmeticError) as e:
            out[k+"_error"]=repr(e)
    assert not torch.cuda.is_initialized()
    return out

def main(scope):
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    data=read(D/scope/"endpoint_records.json")
    jobs={r["geometry"]["structure_sha256"]:r["geometry"] for r in data if r["geometry"]["valid"]}
    if not jobs:raise ValueError("No valid endpoints")
    began=time.monotonic()
    done={}
    folder=D/scope/"alignn"
    folder.mkdir()
    with ProcessPoolExecutor(max_workers=6,initializer=setup) as ex:
        for i,result in enumerate(ex.map(job,jobs.values(),chunksize=1),1):
            done[result["structure_sha256"]]=result
            save(folder/(result["structure_sha256"]+".json"),result)
            if i%40==0:print(scope,"ALIGNN",i,len(jobs),time.monotonic()-began,flush=True)
    save(D/scope/"property_records.json",[r|dict(property=done.get(r["geometry"]["structure_sha256"]) if
            r["geometry"]["valid"] else None) for r in data])
    _,ex=next(iter(done.items()))
    save(D/scope/"property_receipt.json",dict(seconds=time.monotonic()-began,jobs=len(jobs),input=len(data),
         identities=ex["identity"],finite_eform=sum(r["eform"] is not None for r in done.values()),
         finite_gap=sum(r["gap"] is not None for r in done.values())))
if __name__=="__main__":main(sys.argv[1])
