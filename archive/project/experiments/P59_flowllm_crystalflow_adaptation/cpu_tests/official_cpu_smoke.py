"""Pinned author math modules and one author CSP model output on CPU."""
import argparse
import csv
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import socket
import time
import traceback

import numpy as np
import torch

from periodic_pair import restore_cif_order

H=Path(__file__).resolve().parents[1]
O=H/"official_repositories"


def sha(p):
    out=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            out.update(block)
    return out.hexdigest()


def receipt(name,data):
    with (H/"data_audit"/f"{name}.json").open("w") as f:
        json.dump(data,f,indent=2,allow_nan=False)


def attempt_import(name):
    try:
        m=importlib.import_module(name)
        return str(m.__file__)
    except Exception as exc:
        print(f"IMPORT {name}: {exc}",flush=True)
        return {"error":repr(exc),"traceback":traceback.format_exc()}


def author_math():
    from pymatgen.core import Lattice
    torch.set_num_threads(1)
    modules={}
    for name in ("manifm.solvers","flowmm.rfm.manifolds.flat_torus","flowmm.rfm.manifolds.lattice_params",
                 "flowmm.model.model_pl","diffcsp.common.data_utils"):
        modules[name]=attempt_import(name)
    paths={
        "torus":O/"flowmm/src/flowmm/rfm/manifolds/flat_torus.py",
        "solver":O/"riemannian-fm/manifm/solvers.py",
        "crystalflow_lattice":O/"CrystalFlow/diffcsp/common/data_utils.py",
    }
    # Use exact source definitions when an unrelated network/loader import blocks
    # the full parent module. This path is strictly a numerical unit test.
    import math
    class_math={}
    if isinstance(modules["flowmm.rfm.manifolds.flat_torus"],str):
        from flowmm.rfm.manifolds.flat_torus import FlatTorus01
        tor=FlatTorus01()
        logmap,expmap=tor.logmap,tor.expmap
        class_math["torus"]="module"
    else:
        content=ast.parse(paths["torus"].read_text())
        classic=next(n for n in content.body if isinstance(n,ast.ClassDef) and n.name=="FlatTorus01")
        chosen=[n for n in classic.body if isinstance(n,ast.FunctionDef) and n.name in ("expmap","logmap")]
        for node in chosen:
            node.decorator_list=[]
        ns={"torch":torch,"math":math}
        exec(compile(ast.Module(body=chosen,type_ignores=[]),str(paths["torus"]),"exec"),ns)
        logmap,expmap=ns["logmap"],ns["expmap"]
        class_math["torus"]="pinned function definitions"
    a=torch.tensor([.98,.01,.95],dtype=torch.float64)
    b=torch.tensor([.03,.98,.10],dtype=torch.float64)
    u=logmap(a,b)
    assert torch.allclose(u,torch.tensor([.05,-.03,.15],dtype=torch.float64),atol=1e-9)
    assert torch.allclose(expmap(a,u),b,atol=1e-9)
    if isinstance(modules["manifm.solvers"],str):
        from manifm.solvers import projx_integrator_return_last
        class_math["solver"]="pinned submodule direct import"
    else:
        from tqdm import tqdm
        available=("projx_integrator_return_last","euler_step","midpoint_step","rk4_step")
        content=ast.parse(paths["solver"].read_text())
        nodes=[n for n in content.body if isinstance(n, ast.FunctionDef) and n.name in available]
        assert len(nodes)==4
        ns={"torch":torch,"tqdm":tqdm}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(paths["solver"]),"exec"),ns)
        projx_integrator_return_last=ns["projx_integrator_return_last"]
        class_math["solver"]="pinned solver definitions"
    class TorusProjector:
        @staticmethod
        def projx(x):
            return x.remainder(1)
    last=projx_integrator_return_last(TorusProjector(),lambda t,x:u,a,torch.linspace(0,1,11,dtype=torch.float64),
                                     method="euler",projx=True,pbar=False)
    assert torch.allclose(last,b,atol=1e-9)
    data_module=modules["diffcsp.common.data_utils"]
    if isinstance(data_module,str):
        from diffcsp.common.data_utils import lattice_polar_build_torch as build,lattice_polar_decompose_torch as unpack
        class_math["crystalflow_lattice"]="module"
    else:
        content=ast.parse(paths["crystalflow_lattice"].read_text())
        wanted=("decompose_symmetric_matrix","lattice_polar_build_torch","lattice_polar_decompose_torch")
        group=[n for n in content.body if isinstance(n,ast.FunctionDef) and n.name in wanted]
        assert len(group)==3
        ns={"torch":torch}
        exec(compile(ast.Module(body=group,type_ignores=[]),str(paths["crystalflow_lattice"]),"exec"),ns)
        build,unpack=ns[wanted[1]],ns[wanted[2]]
        class_math["crystalflow_lattice"]="pinned function definitions"
    M=torch.tensor([[[3.,.4,.7],[0,2.2,.5],[.3,0,3.4]]],dtype=torch.float64)
    X=build(unpack(M))
    err=float((EMAIL_REDACTED(-1,-2)EMAIL_REDACTED(-1,-2)).abs().max())
    assert err<1e-9 and torch.linalg.det(X).min()>0
    assert not torch.cuda.is_initialized()
    receipt("official_math",dict(status="PASS",modules=modules,
        math_execution=class_math,hashes={k:sha(v) for k,v in paths.items()},
        torus_ode_max_error=float((last-b).abs().max()),crystalflow_gram_roundtrip_error=err,
        torch=torch.__version__,device="cpu"))


def run_crystalflow(allow_metadata=False, validation_row=False):
    from omegaconf import OmegaConf
    from hydra.utils import instantiate
    from torch_geometric.data import Batch,Data
    from pymatgen.core import Structure
    from pymatgen.io.cif import CifParser
    torch.set_num_threads(1)
    torch.manual_seed(591002)
    root=O/"assets/CSP-mpts-52"
    path=root/"epoch=1296-step=277558.ckpt"
    cfg=OmegaConf.load(root/"hparams.yaml")
    assert cfg.model._target_=="diffcsp.pl_modules.flow.CSPFlow"
    assert cfg.model.decoder._target_=="diffcsp.pl_modules.cspnet.CSPNet"
    start=time.monotonic()
    assert sha(path)=="b5c6c674af98c29d0da618a7bef1a76bd66504a683fe984366df8d24520ff4a3"
    unsupported=sorted(torch.serialization.get_unsafe_globals_in_checkpoint(path))
    receipt_name="crystalflow_cpu_allowlist_v2" if allow_metadata else "crystalflow_cpu_attempt"
    if validation_row:
        receipt_name="crystalflow_cpu_author_validation"
    state=dict(status="START",stage="SAFE_CHECKPOINT_LOAD",unexpected_globals=unsupported,
               checkpoint_sha256=sha(path),hparams_sha256=sha(root/"hparams.yaml"),
               torch=torch.__version__,seed=591002,N=100)
    receipt(receipt_name,state)
    try:
        try:
            if allow_metadata:
                from omegaconf.dictconfig import DictConfig
                from omegaconf.listconfig import ListConfig
                from omegaconf.nodes import AnyNode
                from omegaconf.base import Metadata, ContainerMetadata
                from typing import Any
                allowed={"omegaconf.dictconfig.DictConfig":DictConfig,
                         "omegaconf.listconfig.ListConfig":ListConfig,
                         "omegaconf.nodes.AnyNode":AnyNode,"omegaconf.base.Metadata":Metadata,
                         "omegaconf.base.ContainerMetadata":ContainerMetadata,"typing.Any":Any,
                         "builtins.int":int}
                if set(unsupported)!=set(allowed):
                    raise ValueError("Official checkpoint contains different serialized globals")
                with torch.serialization.safe_globals([(allowed[k],k) for k in unsupported]):
                    record=torch.load(path,map_location="cpu",weights_only=True)
            else:
                record=torch.load(path,map_location="cpu",weights_only=True)
            loader="PyTorch weights_only; seven published data-only config classes scoped to this read" if allow_metadata else "PyTorch weights_only"
        except Exception as e:
            state["weights_only_original_error"]=repr(e)
            # A Lightning checkpoint can include pickled config and callback state.
            # Retain the validation evidence without executing unrestricted pickle.
            raise
        state.update(stage="MODEL_IMPORT",safe_load=loader,checkpoint_keys=list(record))
        model=instantiate(cfg.model,optim=cfg.optim,data=cfg.data,logging=cfg.logging,_recursive_=False).cpu()
        status=model.load_state_dict(record["state_dict"],strict=True)
        assert not status.missing_keys and not status.unexpected_keys
        assert not model.pred_type and not model.symmetrize_anchor and not model.symmetrize_rotavg
        state.update(stage="ONE_AUTHOR_CSP_CASE",params=sum(p.numel() for p in model.parameters()))
        if validation_row:
            fragment=H/"literature/crystalflow_mpts_52_val.prefix32k"
            with fragment.open(newline="") as source:
                first=next(csv.DictReader(source,strict=True))
            assert first["material_id"]=="mp-505752"
            reference=Structure.from_str(first["cif"],fmt="cif")
            z=torch.tensor(reference.atomic_numbers,dtype=torch.long)
            state.update(input_row=first["material_id"],source_fragment_sha256=sha(fragment),
                         reference_cif_sha256=hashlib.sha256(first["cif"].encode()).hexdigest())
        else:
            reference=None
            z=torch.tensor([11,17],dtype=torch.long)
        batch=Batch.from_data_list([Data(num_nodes=len(z),num_atoms=len(z),atom_types=z)]).cpu()
        count=[0]
        def forward_hook(*args):
            count[0]+=1
        hook=model.decoder.register_forward_hook(forward_hook)
        model.eval()
        with torch.inference_mode():
            t=time.monotonic()
            result,trace=model.sample(batch,N=100,anneal_coords=True,anneal_slope=5.0)
            elapsed=time.monotonic()-t
        hook.remove()
        a=result["lattices"][0].detach().numpy()
        f=result["frac_coords"].detach().numpy()
        digits=result["atom_types"].detach().numpy()
        assert np.array_equal(digits,z.numpy()) and np.isfinite(f).all() and np.isfinite(a).all()
        assert np.all((f>=0)&(f<1)) and np.linalg.det(a)>0 and count[0]==100
        geometry=Structure(a,digits,f)
        case=first["material_id"] if validation_row else "NaCl"
        out=H/"geometry_pairs"/f"CrystalFlow_official_CSP_{case}.cif"
        geometry.to(filename=str(out),fmt="cif")
        order=restore_cif_order(CifParser(str(out),frac_tolerance=0).parse_structures(primitive=False)[0],geometry)
        if reference is not None:
            from pymatgen.analysis.structure_matcher import StructureMatcher
            matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5,primitive_cell=True,scale=True,attempt_supercell=False)
            state["matches_author_reference"]=bool(matcher.fit(reference,geometry) and matcher.fit(geometry,reference))
        distances=np.array(geometry.distance_matrix)
        np.fill_diagonal(distances,np.inf)
        assert not torch.cuda.is_initialized()
        state.update(status="PARTIALLY REPRODUCED",stage="SUCCESS",n_atoms=len(z),composition=geometry.composition.reduced_formula,
            strict_load=True,cif_sha256=sha(out),model_forward_count=count[0],cpu_sampling_s=elapsed,
            positive_volume_A3=float(np.linalg.det(a)),minimum_pair_distance_A=float(distances.min()),
            cif_position_map=order,wall_s=time.monotonic()-start)
    except Exception as e:
        state.update(status="BLOCKED",error=repr(e),traceback=traceback.format_exc())
    receipt(receipt_name,state)
    print(state["status"],state["stage"],state.get("error"),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("kind",choices=("math","crystalflow","crystalflow-known-metadata","crystalflow-author-validation"))
    k=ap.parse_args().kind
    assert socket.gethostname()=="compute-2" and os.environ.get("CUDA_VISIBLE_DEVICES")==""
    if k=="math":
        author_math()
    else:
        run_crystalflow(k!="crystalflow",k=="crystalflow-author-validation")
