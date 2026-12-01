"""P96 CPU reconstruction with verified legacy dispatch and explicit family output."""
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from pymatgen.core import Structure
from slices.core import SLICES
from slices.tobascco_net import Net

from component_reconstructor import describe
from evidence96 import cpu, digest, hash_text
from geometry_constraints import Constraints, evaluate_geometry
from matrix_solver import solve, validated_edges
from numerical_guards import guard_decoder
from status_contract import ConstraintConflict, MissingLatticeBasis, Status, TargetFailure


@dataclass(frozen=True)
class Config:
    timeout_s: int = 90
    graph_strategy: int = 4
    freeze_geometry: str = "P92-P95 evaluate.py"
    relax_model: str = "nequip-s+l_geometry_S_only"

    def __post_init__(self):
        if (self.timeout_s, self.graph_strategy, self.freeze_geometry, self.relax_model) != (
                90, 4, "P92-P95 evaluate.py", "nequip-s+l_geometry_S_only"):
            raise ValueError("Incompatible frozen reconstruction settings")


@contextmanager
def require_lattice_basis(guard):
    original=Net.get_lattice_basis
    def certified(net):
        returned=original(net)
        if guard.active and returned != 1:
            raise MissingLatticeBasis("The frozen initializer returned no integer lattice basis")
        return returned
    Net.get_lattice_basis=certified
    try:
        yield
    finally:
        Net.get_lattice_basis=original


class CpuGeometry:
    def __init__(self, folder, config):
        from replay95 import setup
        self.original,self.observer=setup(folder,config.timeout_s)

    def __call__(self, text, seed, index, folder, put):
        if folder is None:
            raise ValueError("Geometry execution requires a new output directory")
        folder.mkdir(parents=True,exist_ok=True)
        os.chdir(folder)
        original,watch=self.original,self.observer
        watch.reset()
        original.OUT=folder
        for key in ("structures","worker_logs"):
            (folder/key).mkdir(exist_ok=True)
        np.random.seed(seed)
        random.seed(seed)
        with guard_decoder(original.DECODER,put), require_lattice_basis(watch):
            out=original.calculate(dict(candidate_id=index,slices=text,decode_this=True))
        if "eform_proxy" in out:
            raise RuntimeError("Disallowed terminal energy evaluator was used")
        if watch.parse:
            put["legacy_parser_certificate"]=watch.parse[0]
        requested=("get_inner_p_target","get_metric_tensor","lbfgsb","relax","relax_large_cell1","relax_large_cell2")
        put["phase_seconds"]={name:sum(x["seconds"] for x in watch.events if x["stage"]==name) for name in requested}
        relax_events=[x for x in watch.events if x["stage"].startswith("relax")]
        suffix=(out.get("traceback") or "")+" "+str(out.get("error",""))+" "+" ".join(x.get("error","") for x in relax_events)
        worker_log=folder/"worker_logs"/f"{index:04d}.log"
        file=folder/"structures"/f"{index:04d}.cif"
        endpoint=bool(out["full_reconstruction"])
        if file.is_file()!=endpoint:
            raise RuntimeError("CPU geometry receipt and CIF presence disagree")
        put.update(legacy_status=out["status"],legacy_error=out.get("error"),legacy_traceback=out.get("traceback"),
                   relax_converged=out["relax_converged"],relax_ran=bool(relax_events),
                   L_BFGS_B=watch.info.get("lbfgsb"),legacy_lattice_return=watch.info.get("native_lattice_basis_status"),
                   worker_log=str(worker_log))
        if endpoint:
            export_started=perf_counter()
            s=Structure.from_file(file,primitive=False)
            if len(s)==0 or not np.isfinite(s.frac_coords).all():
                raise TargetFailure("Written CIF was not readable as finite geometry")
            put["cif_parse_s"]=perf_counter()-export_started
            put["geometry"]={k:out.get(k) for k in ("minimum_periodic_distance_A","volume_per_atom_A3","lattice_condition","collision")}
            put.update(geometry_endpoint=True,cif_sha256=digest(file))
            if out["reasonable"]:
                return Status.UNIQUE_CIF,str(file),"Completed frozen connected optimization and passed geometry"
            put["diagnostic_cif"]=str(file)
            if "collapse" in suffix.lower() or out.get("volume_per_atom_A3",150)<2:
                return Status.CELL_COLLAPSE,None,"Frozen geometry rejected collapsed cell"
            return Status.GEOMETRY_REJECTED,None,"Frozen geometry rejected the endpoint"
        cause=" ".join([suffix,worker_log.read_text(errors="replace")[-4000:]]).lower()
        if "timeouterror" in cause or "exceeded per-request" in cause:
            return Status.TIMEOUT,None,"Frozen CPU timeout"
        if "collapse" in cause:
            return Status.CELL_COLLAPSE,None,"Relaxation reported collapse"
        if "constraintconflict" in cause:
            put["failure_stage"]="gfnff_target"
            return Status.NUMERIC_FAILURE,None,"Native graph passed. Force-field radial and angular targets conflict."
        if out["status"]=="NO_REFINED_ENDPOINT":
            return Status.OPTIMIZATION_FAILURE,None,"Optimizer supplied no refined geometry"
        if "missinglatticebasis" in cause or "targetfailure" in cause or "linalgerror" in cause:
            return Status.NUMERIC_FAILURE,None,"Numerical or nonidentifiable initializer failure, see evidence"
        return Status.NUMERIC_FAILURE,None,"Reconstruction interrupted, see retained traceback"


class ReconstructionBackend:
    def __init__(self, runtime=None, config=None):
        cpu()
        self.parser=SLICES(relax_model="none")
        self.config=config or Config()
        self.runtime=runtime
        self.geometry=None

    def reconstruct(self, text, *, seed, index=0, folder=None, certificate=None,
                    constraints=None, matrix_receipt=None, certified_archive=None,
                    required_eos=True):
        began=perf_counter()
        result=dict(input_sha256=hash_text(text), graph_cert_sha256=None, native_pass=False, matrix_constructed=False,
                    matrix_solved=False, geometry_endpoint=False, cif=None, cif_sha256=None, family=None,
                    diagnostics={}, final_energy_evaluated=False)
        diagnostics=result["diagnostics"]
        def finish(status,reason,cif=None):
            result.update(status=status.value,reason=reason,cif=cif,wall_s=perf_counter()-began)
            if status is Status.UNIQUE_CIF:
                assert cif and result["geometry_endpoint"]
            else:
                assert not cif
            return result
        if not required_eos:
            return finish(Status.INVALID_STRUCTURE,"Frozen generation did not reach an acceptable EOS")
        np.random.seed(seed)
        random.seed(seed)
        stage="parsing"
        try:
            raw,edges=validated_edges(self.parser,text)
            result["native_pass"]=bool(self.parser.check_SLICES(text,strategy=4,dupli_check=False))
            if not result["native_pass"]:
                return finish(Status.INVALID_STRUCTURE,"Frozen native graph checker rejected input")
            stage="graph_solve"
            graph=solve(raw,edges)
            result.update(graph_cert_sha256=graph["cert_sha256"],matrix_constructed=True,matrix_solved=True,
                          components=graph["components"],periodic_lift=graph["periodic_lift"],voltage_subgroups=graph["voltage_subgroups"])
            if certificate is not None and graph["cert_sha256"]!=certificate:
                raise RuntimeError("Frozen parser identity does not agree")
            diagnostics.update({k:graph[k] for k in ("exact_rank","incidence_rank","edge_residual","system_residual","residual_limit",
                                                    "scalar_vertex_nullity","construct_s","solve_s","component_diagnostics")})
            if matrix_receipt is not None:
                matrix_receipt.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(matrix_receipt,**{k:graph[k] for k in (
                    "matrix","rhs","incidence","cycle","cocycle","coordinates","arcs","normalized_edges")},
                    raw_edges=np.asarray(raw.edges,dtype=np.int64))
                diagnostics["matrix_archive"]=str(matrix_receipt)
                diagnostics["matrix_sha256"]=digest(matrix_receipt)
            if constraints is not None or len(graph["components"])>1:
                stage="observations"
                family=describe(raw,graph,constraints)
                result["family"]=family
                if not family["unique_observed"]:
                    return finish(Status.PARAMETERIZED_FAMILY,"Shared-cell structure family with unresolved parameters")
                if folder is None:
                    return finish(Status.UNDERDETERMINED,"The observed solution is verified but CIF export has not been requested")
                x=np.asarray(family["particular_A"])
                st=Structure(x[-3:],raw.elements,x[:-3],coords_are_cartesian=True)
                diagnostics["geometry"]=evaluate_geometry(st,raw.elements)
                if not diagnostics["geometry"]["reasonable"]:
                    return finish(Status.GEOMETRY_REJECTED,"Unique observed solution fails frozen geometry")
                folder.mkdir(parents=True,exist_ok=True)
                p=folder/"observed_solution.cif"
                st.to(filename=str(p))
                parsed=Structure.from_file(p,primitive=False)
                if len(parsed)!=len(st):
                    raise TargetFailure("CIF round-trip changed the frozen structure size")
                diagnostics["optimizer"]={"status":"exact_constrained_zero_free_coordinates","iterations":0}
                result.update(geometry_endpoint=True,cif_sha256=digest(p))
                return finish(Status.UNIQUE_CIF,"Independent observations identify a feasible structure",str(p))
            stage="connected_geometry"
            if certified_archive is not None:
                cached=certified_archive(result)
                if cached is not None:
                    diagnostics.update(cached["diagnostics"],geometry_route="verified_unchanged_connected_branch")
                    result.update(geometry_endpoint=True,cif_sha256=cached["cif_sha256"])
                    return finish(cached["status"],cached["reason"],cached["cif"])
            if self.runtime is None:
                return finish(Status.UNDERDETERMINED,"Graph alone has no absolute geometry and connected optimizer is unavailable in this instance")
            if self.geometry is None:
                self.geometry=CpuGeometry(self.runtime,self.config)
            status,cif,reason=self.geometry(text,seed,index,folder,diagnostics)
            result.update(geometry_endpoint=diagnostics.get("geometry_endpoint",False),cif_sha256=diagnostics.get("cif_sha256"))
            if diagnostics.get("legacy_parser_certificate") not in (None,graph["cert_sha256"]):
                raise RuntimeError("Connected legacy dispatch parsed different edges")
            return finish(status,reason,cif)
        except TimeoutError as exc:
            return finish(Status.TIMEOUT,str(exc))
        except (MissingLatticeBasis,TargetFailure,np.linalg.LinAlgError,ArithmeticError) as exc:
            diagnostics["failure_stage"]=stage
            return finish(Status.NUMERIC_FAILURE,repr(exc))
        except ConstraintConflict as exc:
            diagnostics["failure_stage"]=stage
            return finish(Status.INVALID_STRUCTURE,str(exc))
        except (ValueError,KeyError,IndexError,TypeError,AssertionError) as exc:
            diagnostics["failure_stage"]=stage
            if stage=="parsing":
                return finish(Status.INVALID_STRUCTURE,repr(exc))
            raise
