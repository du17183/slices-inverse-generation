"""P75 target-slot correction with provenance and fail-closed runtime use."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
from evidence96 import P
from status_contract import ConstraintConflict, TargetFailure

sys.path.insert(0,str(P[75]/"gfnff_patch"))
from guarded_targets import TargetDomainError,assemble,records,sqrt_norm2


def guarded_assembly(data,original,bond_scaling=1.05,dtype=np.float64):
    radial,angular=records(data,original)
    return assemble(radial,angular,bond_scaling=bond_scaling,dtype=dtype,guard=True)


@contextmanager
def guard_decoder(decoder, diagnostics):
    import slices.core as core
    original=decoder.get_inner_p_target
    legacy_helper=core.run_gfnff_helper

    def protected(bond_scaling=1.05):
        captured=[]
        def observe(nbf):
            a=legacy_helper(nbf)
            captured.append(deepcopy(a))
            return a
        has_zero = bool(np.any((decoder.edge_indices[:,0]==decoder.edge_indices[:,1]) &
                               (decoder.to_jimages==0).all(axis=1)))
        if has_zero:
            core.run_gfnff_helper=observe
        try:
            result=original(bond_scaling)
        finally:
            core.run_gfnff_helper=legacy_helper
        if result is not None:
            if not all(np.isfinite(v).all() for v in result):
                raise TargetFailure("Original GFN-FF target or weights contain nonfinite values")
            # Only intervene on the historical target failure branch.
            diagnostics["gfnff_policy"]="legacy_finite_unchanged"
            return result
        if not has_zero or len(captured)!=1:
            raise TargetFailure("GFN-FF produced no target. The zero-voltage slot-alias mechanism is not certified")
        _, bonds=decoder.get_nbf_blist()
        try:
            radial,angular=records(captured[0],bonds)
            old=assemble(radial,angular,bond_scaling=bond_scaling,guard=False)
            if old["status"]!="OLD_SQRT_DOMAIN":
                raise TargetFailure("Reconstructed GFN-FF slots do not reproduce the old sqrt-domain failure")
            repaired=assemble(radial,angular,bond_scaling=bond_scaling,guard=True)
        except TargetDomainError as exc:
            raise TargetFailure(str(exc)) from exc
        failure=old["failure"]
        negative_slots={slot for slot,x in zip(failure["slot"],failure["sqrt_inputs"],strict=True) if x<0}
        preceding=[c for c in old["collisions"] if c["source_index"]<failure["source_index"]
                   and c["slot"][0] in negative_slots and c["projected_value"]<0.]
        if not preceding:
            raise TargetFailure("Missing signed slot-alias witness")
        physical=[decoder.edge_indices[c["slot"][0]].tolist()+decoder.to_jimages[c["slot"][0]].tolist() for c in preceding]
        if not all(e[0]==e[1] and e[2:]==[0,0,0] for e in physical):
            raise TargetFailure("Aliased angular target is outside the certified zero-voltage self-loop case")
        diagnostics.update(gfnff_policy="certified_signed_slot_alias", gfnff_negative=failure,
                           gfnff_zero_voltage_loops=physical,gfnff_conflicts=repaired["collisions"])
        if repaired["status"]!="SUCCESS":
            raise ConstraintConflict("GFN-FF angle and positive radial-square constraints conflict")
        return repaired["matrix"], repaired["indices"], repaired["weights"]

    decoder.get_inner_p_target=protected
    try:
        yield
    finally:
        decoder.get_inner_p_target=original
