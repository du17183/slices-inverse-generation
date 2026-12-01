"""Show the added partial-distance certificates do not affect historical requests."""
from importlib.util import spec_from_file_location,module_from_spec
import sys
from pathlib import Path

from evidence96 import HERE,M,R,dump,rows,digest,read
from geometry_constraints import solve_observations,Constraints
from graph53 import Graph


def main():
    old=HERE/"manifests/geometry_constraints_v1_executed.py"
    spec=spec_from_file_location("p96_sphere_v1",old)
    m=module_from_spec(spec)
    sys.modules[spec.name]=m
    spec.loader.exec_module(m)
    gates=read(M/"engineering_gate_lock.json")
    key=str(HERE/"src/geometry_constraints.py")
    assert gates["verified_files"][key]==digest(old)
    n=0
    for q in rows(R/"P96_component_family_results.csv"):
        receipt=read(Path(q["path"]))
        family=receipt["family"]
        g=Graph(tuple(family["elements"]),tuple(map(tuple,family["ordered_raw_edges"])))
        a=m.solve_observations(g,receipt["components"],m.Constraints())
        b=solve_observations(g,receipt["components"],Constraints())
        assert b["diagnostics"].pop("unresolved_rigid_spheres")==[]
        assert a==b
        n+=1
    assert n==344
    dump(M/"optional_observation_equivalence.json",dict(status="PASS",archived_family_inputs=n,
         difference="Added optional observed-distance analysis only. Empty observation receipts differ only by the new empty list.",
         old_sha=digest(old),new_sha=digest(HERE/"src/geometry_constraints.py"),
         distance_helper_sha=digest(HERE/"src/distance_geometry.py"),latest_tests_sha=digest(HERE/"logs/test_suite_v2.log")))


if __name__=="__main__":
    main()
