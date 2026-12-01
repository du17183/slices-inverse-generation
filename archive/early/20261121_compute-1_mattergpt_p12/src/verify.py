"""Audit recorded evidence in pure CPU Python, without calling the solver."""
import json
import re
from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.cif import CifParser

from assets import ROOT, digest, write_json
from pilot import PANELS

work = (ROOT / "calculations").glob("*/*/status.json")
report = {"source_inputs": [], "jobs": []}
for f in PANELS:
    folder = ROOT / "structures" / f
    raw = folder / "input.cif"
    identity = json.loads((folder / "identity.json").read_text())
    normalized = Structure.from_dict(json.loads((folder / "normalized.json").read_text()))
    source = CifParser(raw, frac_tolerance=0).parse_structures(primitive=False)[0]
    assert digest(raw.read_bytes()) == identity["CIF_ID"] == digest(Path(identity["cif"]).read_bytes())
    assert np.max(np.abs(source.lattice.matrix - normalized.lattice.matrix)) <= 1e-9
    assert source.species == normalized.species
    delta = source.frac_coords - normalized.frac_coords
    assert np.max(np.abs(delta - np.rint(delta))) <= 1e-9
    report["source_inputs"].append({"formula": f, "raw_cif_sha256": identity["CIF_ID"],
                                    "standardization_only_periodic_wrap_check": True})
for status in sorted(work):
    folder = status.parent
    r = json.loads(status.read_text())
    assert r["input_sha256"] == digest((folder / "input.in").read_bytes())
    if r.get("cpu_core_h") is not None:
        assert np.isclose(r["cpu_core_h"], (r["user_s"]+r["system_s"])/3600, rtol=0, atol=1e-12)
    if r["pass_execution"]:
        assert r["returncode"] == 0 and not r["timed_out"]
        assert (folder / "scratch/pilot.save/data-file-schema.xml").is_file()
        log = (folder / "stdout.log").read_text()
        assert "JOB DONE." in log and "Exchange-correlation= PBE" in log
        observed = re.findall(r"^!\s+total energy\s*=\s*([-+.0-9]+) Ry", log, re.M)
        if observed:
            delta_energy = abs(float(observed[-1])*13.605693122994-r["total_energy_eV"])
            assert delta_energy < 2e-5, (r["id"], delta_energy)
        spectrum = folder / "spectrum.npz"
        assert spectrum.exists()
        with np.load(spectrum, allow_pickle=False) as rec:
            eig = rec["eigenvalues_eV"]
            assert np.isfinite(eig).all()
            assert np.isfinite(rec["occupations"]).all()
            assert eig.shape[0] == r["nk_irreducible"]
            assert (rec["weights_qe"] >= 0).all()
    report["jobs"].append({"id":r["id"], "verified": True, "success":r["pass_execution"]})
write_json(ROOT / "audit/evidence_verification.json", report)
