import csv
import hashlib
import json
import re
import tarfile
from pathlib import Path

from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

ROOT = Path(__file__).resolve().parents[1]
P11 = ROOT.parent / "20261121_compute-1_mattergpt_p11"
DOWNLOAD = ROOT / "runtime/downloads"
PSEUDO = ROOT / "runtime/pseudos"
PSEUDO_SET = "SSSP_1.3.0_PBE_precision"
ELEMENTS = ("Si", "Na", "Cl", "Ba", "S", "Ag")


def digest(data, method="sha256"):
    return hashlib.new(method, data).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def collect_structures():
    manifest = P11 / "dft_protocol/Technical_Pilot_Manifest.csv"
    with manifest.open() as f:
        records = list(csv.DictReader(f))
    if [r["formula"] for r in records] != ["Si", "NaCl", "BaS", "AgS"]:
        raise ValueError("Unexpected P11 pilot panel")
    for r in records:
        raw = Path(r["cif"]).read_bytes()
        if digest(raw) != r["CIF_ID"]:
            raise ValueError(f"CIF SHA mismatch: {r['formula']}")
        s = Structure.from_file(r["cif"])
        if s.composition.reduced_formula != r["formula"] or len(s) != int(r["nsites"]):
            raise ValueError(f"Wrong source composition or atom count: {r['formula']}")
        if not s.is_ordered:
            raise ValueError(f"Disordered input: {r['formula']}")
        sym = SpacegroupAnalyzer(s, symprec=.1, angle_tolerance=5)
        fixed = Structure(s.lattice, s.species, s.frac_coords % 1)
        target = ROOT / "structures" / r["formula"]
        (target / "input.cif").write_bytes(raw)
        write_json(target / "normalized.json", fixed.as_dict())
        write_json(target / "identity.json", {
            **r, "composition": s.composition.get_el_amt_dict(),
            "abc_angstrom": s.lattice.abc, "angles_degrees": s.lattice.angles,
            "volume_A3": s.volume, "sg_number": sym.get_space_group_number(),
            "sg_symbol": sym.get_space_group_symbol(), "symprec_A": .1, "angle_tolerance_deg": 5,
            "normalization": "Wrap fractional positions into [0,1). Preserve lattice and order."
        })


def collect_pseudos():
    meta = (DOWNLOAD / f"{PSEUDO_SET}.json").read_bytes()
    arch = DOWNLOAD / f"{PSEUDO_SET}.tar.gz"
    if digest(meta, "md5") != "1692c5c9ce89e1c7c783f8f0eee0cbfa":
        raise ValueError("Published metadata checksum mismatch")
    if digest(arch.read_bytes(), "md5") != "fde94756886f32ada7bf597547557eb5":
        raise ValueError("Published archive checksum mismatch")
    catalog = json.loads(meta)
    audit = {}
    with tarfile.open(arch, "r:gz") as tar:
        members = {}
        for m in tar.getmembers():
            if m.isfile():
                members.setdefault(Path(m.name).name, []).append(m)
        for element in ELEMENTS:
            r = catalog[element]
            filename = r["filename"]
            member, = members[filename]
            with tar.extractfile(member) as stream:
                data = stream.read()
            if digest(data, "md5") != r["md5"]:
                raise ValueError(f"SSSP per-file digest mismatch: {filename}")
            decoded = data.decode("utf-8", errors="replace")
            header = re.search(r"<PP_HEADER\b[^>]*(?:/>|>.*?</PP_HEADER>)", decoded, re.S)
            if not header:
                raise ValueError(f"No UPF header: {filename}")
            attributes = dict(re.findall(r'([\w_]+)\s*=\s*"([^"]+)"', header.group(0)))
            (PSEUDO / filename).write_bytes(data)
            (PSEUDO / f"{element}_header.txt").write_text(header.group(0) + "\n")
            audit[element] = {**r, "SHA256": digest(data), "bytes": len(data), "UPF_header": attributes}
    write_json(ROOT / "audit/pseudos.json", audit)


if __name__ == "__main__":
    import sys

    {"structures": collect_structures, "pseudos": collect_pseudos}[sys.argv[1]]()
