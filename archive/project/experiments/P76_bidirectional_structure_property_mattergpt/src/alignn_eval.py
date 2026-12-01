"""CPU-only evaluation from immutable Figshare checkpoints and P65 CIF identities."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import pickletools
import time
import zipfile

from alignn.graphs import Graph
from alignn.models.alignn import ALIGNN, ALIGNNConfig
from jarvis.core.atoms import Atoms
import numpy as np
from pymatgen.core import Structure
import torch

from benchmark import OUT, P26, P65, ROOT, formula_key, metrics, ranking, read, write_table, save


ASSET = {
    "ALIGNN_eform": ("mp_e_form_alignnn", "848fb8f5844445ab2c751a7a7790ad69d7d3c6c385eb645758c48049e2bd8e71", "e_form"),
    "ALIGNN_gap": ("mp_gappbe_alignnn", "8e9309fcb435a88481ccbc945d16cb1343f9ac24d8198607f753ce59b687242e", "gap pbe"),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tensor_only_archive(checkpoint):
    """Keep the first top-level model entry of the two hash-locked archives.

    The original pickle includes training objects after this boundary. Inspect
    opcodes without executing them. Tensor storage records are copied verbatim.
    """
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(checkpoint)) as source, zipfile.ZipFile(out, "w") as result:
        meta, = (name for name in source.namelist() if name.endswith("/data.pkl"))
        raw = source.read(meta)
        ops = [(op.name, arg, offset) for op, arg, offset in pickletools.genops(raw)]
        if ops[:5] != [("PROTO", 2, 0), ("EMPTY_DICT", None, 2), ("BINPUT", 0, 3),
                       ("MARK", None, 5), ("BINUNICODE", "model", 6)]:
            raise ValueError("Unexpected training container header")
        boundary, = (i for i,p in enumerate(ops) if p == ("BINUNICODE","optimizer",47611))
        if ops[boundary-4:boundary] != [("SETITEM",None,47607),("SETITEMS",None,47608),
                                        ("SETITEM",None,47609),("BUILD",None,47610)]:
            raise ValueError("Unexpected model state boundary")
        reduced = raw[:47611] + b"u."
        for name in source.namelist():
            result.writestr(name, reduced if name == meta else source.read(name))
    out.seek(0)
    return out


def load_asset(key):
    folder, digest, target = ASSET[key]
    archive = OUT / "evaluators" / f"{folder}_candidate.zip"
    if sha(archive.read_bytes()) != digest:
        raise ValueError(f"Changed official Figshare file {archive}")
    with zipfile.ZipFile(archive) as z:
        conf_raw = z.read(f"{folder}/config.json")
        ids_raw = z.read(f"{folder}/ids_train_val_test.json")
        weights = z.read(f"{folder}/checkpoint_300.pt")
    config = json.loads(conf_raw)
    ids = json.loads(ids_raw)
    if config["target"] != target or config["dataset"] != "megnet":
        raise ValueError("Checkpoint identity mismatch")
    payload = torch.load(tensor_only_archive(weights), map_location="cpu", weights_only=True)
    model = ALIGNN(ALIGNNConfig(**config["model"]))
    model.load_state_dict(payload["model"], strict=True)
    return model.eval(), config, {k:set(v) for k,v in ids.items()}, dict(
        source_archive=str(archive), archive_sha=digest, weights_sha=sha(weights), config_sha=sha(conf_raw),
        id_manifest_sha=sha(ids_raw), config=config, id_counts={k:len(v) for k,v in ids.items()},
        weights_loading="fixed-hash top-level model entry at byte 47611, unchanged tensor storage, weights_only strict",
        assets_status="direct official Figshare registry bytes", model_source=str(Path(__import__("alignn.models.alignn", fromlist=["ALIGNN"]).__file__))
    )


def source_structures(dataset):
    local = {r["Group_ID"]: r for r in read(P26 / "P26_dataset_A_manifest.csv")}
    external = {}
    for r in dataset:
        if r["group"] in local:
            q = local[r["group"]]
            cif, gap = q["CIF"], q["Band_Gap_eV"]
        else:
            _, split, row = r["group"].split("-")
            if split not in external:
                external[split] = read(ROOT / "repositories/SLICES/data/mp20" / f"{split}.csv")
            ex = external[split][int(row)]
            if ex["material_id"] != r["material"]:
                raise ValueError("Mismatched material provenance")
            cif, gap = ex["cif"], ex["band_gap"]
        if sha(cif.encode()) != r["cif_sha"]:
            raise ValueError(f"Mismatched CIF SHA for {r['group']}")
        yield cif, gap


def exposure(ids, material_id):
    for key in ("id_train", "id_val", "id_test"):
        if material_id in ids[key]:
            return key
    return "absent_exact_id"


def evaluate():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Use empty CUDA_VISIBLE_DEVICES for this CPU entry")
    torch.set_num_threads(1)
    models = {k:load_asset(k) for k in ASSET}
    save("evaluators/alignn_runtime_identity.json", {k:v[3] for k,v in models.items()})
    data = [r for r in read(OUT / "evaluators/cif_keyed_predictions.csv")
            if r["panel"] != "project_train_same_formula_diagnostic"]
    start = time.monotonic()
    with (OUT / "evaluators/alignn_rows.jsonl").open("x", buffering=1) as stream:
        for i, (r, source) in enumerate(zip(data, source_structures(data), strict=True)):
            cif, gap = source
            row = dict(r, gap_target=float(gap) if gap else None)
            for k, (_, _, ids, _) in models.items():
                row[k+"_exposure"] = exposure(ids, row["material"])
                row[k] = None
                row[k+"_error"] = None
            try:
                structure = Structure.from_str(cif, fmt="cif")
                atoms = Atoms(lattice_mat=structure.lattice.matrix, coords=structure.frac_coords,
                              elements=[s.specie.symbol for s in structure], cartesian=False)
                conf = models["ALIGNN_eform"][1]
                g, lg = Graph.atom_dgl_multigraph(atoms, cutoff=conf["cutoff"], max_neighbors=conf["max_neighbors"],
                    neighbor_strategy=conf["neighbor_strategy"], atom_features=conf["atom_features"],
                    use_canonize=conf["use_canonize"], compute_line_graph=True)
                lattice = torch.tensor(atoms.lattice_mat)
                for k, (model, _, _, _) in models.items():
                    with torch.inference_mode():
                        value = float(model([g, lg, lattice]).reshape(-1).item())
                    if not np.isfinite(value):
                        raise ValueError(f"{k} produced a nonfinite scalar")
                    row[k] = value
            except Exception as error:
                for k in models:
                    if row[k] is None:
                        row[k+"_error"] = repr(error)
            stream.write(json.dumps(row, allow_nan=False)+"\n")
            if i == 0:
                print({k:row[k] for k in ("group","ALIGNN_eform","ALIGNN_eform_error","ALIGNN_gap","ALIGNN_gap_error")}, flush=True)
                if all(row[k] is None for k in models):
                    raise RuntimeError("No model forward succeeded on first anchor")
            if (i+1)%200 == 0:
                print(i+1, round(time.monotonic()-start,2), flush=True)
    save("evaluators/alignn_timing.json", dict(rows=len(data), wall_s=time.monotonic()-start,
          cuda_initialized=torch.cuda.is_initialized()))


if __name__ == "__main__":
    evaluate()
