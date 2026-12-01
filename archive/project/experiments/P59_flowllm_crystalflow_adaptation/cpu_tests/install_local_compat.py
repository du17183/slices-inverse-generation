"""Extract only known components in verified author ZIP and p-tqdm source."""
import hashlib
from pathlib import Path
import shutil
import tarfile
import zipfile

H=Path(__file__).resolve().parents[1]
DEP=H/"official_repositories/python_dependencies"
DEST=H/"official_repositories/python_compat"
ASSET=H/"official_repositories/assets"

def copy_package():
    spec= (DEP/"p_tqdm_source.tsv").read_text().strip().split("\t")
    file=DEP/spec[2]
    assert hashlib.sha256(file.read_bytes()).hexdigest()==spec[1]
    with tarfile.open(file) as f:
        for name in ("__init__.py","p_tqdm.py","_version.py"):
            items=[h for h in f.getmembers() if h.name.split("/")[1:]==["p_tqdm",name]]
            if not items and name=="_version.py":
                continue
            if len(items)!=1 or not items[0].isfile() or items[0].size>256000:
                raise ValueError(f"Unrecognized source entry for {name}")
            d=DEST/"p_tqdm"
            d.mkdir(exist_ok=True)
            raw=f.extractfile(items[0]).read()
            compile(raw,name,"exec")
            (d/name).write_bytes(raw)

def extract_checkpoint():
    dest=ASSET/"CSP-mpts-52"
    dest.mkdir(exist_ok=False)
    names={"epoch=1296-step=277558.ckpt","hparams.yaml","lattice_scaler.pt","prop_scaler.pt","prop_scalers.pt"}
    with zipfile.ZipFile(ASSET/"CSP-mpts-52.zip") as f:
        assert {h.filename for h in f.infolist() if not h.is_dir()}=={"CSP-mpts-52/"+x for x in names}
        for n in sorted(names):
            with f.open("CSP-mpts-52/"+n) as source,(dest/n).open("xb") as target:
                shutil.copyfileobj(source,target)

copy_package()
extract_checkpoint()
