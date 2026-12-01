"""Bind local upstream code, environment and the already compiled CPU backend."""
from importlib.metadata import version
import platform
import subprocess
from pathlib import Path

from common52 import DATA, EXP, HERE, P46, P50, ROOT, dump, digest, load

def shard(seal,base):
    entries={}
    for line in seal.read_text().splitlines():
        identity,name=line.split("  ",1)
        path=(base/name).resolve()
        assert digest(path)==identity,path
        entries[str(path.relative_to(ROOT))]=identity
    return entries

def main():
    files=shard(P50/"data/pinned_tokenization_datasets_backends.sha256",P50)
    files.update(shard(P46/"data/structure_backend.sha256",P46))
    p47=EXP/"P47_constraint_aware_mtp"/"data/source_lock.json"
    for name,identity in load(p47).items():
        assert digest(ROOT/name)==identity,name
        files[name]=identity
    for entry in HERE.glob("runtime/cache/compiled_models/*.nequip.pth"):
        expected=files[str((P50/"runtime/cache/compiled_models"/entry.name).relative_to(ROOT))]
        assert digest(entry)==expected,entry
    repo=ROOT/"repositories/SLICES-v4.0.2"
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    versions={n:version(n) for n in ("torch","numpy","scipy","pymatgen","nequip","ase","spglib")}
    dump(DATA/"environment_identity.json",dict(files=files,versions=versions,python=platform.python_version(),slices_git_commit=commit))
    print(commit,versions,len(files),flush=True)

if __name__=="__main__":
    main()
