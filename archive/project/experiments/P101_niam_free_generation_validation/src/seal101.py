"""Seal reviewable artifacts after every stage, excluding runtime caches."""
import csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from common101 import *


def review_cifs():
    manifest=[]
    cells=set()
    for path in sorted((T/"analysis").glob("*_requests.json")):
        k=path.name.removesuffix("_requests.json")
        cells.add(k)
        junction=H/"cif"/k
        junction.symlink_to(Path("..")/"data"/"reconstruction"/k,target_is_directory=True)
        for r in read(path):
            if not r["cif_written"]:
                continue
            native_file=r["cif"]
            if native_file is None:
                native_file=read(r["p96_receipt"])["extra_p96_receipt"]
                native_file=read(native_file)["diagnostics"]["diagnostic_cif"]
            source=Path(native_file).relative_to(T/"reconstruction"/k)
            alias=junction/source
            assert alias.resolve()==Path(native_file) and alias.is_file()
            manifest.append(dict(case=k,sample_id=r["sample_id"],request_id=r["request_id"],
                                 logical_path=str(alias.relative_to(H)),sha256=r["cif_sha256"],
                                 status=r["status"],unique=r["unique"],representative=r.get("E3_rep"),common_library=r["ref"]["common"]))
    assert len(cells)==len(SEEDS)*len(ARMS)
    emit(H/"cif"/"P101_cif_manifest.csv",manifest)


def hashes(paths):
    with ThreadPoolExecutor(12) as pool:
        for p,h in zip(paths,pool.map(sha,paths),strict=True):
            yield f"{h}  {p.relative_to(H)}\n"


def main():
    verify(M/"formal.sha256",H)
    verify(M/"historical.sha256",H)
    verify(M/"runtime_formal.sha256",H)
    review_cifs()
    paths=[p for p in sorted(H.rglob("*")) if p.is_file() and not p.is_symlink() and p.name!="SHA256SUMS"
          and not set(p.relative_to(H).parts[:1]).intersection({"runtime"})]
    temp=H/"SHA256SUMS.partial"
    with temp.open("x") as f:
        f.writelines(hashes(paths))
    temp.rename(H/"SHA256SUMS")
    for line,expected in zip((H/"SHA256SUMS").read_text().splitlines(),hashes(paths),strict=True):
        assert line+"\n"==expected
    dump(H/"runtime"/"seal_verification.json",dict(status="PASS",count=len(paths),manifest_sha256=sha(H/"SHA256SUMS")))


if __name__=="__main__":
    main()
