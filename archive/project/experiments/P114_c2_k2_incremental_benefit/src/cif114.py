"""Recheck the CIF asset pointers and digests without copying prior results."""
from concurrent.futures import ThreadPoolExecutor

from core114 import *


def main():
    source=rows(OUT/"candidate_c2_replay_and_cif_index.csv")
    archived=archived_hashes(P113)
    cifs={}
    unexposed_hashes=[]
    for r in source:
        if not r["cif"]:
            if r["cif_sha"]:
                assert r["reconstruction_status"]=="GEOMETRY_REJECTED" and r["parsed"]=="False"
                unexposed_hashes.append(dict(record_id=r["record_id"],reconstruction_status=r["reconstruction_status"],
                                              rejected_candidate_sha256=r["cif_sha"]))
            continue
        p=Path(r["cif"])
        h=r["cif_sha"]
        prior=cifs.setdefault(p,h)
        assert prior==h==archived[str(p.relative_to(P113))]
    def check_one(pair):
        require_hash(*pair)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,_ in enumerate(pool.map(check_one,cifs.items()),1):
            if i%1000==0:
                print("CIF SHA256 verified",i,flush=True)
    assert len(cifs)==read(P113/"manifests/delivery_verification.json")["stages"]["test"]["verified_unique_cifs"]
    emit(OUT/"unique_cif_asset_index.csv",[dict(path=str(p),sha256=h) for p,h in sorted(cifs.items())])
    if unexposed_hashes:
        emit(OUT/"rejected_geometry_checksum_only.csv",unexposed_hashes)
    save(MANIFESTS/"cif_verification.json",dict(status="PASS",cif_files=len(cifs),requests=len(source),
         indexed_cif_requests=sum(bool(r["cif"]) for r in source),
         rejected_geometry_checksum_only=len(unexposed_hashes),
         source_archive_sha256=sha(P113/"SHA256SUMS"),
         persistence="Read-only P113 original assets. Per-request and per-file paths plus SHA256."))
    print("Verified",len(cifs),"unique CIF files",flush=True)


if __name__=="__main__":
    main()
