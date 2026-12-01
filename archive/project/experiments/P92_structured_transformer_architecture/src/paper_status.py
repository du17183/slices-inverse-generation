"""List primary asset status without using title-only PDF identification."""
from pathlib import Path
import hashlib,json,csv

root=Path(__file__).resolve().parents[1]
items=list(csv.DictReader((root/"configs/literature.tsv").open(),delimiter="\t"))
for r in items:
    s=root/"sources"/(r["key"]+".txt")
    if not s.exists():
        x=list((root/"sources/venue").glob(r["key"]+"_*.txt"))
        s=x[0] if x else s
    if s.exists():
        names=" ".join(s.read_text(errors="replace").replace("\x00","").splitlines()[:3])
        print(r["key"], names[:180].strip())
    else:
        print(r["key"],"NO LOCAL TEXT")
