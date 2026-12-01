from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import re
import subprocess
import fitz
from fetch_sources90 import get,save

ROOT=Path(__file__).resolve().parents[1]
S=ROOT/"sources"

def paper(entry):
    p,url=entry.split("\t")
    try:
        data,where=get(url)
        assert data.startswith(b"%PDF")
        digest=save(S/f"{p}_venue.pdf",data)
        return p,dict(url=where,sha256=digest)
    except Exception as e:
        print(p,repr(e),flush=True)
        return p,dict(url=url,error=repr(e))

def run():
    with ThreadPoolExecutor(max_workers=8) as pool:
        retrieved=dict(pool.map(paper,(ROOT/"configs/primary_fallbacks.tsv").read_text().splitlines()))
    for p,q in retrieved.items():
        if "error" in q:
            continue
        with fitz.open(S/f"{p}_venue.pdf") as doc:
            text="\n\n".join(f"--- page {i+1} ---\n{x.get_text()}" for i,x in enumerate(doc)).replace("\0","")
            out=S/f"{p}.txt"
            prior=out.stat().st_size if out.exists() else 0
            if not prior:
                out.write_text(text)
            q.update(page_count=len(doc),available_body=out.exists())
    (ROOT/"manifests/primary_fallbacks.json").write_text(json.dumps(retrieved,indent=2)+"\n")

if __name__=="__main__":
    run()
