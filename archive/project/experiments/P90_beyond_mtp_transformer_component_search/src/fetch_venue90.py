from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import fitz

ROOT=Path(__file__).resolve().parents[1]
S=ROOT/"sources"

def fetch(line):
    key,url=line.split("\t")
    path=S/f"{key}_published.pdf"
    try:
        p=subprocess.run(["curl","-LfsS","--max-time","28",url,"-o",str(path)],capture_output=True,text=True,timeout=30)
        return key,url,p.returncode,p.stderr
    except subprocess.TimeoutExpired as e:
        return key,url,124,repr(e)

def run():
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(fetch,(ROOT/"configs/venue_sources.tsv").read_text().splitlines()))
    logs={}
    for key,url,code,error in rows:
        logs[key]=dict(url=url,exit=code,error=error)
        path=S/f"{key}_published.pdf"
        if code==0:
            with fitz.open(path) as doc:
                text="\n\n".join(f"--- page {i+1} ---\n{x.get_text()}" for i,x in enumerate(doc)).replace("\0","")
                (S/f"{key}.txt").write_text(text)
                logs[key]["pages"]=len(doc)
        print(key,logs[key],flush=True)
    (ROOT/"manifests/venue_sources.json").write_text(json.dumps(logs,indent=2)+"\n")
if __name__=="__main__":
    run()
