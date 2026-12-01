"""Retrieve only primary paper bodies and source files with revision and content receipts."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import hashlib
import json
import re
import subprocess
import urllib.request
import urllib.error

import fitz

ROOT=Path(__file__).resolve().parents[1]
S=ROOT/"sources"
CONFIG=ROOT/"configs/moe_source_index.tsv"

def get(url, max_bytes=15_000_000):
    request=urllib.request.Request(url,headers={"User-Agent":"P91-literature-reproducers-contact/1.0"})
    with urllib.request.urlopen(request,timeout=28) as r:
        assert r.status==200
        data=r.read(max_bytes+1)
        if len(data)>max_bytes:
            raise ValueError("Primary source exceeds source-only byte budget")
        return data,r.url

def save(path,data):
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()

def acquire(info):
    key=info["key"]
    receipt=info.copy()
    handle=info["id"]
    try:
        paper,url=get(f"https://arxiv.org/pdf/{handle}")
        assert paper.startswith(b"%PDF")
        receipt["pdf_sha256"]=save(S/f"{key}.pdf",paper)
        receipt["pdf_url"]=url
        with fitz.open(stream=paper,filetype="pdf") as doc:
            parts=[page.get_text() for page in doc]
        text="\n\n".join(f"--- page {i+1} ---\n{x}" for i,x in enumerate(parts))
        (S/f"{key}.txt").write_text(text)
        receipt["pages"]=len(parts)
        receipt["pdf_identity"]=re.findall(r"arXiv:\s*[\w./-]+v\d+",text[:18000])
        receipt["linked_repos"]=list(dict.fromkeys(re.findall(r"https?://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+",text)))[:20]
    except (OSError,ValueError,AssertionError,RuntimeError) as e:
        receipt["paper_error"]=repr(e)
    project=receipt["repo"]
    if project:
        try:
            q=subprocess.run(["git","ls-remote",f"https://github.com/{project}.git","HEAD"],capture_output=True,text=True,check=True,timeout=12)
            commit=q.stdout.split()[0]
            assert re.fullmatch(r"[a-f0-9]{40}",commit)
            receipt["code_commit"]=commit
            choices=[info["file"]] if info["file"] else []
            choices.extend(("README.md","readme.md","README.rst"))
            for name in dict.fromkeys(choices):
                try:
                    raw,s=urlget(project,commit,name)
                except (OSError,ValueError):
                    continue
                receipt["code_file"]=name
                receipt["code_url"]=s
                receipt["code_sha256"]=save(S/f"{key}_official_source.txt",raw)
                break
        except (OSError,IndexError,AssertionError,subprocess.SubprocessError) as e:
            receipt["code_error"]=repr(e)
    print(key,receipt.get("pages"),receipt.get("code_commit"),receipt.get("code_file"),flush=True)
    return receipt

def urlget(project,commit,name):
    return get(f"https://raw.githubusercontent.com/{project}/{commit}/{name}",max_bytes=3_000_000)

def main():
    with CONFIG.open(newline="") as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    with ThreadPoolExecutor(max_workers=9) as pool:
        result=list(pool.map(acquire,rows))
    (ROOT/"manifests/source_fetch.json").write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":
    main()
