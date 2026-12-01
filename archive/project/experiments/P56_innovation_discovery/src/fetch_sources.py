"""Save exact upstream source snapshots and commit identities without importing packages."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request
import urllib.error

ROOT=Path(__file__).resolve().parents[1]/"literature"
SETTINGS={
 "mamba":("state-spaces/mamba","main",("", "mamba_ssm/modules/mamba_simple.py","mamba_ssm/modules/mamba2.py",
    "mamba_ssm/modules/mamba2_simple.py","mamba_ssm/modules/mamba3.py","mamba_ssm/models/mixer_seq_simple.py",
    "mamba_ssm/utils/generation.py","mamba_ssm/ops/triton/ssd_combined.py","mamba_ssm/ops/triton/selective_state_update.py",
    "mamba_ssm/ops/triton/mamba3/mamba3_siso_combined.py","mamba_ssm/ops/cute/mamba3/mamba3_step_fn.py","setup.py","README.md","pyproject.toml","LICENSE")),
 "hymba":("NVlabs/hymba","HEAD",("","README.md","LICENSE","setup.py","requirements.txt")),
 "jamba":("huggingface/transformers","v4.57.1",("","src/transformers/models/jamba/modeling_jamba.py",
       "src/transformers/models/jamba/configuration_jamba.py","docs/source/en/model_doc/jamba.md","setup.py")),
 "graphormer":("microsoft/Graphormer","HEAD",("","README.md","graphormer/modules/graphormer_layers.py","graphormer/models/graphormer.py")),
 "maskgae":("EdisonLeeeee/MaskGAE","HEAD",("","README.md","maskgae/model.py")),
 "matformer":("YKQ98/Matformer","HEAD",("","README.md","matformer/models/pyg_att.py")),
 "llamppl":("probcomp/hfppl","HEAD",("","README.md","hfppl/__init__.py")),
 "faenet":("vict0rsch/faenet","HEAD",("","README.md","faenet/model.py")),
}

def get(url):
    try:
        req=urllib.request.Request(url,headers={"User-Agent":"P56-source-audit","Accept":"application/json"})
        with urllib.request.urlopen(req,timeout=12) as stream:
            b=stream.read(2_000_001)
            if len(b)>2_000_000: return None,"size limit"
            return b,str(stream.status)
    except (urllib.error.URLError,TimeoutError) as exc:
        return None,str(exc)

def github(x):
    alias,(repo,ref,files)=x
    record={"repo":"https://github.com/"+repo,"requested_ref":ref,"date":"2026-11-25","files":{}}
    b,result=get(f"https://api.github.com/repos/{repo}/commits/{ref}")
    if b is None:
        key=ref if ref=="HEAD" else ("refs/tags/"+ref if ref.startswith("v") else "refs/heads/"+ref)
        try:
            refout=subprocess.check_output(["git","ls-remote",record["repo"]+".git",key,key+"^{}"],
                timeout=18,text=True).splitlines()
            commit=refout[-1].split()[0]
            identity="git ls-remote"
        except (subprocess.SubprocessError,IndexError) as e:
            return alias,dict(record,status=result,ref_error=str(e))
    else:
        commit=json.loads(b)["sha"]
        identity="GitHub API"
    record.update(commit=commit,status=identity)
    here=ROOT/"sources"/alias
    here.mkdir(parents=True,exist_ok=True)
    if b is not None:
        (here/"commit.json").write_bytes(b)
    else:
        (here/"git_ref.txt").write_text("\n".join(refout)+"\n")
    for path in files:
        url=f"https://raw.githubusercontent.com/{repo}/{commit}/{path}" if path else f"https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1"
        b,code=get(url)
        row={"http":code,"url":url}
        if b is not None:
            rel=path or "tree.json"
            target=here/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(b)
            row.update(sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
        record["files"][path or "tree.json"]=row
    return alias,record

def hub(repo):
    b,status=get(f"https://huggingface.co/api/models/{repo}")
    out={"repo":repo,"http":status}
    if b:
        j=json.loads(b)
        out.update(commit=j["sha"],gated=j.get("gated"),files=[v["rfilename"] for v in j["siblings"]])
        (ROOT/f'hf_{repo.replace("/","_")}.json').write_bytes(b)
    return out

def main():
    with ThreadPoolExecutor(max_workers=8) as pool:
        results=dict(pool.map(github,SETTINGS.items()))
        models=list(pool.map(hub,(
          "state-spaces/mamba-130m","state-spaces/mamba2-130m","state-spaces/mamba3-siso-893m",
          "nvidia/Hymba-1.5B-Base","ai21labs/Jamba-v0.1")))
    b,code=get("https://huggingface.co/api/models/nvidia/Hymba-1.5B-Base")
    if b:
        j=json.loads(b); revision=j["sha"]
        for rel in ("modeling_hymba.py","configuration_hymba.py","config.json","README.md","requirements.txt"):
            url=f"https://huggingface.co/nvidia/Hymba-1.5B-Base/resolve/{revision}/{rel}"
            bit,status=get(url)
            record={"url":url,"http":status}
            if bit:
                path=ROOT/"sources/hymba_hf"/rel
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(bit)
                record.update(bytes=len(bit),sha256=hashlib.sha256(bit).hexdigest())
            results.setdefault("hymba_hf",{"repo":"https://huggingface.co/nvidia/Hymba-1.5B-Base","commit":revision,"date":"2026-11-25","files":{}})["files"][rel]=record
    (ROOT/"source_manifest.json").write_text(json.dumps({"git":results,"hub":models},indent=2)+"\n")
    for key,entry in results.items():
        print(key,entry.get("commit"),[(k,v["http"]) for k,v in entry.get("files",{}).items()],flush=True)

if __name__=="__main__":
    main()
