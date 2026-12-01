"""Read-only capture of relevant source modules at pinned official revisions."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import re
import sys

from fetch_sources90 import get, urlget

ROOT=Path(__file__).resolve().parents[1]
PINS={r["key"]:r for r in json.loads((ROOT/"manifests/source_fetch.json").read_text())}
LOOK={
  "QKNorm": (r"(?:attention|transformer)\.py$",r"norm|qproj|scale",4),
  "Sigmoid": (r"(?:fmha|sigmoid|flash).*\.(?:py|cu|h|hpp|cuh)$",r"sigmoid",8),
  "GQA": (r"dense_attention\.py$",r"group|multi.?query|key",3),
  "GLU": (r"(?:transformer_layers|mesh_transformer)\.py$",r"swiglu|geglu|gated.?gelu|feed_forward",4),
  "Switch": (r"(?:routing|moe_layers)\.py$",r"tokens.choose|top.?k|capacity",5),
  "DeepSeekMoE": (r"modeling.*\.py$",r"shared_experts|experts_per_tok",6),
  "NormFormer": (r"transformer_layer\.py$",r"scale_heads|scale_attn|scale_fc",3),
  "CogView": (r"transformer\.py$",r"sandwich|third_layernorm|fourth_layernorm",4),
  "FIRE": (r"functional_interpolation/.+\.(?:py|gin)$",r"interpolation|functional",6),
  "ALiBi": (r"transformer\.py$",r"alibi|get_slopes",6),
  "RoPE": (r"transformer.*\.py$",r"rotary|sinusoidal",6),
  "LayerScale": (r"cait_models\.py$",r"gamma_1|gamma_2",3),
  "ALBERT": (r"modeling\.py$",r"embedding_hidden_mapping_in|embedding_size",3),
  "Universal": (r"universal_transformer\.py$",r"recurrent|recurrence|act_",3),
}

def matches(key):
    p=PINS[key]
    if not p.get("code_commit"):
        return dict(key=key,error="unverified repository revision")
    name,code=p["repo"],p["code_commit"]
    pattern,contents,num=LOOK[key]
    try:
        raw,url=get(f"https://api.github.com/repos/{name}/git/trees/{code}?recursive=1",max_bytes=6_000_000)
        tree=json.loads(raw)
        candidates=sorted((x["path"] for x in tree["tree"] if x["type"]=="blob" and x.get("size",0)<500000 and re.search(pattern,x["path"],re.I)), key=lambda z:(z.count("/"),len(z),z))
    except (OSError,KeyError,ValueError,RuntimeError) as exc:
        if not p.get("code_file"):
            return dict(key=key,error=repr(exc))
        candidates=[p["code_file"]]
    hits=[]
    error=[]
    for file in candidates[:num]:
        try:
            raw,url=urlget(name,code,file)
        except (OSError,ValueError,RuntimeError) as exc:
            error.append([file,repr(exc)])
            continue
        strings=raw.decode("utf-8",errors="replace").splitlines()
        n=[i for i,line in enumerate(strings,1) if re.search(contents,line,re.I)]
        if n:
            path=ROOT/"sources"/f"{key}_module_{len(hits)+1}.{Path(file).suffix.lstrip('.') or 'txt'}"
            path.write_bytes(raw)
            hits.append(dict(upstream_path=file,pinned_url=url,commit=code,named_matches=n[:25],
                             local=str(path.relative_to(ROOT)),sha256=hashlib.sha256(raw).hexdigest()))
    return dict(key=key,evidence=hits,filename_candidates=len(candidates),errors=error)

def run():
    with ThreadPoolExecutor(max_workers=5) as ex:
        rows=list(ex.map(matches,tuple(LOOK)))
    (ROOT/"manifests/official_modules.json").write_text(json.dumps(rows,indent=2)+"\n")
    for r in rows:
        print(r["key"],len(r.get("evidence",[])),flush=True)
if __name__=="__main__":
    run()
