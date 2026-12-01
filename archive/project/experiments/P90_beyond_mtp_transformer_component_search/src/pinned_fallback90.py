"""Direct source paths independently identified in authors' repository trees."""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from fetch_sources90 import get
ROOT=Path(__file__).resolve().parents[1]
PINS={z["key"]:z for z in json.loads((ROOT/"manifests/source_fetch.json").read_text())}
FILE={
 "QKNorm": [("QKNorm/layers.py","l2_norm|normalize|scal")],
 "CogView": [("mpu/sparse_transformer.py","sandwich|third_layernorm|fourth_layernorm")],
 "GLU": [("t5/models/gin/models/bi_v1.gin","gated")],
 "Switch": [("flaxformer/architectures/moe/routing.py","capacity|TokensChoose")],
}
def one(job):
    key, path, needle=job
    try:
        if key=="DeepSeekMoE":
            raw,_=get("https://huggingface.co/api/models/deepseek-ai/deepseek-moe-16b-base",max_bytes=500000)
            commit=json.loads(raw)["sha"]
            assert re.fullmatch(r"[0-9a-f]{40}",commit)
            url=f"https://huggingface.co/deepseek-ai/deepseek-moe-16b-base/resolve/{commit}/{path}"
        else:
            p=PINS[key]
            commit=p["code_commit"]
            url=f"https://raw.githubusercontent.com/{p['repo']}/{commit}/{path}"
        raw, final = get(url,max_bytes=500000)
        lines=raw.decode().splitlines()
        matches=[i for i,row in enumerate(lines,1) if re.search(needle,row,re.I)]
        assert matches,(key,path,needle)
        f=ROOT/"sources"/f"{key}_actual_{Path(path).name}"
        f.write_bytes(raw)
        return dict(key=key,path=path,code_url=url,redirected=final,code_commit=commit,local=str(f.relative_to(ROOT)),
                    sha256=sha256(raw).hexdigest(),matching_lines=matches[:30])
    except (OSError,ValueError,KeyError,AssertionError,RuntimeError) as e:
        return dict(key=key,path=path,error=repr(e))

with ThreadPoolExecutor(max_workers=5) as ex:
    q=list(ex.map(one,[(key,*p) for key,seq in FILE.items() for p in seq]+[
         ("DeepSeekMoE","modeling_deepseek.py","n_shared_experts|shared_experts|class MoEGate")]))
(ROOT/"manifests/official_pinned_source_files.json").write_text(json.dumps(q,indent=2)+"\n")
for r in q:
    print(r["key"],r.get("matching_lines",r.get("error")),flush=True)
