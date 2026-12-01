from concurrent.futures import ThreadPoolExecutor
from fetch_papers import ROOT, get
import json, hashlib, subprocess

OPTIONS={
 "PerceiverAR":["https://arxiv.org/pdf/2202.07765v3","https://proceedings.mlr.press/v162/hawthorne22a/hawthorne22a.pdf?pdf=1","https://arxiv.org/html/2202.07765"],
 "GRAN":["https://papers.neurips.cc/paper/8678-efficient-graph-generation-with-graph-recurrent-attention-networks.pdf","https://arxiv.org/pdf/1910.00760v2","https://arxiv.org/html/1910.00760"],
 "InCoder":["https://openreview.net/pdf?id=hQwb-lbM6EL","https://arxiv.org/pdf/2204.05999v3","https://arxiv.org/html/2204.05999v3"]
}

def one(job):
    key,url=job
    try:
        data,end=get(url,90_000_000)
        if data.startswith(b"%PDF"):
            f=ROOT/"sources/venue"/f"{key}_{OPTIONS[key].index(url)}.pdf"
            f.write_bytes(data)
            subprocess.run(["gs","-q","-dBATCH","-dNOPAUSE","-sDEVICE=txtwrite","-dTextFormat=3",
                            "-sOutputFile="+str(f.with_suffix(".txt")),str(f)],timeout=35,check=True)
            return dict(key=key,url=end,sha256=hashlib.sha256(data).hexdigest(),file=str(f.relative_to(ROOT)))
        return dict(key=key,url=end,status="Not PDF")
    except Exception as err:
        return dict(key=key,url=url,error=repr(err))

if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=9) as pool:
        q=list(pool.map(one,[(key,url) for key,urls in OPTIONS.items() for url in urls]))
    (ROOT/"manifests/source_last_attempts.json").write_text(json.dumps(q,indent=2)+"\n")
    print(json.dumps(q,indent=2))
