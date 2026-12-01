from concurrent.futures import ThreadPoolExecutor
from fetch_papers import ROOT, retrieve
import json

if __name__ == "__main__":
    alternatives=json.loads((ROOT/"configs/venue_fallbacks.json").read_text())
    pairs=[dict(key=k,arxiv="",repo=repo,paper_override=pdf) for k,(pdf,repo) in alternatives.items()]
    with ThreadPoolExecutor(max_workers=7) as pool:
        result=list(pool.map(retrieve,pairs))
    (ROOT/"manifests/source_fallbacks.json").write_text(json.dumps(result,indent=2)+"\n")
