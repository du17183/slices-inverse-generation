"""Save author sources and extract local text for methodology and ablation review."""
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def get(url, cap):
    request = urllib.request.Request(url, headers={"User-Agent": "academic-source-reader/1.0"})
    with urllib.request.urlopen(request, timeout=14) as response:
        body = response.read(cap + 1)
        if len(body) > cap:
            raise ValueError("source exceeded byte limit")
        return body, response.url


def retrieve(row):
    key = row["key"]
    pdf = ROOT / "sources" / f"{key}.pdf"
    paper = row["paper_override"] or f"https://arxiv.org/pdf/{row['arxiv']}"
    attempts = [paper]
    if row["arxiv"]:
        attempts += [f"https://arxiv.org/pdf/{row['arxiv']}v1"]
    row["pdf_failures"] = []
    for try_url in attempts:
        try:
            body, url = get(try_url, 24_000_000)
            assert body.startswith(b"%PDF")
            pdf.write_bytes(body)
            row.update(pdf_url=url, pdf_sha256=sha256(body).hexdigest())
            text = pdf.with_suffix(".txt")
            subprocess.run(["gs", "-q", "-dBATCH", "-dNOPAUSE", "-sDEVICE=txtwrite",
                            "-dTextFormat=3", "-sOutputFile="+str(text), str(pdf)], timeout=25, check=True)
            if not text.stat().st_size:
                raise ValueError("empty PDF text")
            break
        except (AssertionError, OSError, ValueError, subprocess.SubprocessError) as error:
            row["pdf_failures"].append([try_url, repr(error)])
    repo = row["repo"]
    if repo:
        try:
            p = subprocess.run(["git", "ls-remote", f"https://github.com/{repo}.git", "HEAD"],
                               capture_output=True, text=True, check=True, timeout=14)
            revision = p.stdout.split()[0]
            assert re.fullmatch("[0-9a-f]{40}", revision)
            row["commit"] = revision
            names = {"HNet":"hnet/models/hnet.py","BLT":"bytelatent/model/blt.py","MatterGPT":"MatterGPT/1_train_generate/model.py",
                     "GraphRNN":"model.py","GRAN":"model/gran_mixture_bernoulli.py","PointerGenerator":"model.py",
                     "PICARD":"picard/src/Language/SQL/SpiderSQL/Parse.hs","TransformerXL":"pytorch/mem_transformer.py",
                     "PerceiverAR":"perceiver_ar/perceiver_ar_model.py","Graphormer":"graphormer/modules/graphormer_graph_encoder_layer.py"}
            row["source"] = {}
            for name in dict.fromkeys(filter(None,(names.get(key),"README.md","readme.md"))):
                try:
                    raw, url = get(f"https://raw.githubusercontent.com/{repo}/{revision}/{name}", 2_000_000)
                    output = ROOT / "sources" / (key + "_" + name.replace("/", "_"))
                    output.write_bytes(raw)
                    row["source"][name] = dict(url=url, sha256=sha256(raw).hexdigest())
                    if "README" in name.upper():
                        break
                except (ValueError, OSError):
                    continue
        except (IndexError, AssertionError, OSError, subprocess.SubprocessError) as error:
            row["code_error"] = repr(error)
    print(key, bool(row.get("pdf_sha256")), row.get("commit"), flush=True)
    return row


if __name__ == "__main__":
    with (ROOT / "configs/literature.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    with ThreadPoolExecutor(max_workers=10) as pool:
        records = list(pool.map(retrieve, rows))
    (ROOT / "manifests/source_fetch.json").write_text(json.dumps(records, indent=2) + "\n")
