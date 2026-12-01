"""Join reviewed primary paper facts with the archived PDF and code identities."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PREV = ROOT.parent / "P86_large_scale_transformer_innovation_search"
SOURCE = ROOT / "sources"
DATE = "2026-11-28"

def sha(path):
    return sha256(path.read_bytes()).hexdigest()

def path_for(path):
    return str(path.relative_to(ROOT.parent))

def relative_report(path):
    return ".." + str(path_for(path)).removeprefix(ROOT.name) if path.is_relative_to(ROOT) else "../../" + path_for(path)

def receipt(path):
    return dict(path=path_for(path), sha256=sha(path), bytes=path.stat().st_size)

def table(head, rows):
    return "\n".join("| " + " | ".join(str(v).replace("|", "/").replace("\n", " ") for v in row) + " |"
                     for row in [head, ["---"] * len(head), *rows])

fetch = {r["key"]: r for r in json.loads((ROOT / "manifests/source_fetch.json").read_text())}
editions = {
    "CoPE": "https://arxiv.org/html/2405.18719v2",
    "CogView": "https://proceedings.neurips.cc/paper/2021/file/a4d92e2cd541fca87e4620aba658316d-Paper.pdf",
    "Universal": "https://openreview.net/pdf?id=HyzdRiR9Y7",
    "DynaBERT": "https://papers.nips.cc/paper/2020/file/6f5216f8d89b086c18298e043bfe48ed-Paper.pdf",
    "VocabScale": "https://proceedings.neurips.cc/paper_files/paper/2024/file/cf5a019ae9c11b4be88213ce3f85d85c-Paper-Conference.pdf",
}
extra_sources = {}
pin_path = ROOT / "manifests/official_pinned_source_files.json"
if pin_path.exists():
    for z in json.loads(pin_path.read_text()):
        if "code_url" in z:
            assert sha(ROOT / z["local"]) == z["sha256"]
            extra_sources.setdefault(z["key"],[]).append(z)
module_path = ROOT / "manifests/official_modules.json"
if module_path.exists():
    for arm in json.loads(module_path.read_text()):
        for e in arm.get("evidence", []):
            if Path(e["local"]).suffix in (".md",".gin"):
                continue
            assert sha(ROOT / e["local"]) == e["sha256"]
            extra_sources.setdefault(arm["key"],[]).append(dict(code_url=e["pinned_url"],local=e["local"],
                path=e["upstream_path"],sha256=e["sha256"],matching_lines=e["named_matches"],code_commit=e["commit"]))
history_context = {
    "TalkingHeads":"P85 GatedAttention does output gating and P86 DCA mixes across layers. Neither mixes head weights on both sides of softmax.",
    "CoPE":"P18 graph relation bias and P67 serialization directly expose structural relationships. CoPE here learns content gates from the prefix.",
    "ReZero":"P85/P86 use zero-blended added branches. This adaptation family does not warrant an independent ReZero headline.",
    "CALM":"P33 exact speculative decoding and P58 request-level allocation are different cost axes. Any implementation must compare to these.",
    "MoD":"P58 request allocation does not train a per-token causal block skip. Preserve P58 decision.",
    "GLU":"P86 xIELU, SquaredReLU and DyT change pointwise operations. Multiplicative independent projections are distinct.",
}
fresh = []
for row in csv.DictReader((ROOT / "configs/literature_evidence.tsv").open(), delimiter="\t"):
    key = row["key"]
    q = fetch[key]
    body = SOURCE / f"{key}.txt"
    candidates = [SOURCE / f"{key}.pdf", SOURCE / f"{key}_venue.pdf"]
    archived = next((p for p in candidates if p.is_file() and p.stat().st_size > 10000), None)
    assert body.is_file() and body.stat().st_size >= 700, key
    body_kind = "published full text via browser, reviewer notes" if key in ("CogView", "Universal") else "archived full text"
    official = SOURCE / f"{key}_official_source.txt"
    r = {
        **row, "family": q["family"], "venue": "Preprint (2024); ICLR 2025 submission, acceptance unverified" if key=="CoPE" else q["venue"], "arxiv": q["id"],
        "paper": "https://arxiv.org/abs/" + q["id"], "edition": editions.get(key, q.get("pdf_url")),
        "revision": q.get("pdf_identity"), "body_verified": True, "in_window": 2020 <= int(row["year"]) <= 2026,
        "body": receipt(body), "body_kind": body_kind, "archive": receipt(archived) if archived else None,
        "code_repo": "https://github.com/" + q["repo"] if q.get("code_commit") else None,
        "code_commit": q.get("code_commit"), "code_url": q.get("code_url"),
        "code_evidence": receipt(official) if official.is_file() else None,
        "code_scope": ("repository documentation only" if q.get("code_file","").lower().startswith("readme")
                       else "versioned module/config" if q.get("code_file")
                       else "author's implementation in Appendix B" if key=="CoPE" else "not verified"),
        "checked_at": DATE, "history": history_context.get(key, "See P90 candidate deduplication. No earlier identical P90 implementation identified."),
    }
    if key == "CoPE":
        r["code_url"] = "https://arxiv.org/html/2405.18719v2#A2"
    if key in extra_sources:
        r["module_verified"] = extra_sources[key]
        r["code_scope"] = "versioned module body"
        r["code_url"] = extra_sources[key][0]["code_url"]
    fresh.append(r)

prev_key = {
    "Differential": ("Attention", 2025, "P86 actual run. P90 does not repeat subtractive paired attention."),
    "GatedAttention": ("Attention", 2025, "P85 actual run and STOP. Per-head output gating differs from QK normalization and head mixing."),
    "DyT": ("Normalization/Residual", 2025, "P86 trained and selected F0. P90 branch LayerNorm does not replace all norms with tanh."),
    "mHC": ("Normalization/Residual", 2026, "P86 trained and selected F0. P90 single-stream branch normalization does not add doubly stochastic multi-stream mixing."),
    "LayerSkip": ("Dynamic Depth", 2024, "Separate self-speculation concept. Compare with P33 and P58 before extending."),
    "DCA": ("Normalization/Residual", 2025, "P86 actual run. Reuse depth connections as history, no default re-run."),
    "M3Former": ("Normalization/Residual", 2026, "P86 actual run. Learned cross-layer mixing does not repeat a shared block as P90 does."),
    "DenseFormer": ("Normalization/Residual", 2024, "P85 trained and selected F0. No re-training."),
    "Engram": ("Embedding/Output", 2026, "P86 actual lookup-memory arm. P90 vocabulary factorization has no n-gram retrieval."),
    "Mega": ("Attention", 2023, "P86/P87 implemented its EMA subset. P90 attention variants have no recurrence over token order."),
    "DepthAttention": ("Attention", 2026, "P86 actual run. Head mixing differs from mixing values along layer depth."),
    "SATFormer": ("Attention", 2026, "P86 then P87 actual runs. P87 STOP. No re-run."),
    "HyperConnections": ("Normalization/Residual", 2025, "P86 actual run. Per-branch LayerScale uses fixed stream count."),
    "HiRes": ("Other architecture", 2026, "P86 actual run, selected F0. No repeated search over residual width."),
    "VWN": ("Other architecture", 2025, "P86 actual run. Virtual residual width differs from a small vocabulary factor."),
    "AttnRes": ("Other architecture", 2026, "P86 actual run, selected F0. No trainable depth-wide history in P90."),

}
pins = dict(line.split("  ",1)[::-1] for line in (PREV/"SHA256SUMS").read_text().splitlines() if "  " in line)
prior = json.loads((PREV/"manifests/literature_catalog.json").read_text())
for row in prior:
    key = row["key"]
    if key not in prev_key:
        continue
    p = PREV / row["evidence"]
    assert pins[row["evidence"]] == sha(p)
    family,year,overlap = prev_key[key]
    code = PREV / "sources" / (key + "_commit.txt")
    if key == "mHC":
        code = PREV / "sources/mHC-kernel_commit.txt"
    commit = re.search(r"[0-9a-f]{40}", code.read_text())[0] if code.exists() else None
    if code.exists():
        assert pins[str(code.relative_to(PREV))] == sha(code)
    fresh.append(dict(key=key,title=row["title"],authors=row["authors"],year=year,family=family,
        venue=("Preprint · Kimi Technical Report" if key == "AttnRes" else row["venue"].replace("预印本","Preprint")),arxiv=row["link"].rsplit("/",1)[-1],
        paper=row["link"],edition=row["link"],revision=None,body_verified=True,in_window=True,
        body=receipt(p),body_kind="P86 archived primary full text, SHA rechecked",archive=None,
        code_repo=row["code"] if row["code"].startswith("https") else None,code_commit=commit,
        code_url=row["code"] if row["code"].startswith("https") else None,code_evidence=receipt(code) if code.exists() else None,
        code_scope="P86 archived official repository identity" if commit else "author repository link only or unavailable",
        checked_at=DATE,mechanism=row["mechanism"],paper_result=row["original_effect"],compute=row["scope"],
        transfer_and_limits=row["transfer"],p90_fit=overlap,history=overlap))
assert len({r["key"] for r in fresh}) == len(fresh)
count = sum(x["body_verified"] and x["in_window"] for x in fresh)
assert count >= 40, count
from collections import Counter
counts = Counter(r["family"] for r in fresh if r["in_window"] and r["body_verified"])
targets = {"Attention":8,"FFN/MoE":8,"Normalization/Residual":6,"Position":6,"Dynamic Depth":6,
           "Embedding/Output":3,"Other architecture":3}
assert all(counts[k] >= n for k,n in targets.items()), counts
man = ROOT / "manifests/P90_literature_catalog.json"
man.write_text(json.dumps(fresh,ensure_ascii=False,indent=2)+"\n")
rows=[]
for r in fresh:
    name = f"[{r['title']}]({r['paper']})"
    source = f"[原文索引]({r['edition']})" if r["edition"] else "见论文"
    if r.get("code_url"):
        source += f" / [作者材料]({r['code_url']})"
    if r.get("code_commit"):
        source += " / `" + r["code_commit"][:12] + "`"
    if not r.get("code_url"):
        source += " / 代码未核查"
    rows.append([r["family"], name+" · "+r["authors"], f"{r['year']} · {r['venue']}", r["paper_result"],r["p90_fit"],source])
parts = ["# P90 Transformer 原始文献与实现\n",
         f"于 {DATE} 核查。2020–2026 正文已核查 **{count} 篇**，另附 UT 与 ACT 两篇先行工作。源作者的收益均以原任务为单位。特定仓库当前提交与论文中实验的训练提交可能不同。仅拿到 README 的项目按文档核查记，未找到代码写明。\n",
         "各家族正文数：" + " / ".join(f"{k} {counts[k]}" for k in targets) + "。\n",
         table(["方向", "论文与作者", "发表", "原论文的对照与结果", "适配判断", "来源"],rows),
         "\n## 逐篇数学、成本与迁移边界\n"]
for r in fresh:
    modules=" / ".join(f"[{e['path']}]({e['code_url']})，核查行 {e['matching_lines'][:8]}" for e in r.get("module_verified",[]))
    parts += [f"### {r['key']} · {r['title']}\n",
              f"机制：{r['mechanism']}\n\n成本：{r['compute']}\n\n迁移与限制：{r['transfer_and_limits']}\n\n去重：{r['history']}\n",
              f"原文证据：[{r['body_kind']}]({relative_report(ROOT.parent/r['body']['path'])})，SHA256 `{r['body']['sha256']}`。",
              f"实现证据等级：{r['code_scope']}。" + (f" {modules}。" if modules else "") + (f" [{r['code_commit']}]({r['code_repo']}/commit/{r['code_commit']})。" if r['code_repo'] and r['code_commit'] else "") + "\n"]
(ROOT/"reports/P90_literature_catalog.md").write_text("\n".join(parts)+"\n")
print(count, len(fresh))
