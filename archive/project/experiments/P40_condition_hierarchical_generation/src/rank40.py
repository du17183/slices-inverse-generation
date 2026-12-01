"""Score all preregistered research families and render the candidate shortlist."""
import csv
from io import StringIO
from pathlib import Path

root = Path(__file__).resolve().parents[1]
dims = ("algo", "open", "feasibility", "novelty", "measurement", "defense")
weights = (25, 20, 20, 15, 15, 5)
with (root / "data/candidate_scores.tsv").open() as stream:
    source = list(csv.DictReader(stream, delimiter="\t"))
for r in source:
    r["score"] = sum(w * int(r[k]) for k, w in zip(dims, weights, strict=True)) // 5
assert len(source) == 20
ranked = sorted(source, key=lambda r: (-r["score"], -int(r["measurement"]), -int(r["feasibility"]), r["id"]))
with (root / "data/ranked_candidates.csv").open("w",newline="") as stream:
    out = csv.DictWriter(stream, fieldnames=("rank", *ranked[0]))
    out.writeheader()
    for i,r in enumerate(ranked,1):
        out.writerow(dict(rank=i,**r))
lines = ["# P40 候选总表与前五项设计",
         "【主观估计】六项均为 0–5。按算法 25%、开源 20%、易实施 20%、可区分 15%、可量化 15%、答辩 5% 加权，满分 100。同分优先可测性、实施、ID。评分排序不覆盖数据门。作者图像/分子权重均未迁移。",
         "| 排名 | ID | 候选 | 六项分 | 总分 | 依据 | 准入 |",
         "|---:|---|---|---|---:|---|---|"]
for i,r in enumerate(ranked,1):
    vals="/".join(r[k] for k in dims)
    lines.append(f'| {i} | {r["id"]} | {r["candidate"]} | {vals} | {r["score"]} | {r["reason"]} | {r["entry"]} |')
assert [i["id"] for i in ranked[:5]]==["B04","A02","A01","B06","B01"]
detail=(root/"config/top5_design.md").read_text()
(root/"reports/P40_top_candidates.md").write_text("\n".join((*lines,"",detail)))
