"""Build the cross-stage experiment table and hash the completed work."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor

from study50 import DATA, HERE, ROOT, RUNS, data, sha, weight


def summarize():
    names=["TOP","MuToR","LightMTP"]
    table={}
    for stage in names:
        p=DATA/f"{stage}_generation_results.json"
        if not p.exists():
            continue
        verdict=data(DATA/f"{stage}_decision.json")
        for row in data(p)["cells"]:
            a=row["arm"]
            if (a,row["decode"]) in table:
                continue
            model,h,step=weight(a)
            loc=RUNS/a.removesuffix("_clock")/"receipt.json"
            train=data(loc) if loc.exists() else None
            observed=data(DATA/"identity_lock.json")["reused"].get(a)
            active=train["counts"]["step_s"] if train else observed["training_active_s"] if observed else 0.
            if train and a.endswith("_clock"):
                active=train["time_match"]["active_s"]
            historical=data((ROOT/observed["path"]).parents[1]/"receipt.json") if observed else None
            contract=data(DATA/"identity_lock.json")["reused"]["M2"]
            standard=data((ROOT/contract["path"]).parents[1]/"receipt.json")
            training=train or historical
            counts=training["counts"] if training else {}
            params=(train["train_params"] if train else
                historical.get("params",standard["params"]) if historical else 51370496)
            flop=counts.get("estimated_train_flops",
                standard["counts"]["estimated_train_flops"] if a=="M5" else 0.)
            ckpt_counts=counts
            if train and a.endswith("_clock"):
                with (loc.parent/"updates.jsonl").open() as f:
                    prefix=[json.loads(next(f)) for _ in range(step)]
                ckpt_counts={k:sum(r[k] for r in prefix) for k in ("input_tokens","future_labels","estimated_train_flops")}
            table[a,row["decode"]]={**row, "first_stage":stage, "weight_sha256":h,
                "training_active_s":active,"train_param_count":params,
                "original_tokens":ckpt_counts.get("input_tokens",0),
                "future_supervision_positions":ckpt_counts.get("future_labels",0),
                "checkpoint_train_flops_est":ckpt_counts.get("estimated_train_flops",flop),
                "full_run_train_flops_est":flop,
                "checkpoint_step":step,"verdict":verdict.get(a,{}).get("verdict","CONTROL")}
    out=HERE/"reports/P50_experiment_summary.csv"
    if table:
        with out.open("w") as f:
            writer=csv.DictWriter(f,fieldnames=list(next(iter(table.values()))))
            writer.writeheader()
            writer.writerows(table.values())

    paths=sorted(DATA.glob("*_gpu_receipt.json"))+sorted(HERE.glob("*/attempt_*/*_gpu_receipt.json"))
    notes=["# P50 实测算力汇总","",
      "|阶段|GPU|启动状态|持卡秒|GPU·h|证据|","|---|---|---|---:|---:|---|"]
    total=0.
    for p in paths:
        r=data(p)
        total+=r["held_s"]
        notes.append(f'|{r["stage"]}|{r["host"]} GPU{r["index"]}|{r["status"]}|{r["held_s"]:.3f}|'
            f'{r["held_s"]/3600:.6f}|[{p.name}](../{p.relative_to(HERE)})|')
    notes += ["",f"总计 {total:.3f} 卡秒，{total/3600:.6f} GPU·h。计入失败冒烟及控制组生成，"
              "CPU 后端与最终统计在无 CUDA 的环境中完成。三个阶段均只用 GPU0。"]
    for stage in names:
        p=DATA/f"{stage}_cpu_receipt.json"
        if p.exists():
            r=data(p)
            notes.append(f'- {stage} CPU pipeline 墙钟 {r["wall_s"]:.2f} 秒（含等待生成），固定 {len(r["cores"])} 核，'
                f'{sum(job[2] for job in r["jobs"]):,} 条请求。')
    (HERE/"reports/P50_resource_summary.md").write_text("\n".join(notes)+"\n")


def manifest():
    # Keep sources and experimental evidence. Exclude disposable compiler and worker caches.
    skip={".git","__pycache__"}
    def keep(p):
        relative=p.relative_to(HERE)
        return not (set(relative.parts)&skip or (relative.parts[0]=="runtime") or p.name=="SHA256SUMS"
                    or p.is_symlink())
    paths=[p for p in HERE.rglob("*") if p.is_file() and keep(p)]
    dest=HERE/"SHA256SUMS"
    paths.sort()
    temporary=dest.with_suffix(".partial")
    assert not dest.exists()
    with temporary.open("x") as f, ThreadPoolExecutor(max_workers=8) as pool:
        for digest,p in zip(pool.map(sha,paths),paths,strict=True):
            f.write(f"{digest}  {p.relative_to(HERE)}\n")
    temporary.rename(dest)
    print(len(paths),dest)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--hash",action="store_true")
    opts=a.parse_args()
    summarize()
    if opts.hash:
        manifest()
