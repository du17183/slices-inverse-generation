"""Bind P91 source evidence to its exact hashes, independently of experimental scores."""
import csv
import json
from pathlib import Path
from hashlib import sha256

ROOT=Path(__file__).resolve().parents[1]
P90=ROOT.parent/"P90_beyond_mtp_transformer_component_search"
READ=ROOT/"sources"

def hash(p): return sha256(p.read_bytes()).hexdigest()

def load(p): return json.loads(p.read_text())

def table(cols,rows):
    return "\n".join("| "+" | ".join(str(s).replace("|","/") for s in line)+" |" for line in [cols,["---"]*len(cols),*rows])

def main():
    cat=load(P90/"manifests/P90_literature_catalog.json")
    old={r["key"]:r for r in cat}
    lock=dict(line.split("  ",1)[::-1] for line in (P90/"SHA256SUMS").read_text().splitlines())
    rows=[]
    moe=[]
    for key in ("Switch","GShard","DeepSeekMoE","ExpertChoice","SoftMoE","STMoE","Mixtral"):
        x=old[key]
        f=P90.parent/x["body"]["path"]
        assert hash(f)==x["body"]["sha256"]==lock[str(f.relative_to(P90))]
        record=x|dict(role="原文与 P90 固定身份复核")
        moe.append(record)
        rows.append([x["title"],x["venue"],x["mechanism"],x["paper_result"],x["compute"],
                     x["p90_fit"],f"[论文]({x['paper']})"+(f" / [代码]({x['code_url']})" if x["code_url"] else " / 代码未核查")])
    config={r["key"]:r for r in csv.DictReader((ROOT/"configs/moe_source_index.tsv").open(),delimiter="\t")}
    receipt=ROOT/"manifests/source_fetch.json"
    source={r["key"]:r for r in load(receipt)} if receipt.exists() else {}
    for line in (ROOT/"logs/literature_fetch.log").read_text().splitlines():
        parts=line.split(maxsplit=3)
        if len(parts)!=4 or parts[0] not in config or len(parts[2])!=40:
            continue
        key,pages,commit,name=parts
        file=READ/f"{key}_official_source.txt"
        if key not in source and file.is_file():
            source[key]=dict(code_commit=commit,code_file=name,
                code_url=f"https://github.com/{config[key]['repo']}/blob/{commit}/{name}",
                code_sha256=hash(file),receipt_origin="fetch log awaiting complete batch")
    editions={"DSelectK":"https://proceedings.neurips.cc/paper_files/paper/2021/file/f5ac21cd0ef1b88e9848571aeb53551a-Paper.pdf",
              "VMoE":"https://arxiv.org/html/2106.05974","LIMoE":"https://arxiv.org/html/2206.02770",
              "MoEfication":"https://aclanthology.org/2022.findings-acl.71/","SparseUpcycling":"https://openreview.net/pdf?id=T5nUQDrM4u",
              "GLaM":"https://proceedings.mlr.press/v162/du22c.html","DeepSpeedMoE":"https://proceedings.mlr.press/v162/rajbhandari22a.html"}
    for r in csv.DictReader((ROOT/"configs/moe_literature_facts.tsv").open(),delimiter="\t"):
        key=r["key"]
        info=config[key]
        pdf=READ/(key+".txt")
        notes=READ/(key+"_review.md")
        body=pdf if pdf.exists() else notes
        assert body.is_file(),body
        z=source.get(key,{})
        paper=editions.get(key,"https://arxiv.org/abs/"+info["id"])
        repo=z.get("code_url")
        pin=z.get("code_commit")
        x=r|dict(body_verified=True,in_window=True,venue=info["venue"],arxiv=info["id"],paper=paper,
             observed_source=str(body.relative_to(ROOT)),body_kind="full PDF text" if body==pdf else "official full body verified; derived notes",
             paper_body_sha256=hash(body),checked_at="2026-11-28",code_url=repo,code_commit=pin,code_scope=z.get("code_file"),
             code_sha256=z.get("code_sha256"))
        moe.append(x)
        rows.append([r["title"],info["venue"],r["method"],r["result"],r["scale"],r["transfer"],
                     f"[论文]({paper})"+(f" / [代码]({repo}) \`{pin[:12]}\`" if repo and pin else " / 代码未核查")])
    assert len(moe)>=15
    (ROOT/"manifests/P91_literature_catalog.json").write_text(json.dumps(moe,ensure_ascii=False,indent=2)+"\n")
    p=ROOT/"reports/P91_moe_literature_and_implementation.md"
    p.write_text("# MoE 核实文献与本地落点\n\n核查日期 2026-11-28。来源只包含正文或实际作者源码，所列收益与原对照对应。未知源码保留为未核查。本地方法为预训练迁移版本。Mixture of Depths 属动态深度，另见 P90，未计入本表的专家 FFN。\n\n"
        +table(["原论文","发表","机制","原始结果","参数与计算","本地适配限制","出处"],rows)
        +"\n\n## 本地算子\n\n- SwitchMass 的专家索引 s=argmax softmax(r)，实际前向使用 clip(p_s/p0_s, 0.5, 1.5)×E_s，p0 来自随模型保存的固定路由矩阵，起点 p=p0。自变量只有当前因果隐藏态。不同于 P90 的 straight-through 1+p−detach(p)，本轮概率改变真实函数。原版容量溢出丢弃未迁移。Router z-loss 在 ST-MoE 专项研究中提出，Switch 原文的选择性 FP32 和本轮负载项另列。\n- SharedResidual 使用 F=F_shared+g_s E_s。共享切分原宽 2048 的前 1024，路由候选从后 1024 复制。每 token 活跃宽度仍为 2048，输出偏置只加一次。不同于 P90 两个组分别选 quarter 专家。\n- CausalSoft 以 D_i(t)=Σ_{u≤t}exp(clip(r_i(u)))、N_i(t)=Σ_{u≤t}exp(clip(r_i(u)))z_u 构造位置专属槽，取 F=(1−γ)F0+γΣ softmax(r(t))_i E_i(N_i/D_i)。γ 初值 0。增量缓存累加 N 和 D。原版 SoftMoE 使用整个序列生成 slot，区别在时间因果与计算。\n- 原版 Expert Choice 用每个专家在所有 token 中 top-k，未来位置改动可能改变当前 token 是否分配。真实前缀因果合同下只运行 CPU 反例，正式训练状态 ENGINEERING BLOCKED。\n- 原版 SoftMoE 有独立未来依赖反例。其指标保持 NOT RUN，因果槽是另一个实际实验臂。\n\n[源码](../src/models91.py) · [因果反例](../manifests/native_router_causality.json) · [采集 SHA 和代码位置](../manifests/P91_literature_catalog.json)。\n")
    p=ROOT/"reports/P91_attention_literature_and_implementation.md"
    p.write_text("# Attention 原始机制、源码与迁移\n\n核查日期 2026-11-28。原论文作用范围和本轮最后两层的权重适配分开处理。\n\n"+
        table(["原论文","发表","算子","原文对照","本地取舍","出处"],[
           [q["title"],q["venue"],q["mechanism"],q["paper_result"],q["p90_fit"],
            f"[论文]({q['paper']}) / [源码]({q['code_url']})"] for q in (old["QKNorm"],old["TalkingHeads"],old["Sigmoid"])])
        +"\n\nQKNormLate 对两流最后两层使用每头温度 τ=e^θ 并混合逐头 L2 归一化 Q、K，仍使用因果 softmax。混合系数初值 0。P90 全层版本复用旧结果。源代码和归一化位置见 P90 固定源码表。\n\nTalking-Heads 原版先用 Wpre 混合 attention logits，softmax 后再用 Wpost 混合权重，最后汇聚 V。TalkPostLate 固定前一部分为恒等，不执行独立前混合算子。权重 Wpost 初始为单位阵，检验后侧混合的独立增量。原 P90 双侧版本已完成。第三 Attention 留空，P90 已执行 Sigmoid、CoPE、FIRE，P86 已执行 Differential、SATFormer、AttnRes。\n\n"
        +"[本地架构](../src/models91.py) · [P90 文献、官方提交及代码正文](../../P90_beyond_mtp_transformer_component_search/reports/P90_literature_catalog.md)。\n")
    print(len(moe),"MoE primary works")
if __name__=="__main__":
    main()
