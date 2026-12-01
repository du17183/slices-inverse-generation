"""Render CPU historical diagnostic without changing any P92 artifact."""
from prep import ROOT, read, sha
from report93 import f, table, reference_table

folder=ROOT/"manifests/references/9201"
report=ROOT/"reports/P93_historical_PRA_attribution.md"
tag="## 128 个既有留出结构的补充分解"
v=[(9201,k,read(folder/f"{k}.json")) for k in ("MLE","K2","PRA")]
for _,k,x in v:
    assert sha(folder/f"{k}.npz")==x["file_sha"]
values=[(k,a["n"],f(100*a["raw_probability"],4),f(100*a["off_probability"],4) if "off_probability" in a else "—",
         f(100*a["perm_probability"],4) if "perm_probability" in a else "—",f(a.get("gate"),4),f(x["condition_swap"]["delta"],5))
        for _,k,x in v for a in (x["overall"],)]
p=v[-1][-1]
q=p["distance"]
short=q["0–32"]
long=q[">96"]
old=report.read_text().split(tag,1)[0].rstrip()
text=tag+"\n\n"+table(("方法","端点数","真值均概率%","关闭指针%","可见键逆序%","门控质量","128结构置换 ΔNLL"),values)
text+=f"\n裸指针短距 Top1 为 {100*short['pointer_top1']:.2f}%，>96 为 {100*long['pointer_top1']:.2f}%。可见键逆序降低真值概率，实际融合的真值均概率也低于同权重关闭分支。当前结果支持指针对分布有实际影响，结构改善是否由这一路径引起仍需受控端点实验。不能凭键范数或余弦读数认定主干遗忘。冻结生成只保存了回绝次数、主动节点上限和 EOS 回绝计数，拒绝的逐步 Token 身份没有保存。下表用固定真实前缀的类别和排名归因，避免把教师前缀代替自由生成。\n\n"
text+="### 距离\n\n"+reference_table(v,"distance")+"\n### 节点数\n\n"+reference_table(v,"node_sizes")
text+="\n### 声明位置\n\n"+reference_table(v,"declaration_position")
text+="\n[候选与分布 NPZ](../manifests/references/9201/)。\n"
replay=[read(folder/f"{k}_saved_prefix_replay.json") for _,k,_ in v]
rows=[(p["arm"],p["n"],p["active"],p["gpu_total"],p["cpu_total"],p["mismatched_counts"]) for p in replay]
role_rows=[(p["arm"],q["phase"],q["role"],q["n"]) for p in replay for q in p["classifications"]]
text+="\n## 原生成前缀的 C2 拒绝分类\n\n"
text+="逐条重放已保存的 Token 前缀计算 argmax 和原生 C2 掩码。没有重新随机采样。每条 CPU 拒绝次数与原 GPU 日志一致。保存了每个拒绝的阶段、词元和节点数。此比较使用各模型自己的已生成前缀，类别分布差异同时包含模型分布和前缀分布的影响。\n\n"
text+=table(("方法","请求","活跃掩码步","GPU拒绝","CPU重算","逐请求不一致"),rows)+"\n"
text+=table(("方法","阶段","被拒类别","次数"),role_rows)
report.write_text(old+"\n\n"+text)
