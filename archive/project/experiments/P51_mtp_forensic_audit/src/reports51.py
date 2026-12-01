"""Render the 13 P51 deliverables from archived and recomputed evidence."""
import csv
import json
from pathlib import Path

from common51 import DATA, EXP, HERE, P46, P48, P50, REPORT, ROOT, dump, fmt_ci, load, provenance, read


def report(name,body):
    (REPORT/f"P51_{name}.md").write_text(body.strip()+"\n")


def top_reports():
    data=load(DATA/"top_summary.json")
    n=data["runs"]["A_train"]["labels"]
    s=data["runs"]["A_train"]["stats"]
    q=data["runs"]["A_val"]
    p=load(P50/"runs/T4/receipt.json")["validation"]
    retained=[l.split("  ",1)[1] for l in read(P50/"SHA256SUMS").splitlines()]
    suspects=[name for name in retained if "/source/" not in name and ("logit" in name.lower() or "prediction" in name.lower())]
    assert not suspects
    report("TOP_precision_audit",f"""
# TOP FP16 数值精度复核

**【已直接核查】V0 精确复现 {s['fp16_top_ties']:,}/{n:,} 个训练首分并列（{s['fp16_top_ties']/n:.4%}），这些并列全部由 FP16 写入量化产生。** 验证独立重建为 {q['stats']['fp16_top_ties']:,}/{q['labels']:,}。相同窗口的 V1 FP32 和 V2 均得到每个真实位置唯一的最高分。

- 从 P43 封存 Token ID 和 A_train/A_val 清单重新计算整数首次出现距离。真 EOS 保留，越界/填充不成为候选。按序列隔离，没有跨晶体读取。对所有真实位置验证独立距离逻辑的 FP16 投影与 P50 历史函数逐元素相等。
- V1 以 FP32 存 4096−d 后稳定归一化。V2 先在整数域消除公共偏移，计算 −d 的 logsumexp，再存 log p。两者实际最大概率差为 {data['runs']['A_train']['metric']['fp32_v2_max_abs']:.3g}。V2 的缺席项为 −∞，实际空目标行的权重全零。
- {data['edge_cases_pass']} 项合成数值边界验证覆盖短窗/长窗、重复词、未知词表 ID、padding、空目标及极大公共偏移。W=2²⁵ 的 V1 已可能连一位整数差也丢失，V2 在该测试保留顺序。FP32 log-softmax、ListNet 和空行零梯度另用确定性数值测试通过，位于 [测试回执](../data/listnet_numeric_test.json)。这些数值来自测试输入。
- **【无法核查】P50 实际排序头 logits、模型 ListNet 的 V0/V1 差、梯度方向/范数/异常比例。** 检索 P50 完整 SHA 清单、T4 运行目录、逐请求 `raw.json`、训练和验证写出路径 `train50.py`、`sample47.py`。保留了 loss/rank/top-k 聚合和生成 ID，缺失逐位置 TOP logits。P51 没有生成新的模型输出。对任意同一组 logits，预测侧 ∂L/∂z 的差可以解析写成 p₀−p₁（每个有效位置、未除以平均分母），实际网络梯度还依赖对应 Jacobian。
- **【由数据推断】** 量化使目标信息明显改变；已有训练/生成结果仍不足以判定这是否是 TOP 失败的原因。P50 的 STOP 保持。

[训练 NPZ](../data/TOP_A_train_targets.npz) · [验证 NPZ](../data/TOP_A_val_targets.npz) · [输入 SHA](../data/inputs_top.csv) · [V0/V1/V2 数据说明](../data/TOP_target_archive.md)
""")
    role_lines=["|最近目标角色|训练位置|V0 首分并列数|比例|V1/V2 并列|","|---|---:|---:|---:|---:|"]
    for k,r in data["runs"]["A_train"]["roles"].items():
        role_lines.append(f"|{k}|{r['positions']:,}|{r['top_tied']:,}|{r['top_tied']/r['positions']:.3%}|0|")
    w=list(csv.DictReader((DATA/"TOP_A_train_ties.csv").open()))
    windows=[r for r in w if r["role"]=="ALL"]
    report("TOP_tie_analysis","""
# TOP 并列来源和分层

【已直接核查】每个有限词表候选只取一次首现。在一个位置，两个相异真实 Token 不可能有相同的整数首次出现距离。重复出现的同一 Token 仍是一个词表项。43,649,809 个缺席项及约 35.49 亿对缺席－缺席组合自然同为 −∞，排除在有限排名。1,048,858 / 58,642,320 个有效候选对在 FP16 下由严格有序变成并列。训练集没有全空真实行。

"""+ "\n".join(role_lines)+"""

【已直接核查】按候选自身首现角色归类的“任意有限并列”和“进入并列第一”在候选角色 CSV 中另报。按首次出现偏移 d 逐级累计，d=0 是紧邻的真正下一 Token，d=1 是之后一位。U、V 是解析器记录的两个节点编号槽。EOS 是样本内最后一个真实标签，作为最邻近目标时仅自己出现。

|W|FP16 并列 / %|FP32 与稳定版|
|---:|---:|---:|
"""+ "\n".join(f"|{r['window']}|{float(r['tie_rate'])*100:.3f}|0|" for r in windows)+"""

窗口表只是诊断。W=512 已覆盖所有本队列长度，不同 FP16 偏移仍会改变量化，P51 不用此表重新选择正式窗口。

[位置角色](../data/TOP_A_train_ties.csv) · [候选角色](../data/TOP_A_train_candidate_roles.csv) · [首次距离](../data/TOP_A_train_first_distance.csv) · [相同验证统计](../data/TOP_A_val_ties.csv)
""")
    lines=["|指标|V0|V1|V2|","|---|---:|---:|---:|"]
    m=data["runs"]["A_train"]["metric"]
    for label,key,den in (("目标平均熵（nat）","entropy",n),("真正下一 Token 概率质量","nearest_prob",n),
             ("词表序破平局的 top-1 准确率","top1_vocab_first",n),("Top-5 对全部有限未来词召回","recall5_n",s["finite_items"]),
             ("Top-5 对真正最近五个词召回","nearest5_n",m["nearest5_den"])):
        vals=[f"{m[key+str(i)]/den:.5f}" for i in range(3)]
        lines.append(f"|{label}|{'|'.join(vals)}|")
    report("TOP_target_information",f"""
# TOP 目标信息量和已有学习证据

【已直接核查】训练清单固定 W=4096。

{chr(10).join(lines)}

- 平均有限候选 {s['finite_items']/n:.2f}，V0 有效排序等级 {s['rank_levels_sum']/n:.2f}，V1/V2 恢复为 {s['finite_items']/n:.2f}。以整数顺序为参照，合并同位置有限候选对的 V0 Kendall τ-b 为 {s['kendall_tau_b_finite_pooled']:.5f}，V1/V2 为 1；FP16 合并近邻，未反转严格顺序。V0 在首分集合内均匀打破并列的理论准确率 {m['random_tie_exact_top1']/n:.2%}。这里所有 top-k 指标都是目标本身的可辨性。
- V0 与 V1 每位置目标分布平均总变差 {m['tv_sum']/n:.5f}。presence recall 几乎无法辨别靠前词被打平；最邻近位置的权重及排序分辨率对结构预测更直接。
- 【已直接核查】从 P50 已保存固定验证汇总，T4 排序损失 {p['0']['aux_loss']:.3f}→{p['2000']['aux_loss']:.3f}，原目标和模型排序的关联 {p['0']['target_proximity_rank_corr']:.3f}→{p['2000']['target_proximity_rank_corr']:.3f}。这说明在量化目标下学到可重复读取的监督信号。P51 核对原收据，缺失逐位置预测，无法独立重算这些预测指标或核查 FP32 后模型效果。
- 【由数据推断】P50 的 U top‑1 对 K=2 提升 0.70 pp，四角色同时区间 [+0.09,+1.30]，相对 W3 提升 0.83 pp [+0.24,+1.41]；真正可用的结构信号值得做受限的数值对照。物理/生成收益仍未获证实，原方案的 C2 与 H1 明显退化。

[完整统计](../data/top_summary.json) · [P50 TOP Pilot](../../P50_mtp_future_supervision_research/TOP/reports/P50_TOP_pilot.md)
""")
    report("TOP_implementation_difference","""
# TOP 论文、作者训练实现与 P50 迁移契约

|比较处|论文 §4 / Alg. 1|作者正式训练路径|P50|P51 实施|
|---|---|---|---|---|
|距离及窗口|按首次出现距离，数学中省略统一平移后的差值|输入左移，d=0 枚举紧邻词，0≤d<W，默认 4096|沿正式 kernel 约定，每条 SLICES 独立|`first_distances` 从历史 IDs 独立恢复；保留窗口|
|缺席和 pad|缺席分值 −∞|忽略指定 PAD、非法 ID，Triton 输出 −∞|y pad=-100、EOS 只出现于有效真实尾部|不重复 EOS 作为标签，空目标零权重|
|实际精度|目标分布公式无 FP16 要求|整数 W−d 后写 FP16 输出张量|NumPy FP16 目标后 FP32 softmax|V0 等值，V1 FP32，V2 减去公共偏移再 logsumexp|
|目标和预测归一化|ListNet 对 p、预测 log-softmax 的交叉熵|fused loss 的两侧 logsumexp 以 FP32 表示；目标先被 FP16 量化|FP32 softmax/log-softmax|同一目标公式；V2 在数值合理范围和 V1 一致|
|损失分母|在定义内有效位置求平均|fused 默认分母为展平的 N（含空行时与按有效位略异）|按有效位置求均值；保留独立序列边界|不改 P50 有效位契约|

【已直接核查】作者训练 fork 的 `seq_to_top.py` L49–60、L88–92 可见精度，`fused_linear_listnet_loss.py` L60–78、L134–171 界定归一化。落地仓库用于教学的 `seq_to_top_naive.py` 用 ≤W，极端 sentinel 边界不同；生产 fork 和 P50 使用 <W。论文用当前未左移 token 的相对距离表述，和已左移实现相差一个公共平移；有限位置和概率定义在一致索引约定下对应。本队列上下文远短于 W，两种代码的窗口边缘无实测影响。

【已直接核查】P50 的 FP16 是作者训练路径的相同写入精度，P50 迁移差异主要是独立晶体边界、padding 有效分母和 PyTorch 代替融合 kernel。没有证据把首分并列归因到迁移独有错误。修复只纠正目标表达的舍入，相同数学目标、窗口和 token 布局；与已有 FP16 运行的实际数值监督不同。

[论文](https://arxiv.org/html/2508.19228v2#S4) · [作者落地仓库](https://github.com/zaydzuhri/token-order-prediction) · [固定作者训练源 9ae8c4cb](https://raw.githubusercontent.com/zaydzuhri/flash-linear-attention/9ae8c4cb092268592eb2f7034875b9bbbe8e626a/fla/modules/seq_to_top.py)
""")


def mutor_reports(cells,contrasts,clock,val):
    st=clock["R5_clock"]["row"]
    k=clock["M2"]["row"]
    w=clock["M5"]["row"]
    lines=["|臂|步数|真实 token|有效辅助|物理 register（含 pad）|Setup 秒|前向秒|反向秒|优化器秒|三相合计秒|P50 step 秒|训练墙钟秒|",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ("M2","M5","R4","R5","R5_clock"):
        r=clock[a]["row"]
        fields=[a,str(r["step"]),f"{r['original_tokens']:,}",f"{r['valid_aux']:,}",f"{r['physical_register_tokens']:,}"]
        fields += [f"{r[k]:.4f}" for k in ("setup_data_s","forward_s","backward_s","optimizer_s","compute_phase_s","p50_step_s")]
        fields += [f"{r['checkpoint_wall_s']:.4f}" if r["checkpoint_wall_s"] is not None else "未单列"]
        lines.append("|"+"|".join(fields)+"|")
    report("MuToR_training_clock_audit",f"""
# R5_clock 是第 839 更新的中间快照

**【已直接核查】第 838 步累计尚低于 126.472516 秒，第 839 步首次跨过。** 该点属于同一 R5 训练，保存规则只看累计时间；2,000 更新继续进行，CPU 审计没有重新选点。初始化、checkpoint、优化器设置、逐批长度、Seed 45042、训练 Seed 标识 42、数据序列和真实辅助标签数均从哈希和逐步日志重新核对。原名义等时和严格分相计时同时保留。

{chr(10).join(lines)}

- P50 的 `step_s` 是 `setup_s + forward_s + backward_s + optimizer_s`。R5_clock 对 Parallel 的名义时差 {(st['p50_step_s']/k['p50_step_s']-1)*100:+.3f}%。按三相计时差 {(st['compute_phase_s']/k['compute_phase_s']-1)*100:+.3f}%，对 W3 为 {(st['compute_phase_s']/w['compute_phase_s']-1)*100:+.3f}%。符合原 5% 的近似窗口。三个阶段的时间来自主机端同步计时，包含 launch/synchronize 开销，GPU 硬件 busy counters 未记录；不同历史设备、进程和时段也使严格等算力无法确认。
- R5 在独立批 RNG 下每批一个均匀 offset，d∈[1,4]，839 步频数为 {clock['R5_clock']['offset_histogram']}。有效真实标签和 R5/M2 同一批 ID 前缀一致，R5_clock 的真实曝光只有 M2 的 {st['original_tokens']/k['original_tokens']:.2%}。R5 全训练三相为 {clock['R5']['row']['compute_phase_s']/k['compute_phase_s']:.2f} 倍。训练用 AdamW（lr=1e−4、β=(0.9,0.95)、weight decay 0.1、clip 1，batch 32），全程 2,000 次参数更新，MuToR 辅助 CE 权重 0.3。Setup 涵盖配批、传输、置空梯度及同步，单独纯 CPU 准备秒数未测。
- 保存函数先做验证后写 model/optimizer，未记录分开的保存 I/O 或截至 839 的完整训练墙钟。R5 父运行墙钟 {st['parent_run_wall_s']:.3f} 秒，较训练步骤总账多 {st['parent_run_wall_s']-clock['R5']['row']['p50_step_s']:.3f} 秒，其中混有加载、验证、写入、守卫等。不能把差分全计为 I/O。
- 生成 GPU、CPU 重构、匹配秒数和端到端各在统一表的独立列，未混进训练计时。

[训练相位表](../data/active_clock.csv) · [训练及冻结配置](../data/P50_execution_inputs.json) · [完整结果 CSV](P51_unified_experiment_summary.csv)
""")
    cols=["|臂/解码|合理/全|合理唯一|训练外唯一|匹配训练集（合理/唯一）|几何|代理 MAE|全部命中|H1/长序列 NLL|合理唯一/分|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ("M0","M1","M2","M5","R5","R5_clock"):
        for d in ("C0","C2"):
            r=cells[a,d]
            cols.append(f'|{a} / {d}|{r["eligible"]}/500|{r["reasonable_unique"]}|{r["novel_unique"]}|'
                f'{r["train_match_eligible"]}/{r["train_match_unique"]}|{r["geometry"]:.4f}|{r["proxy_mae"]:.4f}|'
                f'{r["proxy_hit_count"]}/500|{r["h1_nll"]:.3f}/{r["h1_long_nll"]:.3f}|{r["unique_per_min"]:.1f}|')
    ct=["|R5_clock 对照|合理唯一差 pp（95% CI）|训练外唯一差 pp（95% CI）|代理 MAE 差（95% CI）|",
        "|---|---|---|---|"]
    for name,x in contrasts.items():
        ct.append(f'|{name}|{100*x["unique"]["delta"]:+.2f} {fmt_ci(x["unique"]["ci"],100)}|'
            f'{100*x["novel"]["delta"]:+.2f} {fmt_ci(x["novel"]["ci"],100)}|'
            f'{x["proxy_mae"]["delta"]:+.4f} {fmt_ci(x["proxy_mae"]["ci"])}|')
    report("MuToR_R5_clock_reaudit",f"""
# R5_clock 公共请求与原生 H1

【已直接核查】14,000 条请求在 Request ID、Seed、组、条件、首 EOS、权重及生成 ID 上全部重新对齐，失败原样保留。共同训练 Seed 42，每解码每臂 500 请求，50 个请求组。标准定义中合理样本排除 held-out 匹配。由历史 `matching.json` 的固定匹配边重新逐组抽样、每次贪心结构去重。表中“/分”用历史生成+CPU 重构+匹配串行服务秒数。

{chr(10).join(cols)}

{chr(10).join(ct)}

**【由数据推断】相对 Parallel，C0 有局部收益，C2 近持平。相对 W3，C0 的 +0.80 pp 达不到 3 pp；C2 的 +2.60 pp 也低于该门槛。** 不以 P48 开发请求的历史读数替代本轮同条件重算。

- 统一 H1 为原生 H1、eval/dropout 关闭、真前缀非 pad、238 相同验证组/34,152 标签，分组及聚合核对一致。R5 的保存曲线 0/500/839/1000/1500/2000 为 1.133/1.257/1.407/1.474/1.652/1.875。Parallel 的 500/1000/2000 同定义为 1.189/1.335/1.644。R5_clock 读数降低有明确的训练阶段与曝光解释；目前不能把差值归给 register 监督。精确同 839 步的 Parallel 权重缺失。W3 的 P48 自带曲线只看旧开发子集，本文只用 P50 共同 238 组的 W3 H1（{val['M5']['all']:.3f}）作横向结论。
- 10,000 次按 50 个组配对重抽。唯一率复现 P50 的去重差值中心化区间，并保存原重抽差区间。几何用保存的合理唯一代表结构距离，固定代表集合按所属请求组重加权。唯一/训练外每轮重新选代表；几何区间条件于全样本代表集合。
- P30 固定 C2 和 P28 首 EOS 读出经过原 Token ID 核对。未改变 StructureMatcher（ltol=.2、stol=.3、angle_tol=5），未重新采样或重构。区间刻画该 Checkpoint 上请求波动，跨训练 Seed 结论无法核查。

[共同请求观测](../data/P50_request_rows_verified.jsonl.gz) · [差值与区间](../data/r5_contrasts.json) · [验证分母](../data/validation_nll.json)
""")
    common=list(csv.DictReader((DATA/"common_support_property.csv").open()))
    keys=("R5_clock-M2:C0","R5_clock-M2:C2","R5_clock-M5:C0","R5_clock-M5:C2")
    lines=["|对照|两个方法均合理且有代理 n|配对 MAE 差（eV/atom）|95% CI|同组成配对 n|",
        "|---|---:|---:|---|---:|"]
    for key in keys:
        a,b=[r for r in common if r["comparison"]==key]
        lines.append(f'|{key}|{a["n"]}|{float(a["mae_delta"]):+.4f}|'
                     f'[{float(a["ci_low"]):+.4f}, {float(a["ci_high"]):+.4f}]|{b["n"]}|')
    ident=load(DATA/"identity_checks.json")
    strata=list(csv.DictReader((DATA/"property_strata.csv").open()))
    stat=[r for r in strata if r["arm"] in ("R5_clock","M2","M5")
            and r["dimension"] in ("n_atoms","observed_system") and int(r["proxy_n"])>=20]
    report("MuToR_property_audit",f"""
# 代理误差与共同支持

【已直接核查】原形成能代理是已存 NequIP 后端的终态能量/原子减 `chemPotMP.json` 元素参考的组成加权平均。本次从 {ident['property_formula_checked']:,} 个保存结构和能量重算算术，最大偏差 {ident['max_proxy_formula_abs']:.3g} eV/atom。评价目标 −1.0，命中要求绝对误差 ≤0.35 eV/atom。缺失和失败属于未命中，保留在 500 分母。MAE 分母是合规且代理有限的 `proxy_n`，覆盖分母为全部合规结构。

{chr(10).join(lines)}

- 【由数据推断】各自合规分母下，R5_clock 的 C2 代理误差对 K=2 和 W3 都超过 +0.05 eV/atom 的冻结非劣边界。两组 C2 各有 452 条共同覆盖请求，点估计仍增加 +0.0589 和 +0.0730 eV/atom，区间均跨越 +0.05。限制为同组分后分别只剩 34 和 41 条，点估计减至 +0.0054 和 +0.0175，两个区间均包含 0。组成变化与成功子集差异可能参与形成整体差距，不能据此确定归因。同 Request ID 的结构输出可以不同，相同组成也不能保证同晶体。共同覆盖是条件于两者成功的敏感性分析，冻结的全部请求护栏仍适用。
- 分层 CSV 分别记录还原组成、元素（多个元素可共享同一行）、元素种类数、指定/重建晶系和原子数，对每层报告合规数、有限代理数、MAE、相对目标有符号误差和命中数。重建晶系由存量坐标用 spglib {ident['spglib_version']}，symprec 0.1 Å、角容差 5°，{ident['unknown_observed_crystal_systems']} 个无法识别的已存结构保留为 unknown。按晶系或原子数不同条件有 {len(stat)} 个样本至少 20 的 R5_clock/K2/W3 描述性单元，可用 CSV 检查混合分布及稀疏性。
- 参考表覆盖元素且能量有限只是可计算条件。没有生成结构的独立真实形成能，适用范围/外推误差无法从该表定量确认。有符号偏差衡量代理高于或低于**目标**，不足以判定相对真值的系统性高估，更不能称为 DFT。无需通过剔除低支持结构改变原判定。

[共同覆盖与同组成](../data/common_support_property.csv) · [全量分层](../data/property_strata.csv) · [合规覆盖、命中和 MAE](P51_unified_experiment_summary.csv)
""")
    report("MuToR_novelty_audit","""
# R5_clock 结构新颖性、信息通路与归因

- **【已直接核查】训练外合理唯一** R5_clock 为 C0 247/500、C2 432/500，K=2 为 210/500、411/500，W3 为 211/500、385/500。相对 K=2 分别 +7.40 pp、+4.20 pp。完成了每次 bootstrap 贪心去重，使用历史匹配边及结构接纳规则。合理结构匹配训练集的请求数、其中唯一数和测试集匹配数分列在统一表。未跨解码合并分母，也未把匹配失败当成新颖。
- **【由数据推断】** 训练外产出和几何保留有明确局部信号。训练外表示相对于封存参考集及容差，未确立绝对材料新颖性。形成能护栏仍失败。固定 R4 对随机 R5 的消融来自同一架构与随机范围对照，支持保留其分档报告；跨 Seed 的可复现性未知。
- **【已直接核查】** 普通 Token 只看原生因果前缀；每个 register 看同一前缀和自己的对角线。普通→register、register→其他 register 在每层都屏蔽。普通绝对位置未移，register 以 y 已左移约定使用 t+d−1；超长目标标为 ignore。两个条件支路共享普通词 embedding、类型及原位置表，register 由单独的 512 维参数承载，两个位置类型通过同一个融合层和 LM Head 计算 logits。训练新增 512 参数，未加入新词表类。部署直接返回原 H1，28 单元回执均未调用额外未来头。
- **【已直接核查】** P50 持 Tensor 权重的 CPU 隔离测试显示，改 register 向量不改变普通输出。不同 attention kernel 的 masked GPU BF16 与原生前向存在 argmax 差异；部署用原生路径，不能外推跨 kernel 逐位一致。低 H1 验证损失的模型机制归因仍与时间点及曝光阶数混杂。

[去重统计](P51_MuToR_R5_clock_reaudit.md) · [P50 掩码源码](../../P50_mtp_future_supervision_research/src/mutor50.py) · [作者 MuToR](https://arxiv.org/html/2505.10518v1#S3)
""")


def light_report(cells,clock):
    plan=load(P50/"config/light_plan.json")
    section=load(P50/"data/LightMTP_mechanism_ablations.json")
    decisions=load(P50/"data/LightMTP_decision.json")
    assert plan["horizon"]==4 and plan["variance_weight"]==0.0
    assert clock["L4"]["row"]["total_params"]==clock["L5"]["row"]["total_params"]
    assert all(x["checks"]["latent_diversity"] for x in decisions.values())
    tags=["|臂|步数|C0 合理唯一|C2 合理唯一|H1 NLL|潜在有效秩|均方向范数|余弦损失合计|",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ("L4","L4_clock","L5","L5_clock"):
        item=clock[a]["row"]
        x=clock[a]["curve"][str(item["step"])]
        tags.append(f'|{a}|{item["step"]}|{cells[a,"C0"]["reasonable_unique"]}|{cells[a,"C2"]["reasonable_unique"]}|'
                    f'{cells[a,"C0"]["h1_nll"]:.4f}|{x["target_effective_rank"]:.3f}|'
                    f'{x["mean_direction_norm"]:.4f}|{x["aux_loss"]:.4f}|')
    report("LightMTP_reaudit",f"""
# LightMTP 核对与归档

【已直接核查】L4/L5 权重、预测记录和 JSON 指纹通过 SHA 复核。固定代码实现逐跨度、同序列有效窗口的余弦损失均值求和，使用停止梯度目标。两个 8 层 MatterGPT 支路在第 5 层的均值是本地目标适配。论文、第一作者发布页、公开仓库关键词搜索仍未确认官方训练代码或权重。

{chr(10).join(tags)}

- 【已直接核查】L4 的有效秩由 {clock['L4']['curve']['0']['target_effective_rank']:.2f} 升至 {clock['L4']['curve']['2000']['target_effective_rank']:.2f}，四检查点的原非坍塌诊断均通过。缺逐位置历史隐藏向量，未独立恢复隐空间谱。
- 两臂的参数、初始化规则、数据和掩码相同。L5 只改变目标时间索引，当前位置回归更容易，其余弦损失大小与 L4 不宜直接判优。等时分别在 1904/1879 步，保留少量曝光差。初始化 .02、双支路平均属于本地适配，不能声称复制作者训练。
- 【由数据推断】同曝光 L4−L5 的 C0/C2 分别 −4.60/−2.20 pp。等时 C0 +0.20 pp，C2 +4.40 pp {fmt_ci(section["L4_clock-L5_clock:C2"]["unique"]["ci"],100)}。L4 等时 C2 仍比标准 K=2 少 12 个，H1 和 C2 新颖性护栏未过。全曝光 L4 的 C2 代理护栏也未过。归档现有 LightMTP-C。

[源论文 §3](https://arxiv.org/html/2610.06031v1#S3) · [作者发布页](https://taczin.github.io/publication/lightmtp/) · [P50 消融](../../P50_mtp_future_supervision_research/LightMTP/reports/P50_LightMTP_mechanism_ablations.md)
""")


def cross_report(cells,clock):
    fronts=load(DATA/"pareto.json")
    ls=["|坐标组|非支配臂（点估计）|","|---|---|"]
    for name,group in fronts.items():
        ls.append(f"|{name}|{', '.join(a for a,b in group['dominated_by'].items() if not b)}|")
    rows=[]
    for a in clock:
        c,d=(cells[a,k] for k in ("C0","C2"))
        cr=clock[a]["row"]
        rows.append(f'|{a}|{c["reasonable_unique"]}/{d["reasonable_unique"]}|{c["novel_unique"]}/{d["novel_unique"]}|'
              f'{c["geometry"]:.3f}/{d["geometry"]:.3f}|{c["proxy_mae"]:.3f}/{d["proxy_mae"]:.3f}|'
              f'{c["h1_nll"]:.3f}/{c["h1_long_nll"]:.3f}|{cr["compute_phase_s"]:.2f}|'
              f'{c["unique_per_min"]:.1f}/{d["unique_per_min"]:.1f}|{cr["total_params"]-51370496:,}|')
    report("cross_method_pareto_analysis",f"""
# P50 重算的 Pareto 关系

【已直接核查】全部 28 单元分别用 500 条冻结请求重算，C0 与 C2 分开。Pareto 用点估计，所有坐标不劣且至少一项更好才支配另一点。全维使用共同已测指标，另给有完整墙钟的子集。中间点缺独立总墙钟；历史 M0 新增训练开销为 0。部署均用原 H1，额外推理头计算为 0。

|臂|合理唯一 C0/C2（各500）|训练外唯一|平均几何距离|代理 MAE|H1/长 NLL|训练三相秒|端到端唯一/分|额外训练参数|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

{chr(10).join(ls)}

- **质量** R5 同曝光 C0 最多，C2 明显退化。R5_clock 的 C2 较 K=2 只多一条。L5 属同位置控制。图中阶梯只画 C0/C2 合理唯一的二维前沿。
- **新颖性** R5_clock 提高相对 K=2 和 W3 的训练外产出，对冻结 M0 的 C2 仍少 11 个。新颖性受冻结参考与匹配容差约束。
- **属性** R5_clock 两个全请求命中率均低于两强对照。C2 的共同覆盖仍显示 MAE 退化。没有将该退化折入平均分。
- **成本与推理** TOP 训练增量低；MuToR 全曝光开销高，等时只完成约 42% 曝光。三种部署都没有额外未来头，吞吐仍受输出长度和重构分布影响。
- **统计范围** 单 Checkpoint 请求区间无法估计训练 Seed 间差异。P46 自己的三 Seed C2 局部结论与综合 INCONCLUSIVE 保留。W3 是 P48 开发选出的强对照；P51 使用 P50 的共享新请求，不混用 P48 开发历史读数。

[Pareto 图](../figures/P51_generation_pareto.pdf) · [坐标和支配关系](../data/pareto.json) · [全指标表](P51_unified_experiment_summary.csv) · [P46](../../P46_mtp_k2_replication/reports/P46_decision.md) · [P48](../../P48_mtp_auxiliary_task_optimization/reports/P48_decision.md)
""")


def decisions():
    report("next_research_decision","""
# 下一阶段准入

|方向|判定|证据|
|---|---|---|
|TOP 精度修复|**CONDITIONAL GO，仅可申请一次有限 Pilot**|固定 W=4096 恢复自然排序，无需调窗口。U/V 和周期槽存在直接受损证据，P50 有 U 正向信号。实际 FP32 模型收益待核查。|
|MuToR R5_clock|**STOP，暂不申请独立训练 Seed**|工程和新颖性通过，对 W3 两种生成增益均未达 +3 pp。C2 整体及共同覆盖代理差都超过 +0.05 eV/atom。|
|LightMTP-C|**归档**|公式、参数对照及非坍塌诊断通过；H1 与生成或代理护栏失效，作者训练代码未确认。|

## TOP 有限复核草案

同 Seed、共同初始化、相同 2,000 步排程、batch、优化器、词表、窗口 4096、EOS 和原生头，唯一干预是 V0 目标舍入改为 FP32/V2。用同期 V0 作精度对照，K=2、W3 作强护栏对照；新独立请求清单全臂共享，预算与采样条件预先冻结。U/V/period/远引用用同一种指标及同时区间，报告 H1 和 C0/C2 全请求分母。沿用 P50 的主任务、双解码、新颖性、几何、代理和时间门。若结构预测不能改善或任一核心护栏失效即停止。最多一次单训练 Seed Pilot；本阶段无 GPU 或正式三 Seed 放行。

## 独立计算机机制的下一道门

优先检验**周期关系在不同序列化下的联合条件分布及边缘一致性**。从已见前缀定义合法的下一完整边事件等价类，结合节点重编号及周期边方向变换。先用 CPU 检查条件分布归一化、无未来泄漏、等价类映射与对原 H1 的边缘一致性，再用共同归一化联合 NLL 对独立乘积做证伪。避免重复 P43/P44 的事件分词和去噪、P35 的指针布局、P49 的顺序教师强制。JTP 已有联合未来 token 预测，GraphRNN 已有条件节点/边分解。独立贡献只可能来自可检验的等价类与边缘一致性机制，原创性、效率及收益仍待证。若不能构造不泄漏的可检验关系，停止。保留不改 K、权重、通用预测头或训练调度的边界。

[JTP](https://arxiv.org/abs/2503.21801) · [GraphRNN](https://proceedings.mlr.press/v80/you18a.html) · [P43](../../P43_structured_sequence_research/reports/P43_decision.md)
""")
    report("decision","""
# P51 最终判定

**TOP 数值问题已证实，建议只申请一次固定窗口的精度修复 Pilot。MuToR R5_clock 不放行独立 Seed。LightMTP-C 正式归档。P50 原 STOP 保留。**

|问题|结论|
|---|---|
|1–3 TOP 并列|训练 251,575/267,455 首分并列全部来自 FP16，真实有限自然并列为 0。FP32/V2 恢复到 0，保留缺席项的自然同值。|
|4–5 作者一致性|作者正式训练 kernel 也写 FP16。迁移的差异是独立晶体边界、padding 和有效位分母，不能把 FP16 并列归为本地独有。|
|6–7 信息量及去向|真正下一词目标平均质量 0.492→0.667，P50 U 有有限正向信号。P51 的 FP32 优势只见于标签，值得有限精度对照。|
|8–9 计时|R5_clock 是同次训练第 839 步。P50 step 126.525608 对 126.472516 s；计算三相 123.166486 对 119.908930 s。近似等时，严格等算力无法核查。|
|10–11 H1|共同 238 组、34,152 标签，eval 关闭 dropout。仅 42% 曝光，1.407 与较早训练阶段混杂，无法归因于 register。W3 使用 P50 共同面板。|
|12–14 C0/C2|对 K=2 +3.20/+0.20 pp，对 W3 +0.80/+2.60 pp。未建立相对 W3 的冻住门槛收益。|
|15–17 新颖性和代理|相对两强基线训练外唯一提升。C2 代理 MAE 对 K=2 +0.0703、对 W3 +0.0795 eV/atom，452 条共同覆盖仍 +0.0589/+0.0730。独立 Seed 未放行。|
|18–20 LightMTP|本地实现符合核心公式，有表示层和初始化适配。官方代码未确认。归档诊断无坍塌。等时 L4 的 H1 和新颖性护栏未过，归档。|
|21–24 优先级|TOP 最易追溯，也最值得下次小试。三条迁移都未建立第二创新的证据，MuToR 有新颖性局部优势，但需要克服属性代价。|
|25 下一机制|先做周期关系联合分布及其边缘一致性的 CPU 证伪，结合 JTP、图生成、P43–P49 对照。|

全程 compute-2 CPU，冻结 28 单元、14,000 请求、50 配对请求组，唯一及训练外唯一每次 bootstrap 重做结构去重。训练 Seed 只有 42。没有真实 TOP logits，因此实际历史预测侧精度收益和模型梯度无法重算。形成能是冻结代理；无独立真值验证高估/低估。没有新模型输出、训练、生成、DFT 或 GPU；P50 封存件只读。

[TOP](P51_TOP_precision_audit.md) · [MuToR](P51_MuToR_R5_clock_reaudit.md) · [代理](P51_MuToR_property_audit.md) · [LightMTP](P51_LightMTP_reaudit.md) · [Pareto](P51_cross_method_pareto_analysis.md) · [下一阶段](P51_next_research_decision.md)
""")


def inputs():
    config={k:load(P50/"config"/f"{k}.json") for k in ("plan","mutor_plan","light_plan")}
    config["K2_config"]=load(P46/"config/plan.json")
    config["W3_config"]=load(P48/"config/plan.json")
    w3=load(P48/"data/gpu_authorization.json")
    config["W3_device_from_old_record"]={k:w3[k] for k in ("host","index","uuid")}
    config["K2_device_from_old_record"]=load(P46/"data/gpu_train_receipt.json")["card"]
    dump("P50_execution_inputs.json",config)
    rel=[
      P50/"README.md", P50/"reports/P50_final_decision.md", P50/"reports/P50_candidate_ranking.md",
      P50/"reports/P50_experiment_summary.csv", P50/"reports/P50_resource_summary.md", P50/"config/pilot_gate.md",
      *sum((list((P50/a/"reports").glob("P50*.md")) for a in ("TOP","MuToR","LightMTP")),[]),
      *(P50/"TOP/source").glob("*.ref"), P50/"TOP/source/SOURCE_SHA256SUMS",
      P50/"TOP/source/flash-linear-attention/fla/modules/seq_to_top.py",
      P50/"TOP/source/flash-linear-attention/fla/modules/fused_linear_listnet_loss.py",
      P50/"TOP/source/token-order-prediction/seq_to_top_naive.py",
      *[P50/"src"/f"{a}.py" for a in ("study50","train50","validate50","mutor50","light50","sample50","evaluate50")],
      P46/"reports/P46_decision.md",P48/"reports/P48_decision.md",P48/"src/train48.py", ROOT/"scripts/evaluate.py",
      EXP/"P43_structured_sequence_research/reports/P43_decision.md",
      EXP/"P44_grammar_aware_event_denoising/reports/P44_decision.md",
      EXP/"P30_constrained_curriculum/src/sample30.py", EXP/"P28_fudge_mbr/src/reaudit28.py",
      EXP/"P45_advanced_sequence_architecture/src/eval45.py", EXP/"P45_advanced_sequence_architecture/src/data45.py",
      EXP/"P46_mtp_k2_replication/src/stats46.py", ROOT/"data/splits/split_manifest_v2.json",
    ]
    for path in rel:
        read(path)


def main():
    inputs()
    top_reports()
    clock=load(DATA/"training_clock.json")
    val=load(DATA/"validation_nll.json")
    contrast=load(DATA/"r5_contrasts.json")
    with (REPORT/"P51_unified_experiment_summary.csv").open() as f:
        rows=list(csv.DictReader(f))
    numeric=lambda v:float(v) if "." in v or "e-" in v or "e+" in v else int(v)
    def cast(k,v):
        return v if k in ("arm","decode","future_heads_called") else numeric(v) if v else None
    cells={(r["arm"],r["decode"]):{k:cast(k,v) for k,v in r.items()} for r in rows}
    mutor_reports(cells,contrast,clock,val)
    light_report(cells,clock)
    cross_report(cells,clock)
    decisions()
    provenance("reports")


if __name__=="__main__":
    main()
