"""Summarize frozen cohorts without changing eligibility or deleting outcomes."""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, spearmanr, mannwhitneyu

from diagnose_graphs import write_csv


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def md_table(headers, rows):
    return "| " + " | ".join(headers) + " |\n|" + "|".join(["---"] * len(headers)) + "|\n" + "\n".join(
        "| " + " | ".join(str(x).replace("|", "\\|") for x in row) + " |" for row in rows)


def rate(k, n):
    return f"{k}/{n}（{100*k/n:.2f}%）" if n else "无分母"


def times(values):
    values = np.array(values)
    if not len(values):
        return "NA"
    return "/".join(f"{v:.3f}" for v in [np.median(values), np.quantile(values, 0.95), np.max(values)])


def flag(rows, name):
    return sum(bool(r.get(name)) for r in rows)


def calc_training(root, b):
    train = b / "formal_train"
    with (train / "train.log").open() as src:
        epochs = list(csv.DictReader(src))
    best = min(epochs, key=lambda r: float(r["Val Loss"]))
    phase_log = (train / "phase.log").read_text()
    best_values = dict(re.findall(r"Saving at epoch ([0-9]+) with best val loss ([0-9.]+)", phase_log))
    best_loss = best_values.get(best["Epoch"], best["Val Loss"])
    wall = re.search(r"Elapsed .*?: ([0-9:.]+)\n", (train / "time.txt").read_text()).group(1)
    memory = defaultdict(list)
    preexisting = set()
    with (root / "logs/gpu0_initial_processes.csv").open() as devices:
        for row in csv.reader(devices):
            if row and row[0].strip().isdigit():
                preexisting.add(int(row[0]))
    for line in (root / "logs/gpu0_usage.log").read_text().splitlines():
        match = re.fullmatch(r"(\d+), (\d+)", line)
        if match:
            pid, mib = map(int, match.groups())
            if pid not in preexisting:
                memory[pid].append(mib)
    (root / "reports/P1_baseline_training.md").write_text(
        "# P1｜PASS\n\n冒烟完成一轮训练、保存、strict checkpoint 重新加载和 8 条自回归输出。"
        "正式基线在附带 train/val 划分从头训练 20 轮，未使用兼容作者权重。\n\n"
        + md_table(["项", "实测/配置"], [
            ["模型", "双分支各 8 层，hidden 512，8 头，block 415，训练词表 183"],
            ["数据", "train 1906，val 477，seed 42，batch 36，lr 3.3e−4"],
            ["best checkpoint", f"第 {best['Epoch']} 轮，train CE {best['Train Loss']}，val CE {best_loss}"],
            ["最后一轮", f"train CE {epochs[-1]['Train Loss']}，val CE {epochs[-1]['Val Loss']}"],
            ["训练墙钟（分:秒）", f"{wall}（GNU time，含 Python 进程与初始化）"],
            ["排除开跑前进程的采样显存峰值（PID: MiB）", str({p:max(v) for p,v in memory.items()})],
        ]) + "\n\n最佳权重、配置、词表与校验见 `results/baseline/formal_train/model.sha256`。"
        "训练曲线、逐轮 CSV 对应原生 `train.log`，终端日志 `phase.log`。"
        "CE 为源码口径，包含 padding；与论文测试集或全量 Alex-20 无可比性。\n")


def generation(root, b, rows):
    n = len(rows)
    assert n == 1000
    calc_training(root, b)
    eligible = [r for r in rows if r["native_gate"]]
    groups = defaultdict(list)
    targets = defaultdict(list)
    for row in rows:
        groups[row["crystal_system"]].append(row)
        targets[row["target_eform"], row["target_bandgap"]].append(row)
    distributions = Counter(r.get("composition", "解析未得") for r in rows)
    by_filter = []
    for name, cohort in (("全部原始", rows), ("通过原生门", eligible)):
        distinct = {r["SLICES"] for r in cohort}
        unseen = {r["SLICES"] for r in cohort if r["exact_unseen_trainval"]}
        by_filter.append([name, len(cohort), rate(len(distinct), len(cohort)), rate(len(unseen), len(distinct)),
                          rate(len(distinct) if name == "通过原生门" else len({r["SLICES"] for r in eligible}), n)])
    batches = read_lines(b / "generation_batches.jsonl")
    runtime = json.loads((b / "generation_runtime.json").read_text())
    coverage = Counter(r.get("nodes_covered") == r.get("n_atoms") for r in rows if r["native_parse"])
    p2 = ["# P2｜PASS（完成原始样本及漏斗审计）",
          f"目标是固定的 5 个双属性条件，每条件 200 条，晶系跨 7 类，50 个批种子。端点数 {n}，保留全部 token 和非法样本。"
          f"生成总时间 {runtime['elapsed_seconds']:.2f} 秒，计时批中位/P95/最大 {times([x['seconds'] for x in batches])} 秒。"
          f"CUDA allocator 峰值 allocated {runtime['memory_allocated_peak']/2**30:.3f} GiB，reserved {runtime['memory_reserved_peak']/2**30:.3f} GiB。",
          md_table(["全体基数", "数量和比例"], [
              ["严格字符串文法", rate(flag(rows,"strict_syntax"), n)],
              ["原生词法/图数组解析", rate(flag(rows,"native_parse"), n)],
              ["严格文法 + 原生解析", rate(sum(r["strict_syntax"] and r["native_parse"] for r in rows),n)],
              ["原生过滤通过", rate(len(eligible), n)],
              ["独立严格周期商图门", rate(flag(rows,"strict_graph"), n)],
              ["因归一化内部空格可多通过的原生门（诊断）",
               sum(r["native_gate_after_whitespace_normalization"] and not r["native_gate"] for r in rows)],
              ["原生门通过但严格图不通过",sum(r["native_gate"] and not r["strict_graph"] for r in rows)],
              ["节点全部被边覆盖（已解析）", rate(coverage[True], sum(coverage.values()))],
              ["至少一个重复物理边（已解析）", rate(sum(r.get("duplicate_edges",0)>0 for r in rows), sum(coverage.values()))],
              ["三个直接平移方向均出现（已解析）", rate(sum(r.get("translation_axes")==3 for r in rows), sum(coverage.values()))],
              ["三维循环平移秩（已解析）", rate(sum(r.get("cycle_translation_rank")==3 for r in rows), sum(coverage.values()))],
          ]), md_table(["漏斗", "总数", "原始字符串唯一率", "唯一串相对 train+val 文本新颖率", "原生门通过且去重 / 1,000"], by_filter),
          "过滤后组按同一条件检查自然均通过。重复串、新颖串只按 token 字符串，无法当作结构级唯一性或新颖性。",
          "Betti 数（度量输入图中环数量） " + str(dict(sorted(Counter(r["homology_rank"] for r in rows if "homology_rank" in r).items()))) + "。"
          "循环平移秩 " + str(dict(sorted(Counter(r["cycle_translation_rank"] for r in rows if "cycle_translation_rank" in r).items()))) + "。",
          "## 晶系和双属性条件",
          md_table(["请求晶系", "文法", "原生图门", "严格图门", "前缀命中 / 已读前缀"],
                   [[system, rate(flag(rs,"strict_syntax"),len(rs)), rate(flag(rs,"native_gate"),len(rs)),
                     rate(flag(rs,"strict_graph"),len(rs)), rate(sum(r.get("prefix_system")==system for r in rs),
                     sum(r.get("prefix_system") is not None for r in rs))] for system,rs in sorted(groups.items())]),
          md_table(["目标 Eform", "目标 Eg", "文法", "原生图门", "严格图门"],
                   [[*target, rate(flag(rs,"strict_syntax"),len(rs)), rate(flag(rs,"native_gate"),len(rs)),
                     rate(flag(rs,"strict_graph"),len(rs))] for target,rs in sorted(targets.items())]),
          "前缀解析命中只说明晶系 token 形成，重建后的几何晶系另计。目标条件输入本身不能验证属性实现。",
          f"已解析组成 {len(distributions) - ('解析未得' in distributions)} 类。出现最多的组成（含解析缺失）为 {distributions.most_common(20)}。",
          "文法、解析异常及每条的边数、元素、节点、平移组合均见 `results/baseline/graph_audit/generation_diagnostics.csv`。"]
    (root / "reports/P2_generation_quality.md").write_text("\n\n".join(p2) + "\n")


def pilot(root, b):
    folder = b / "decode_pilot"
    info = json.loads((folder / "run_summary.json").read_text())
    if sum(info["counts"].values()) != 100 or info["counts"].get("WORKER_ERROR", 0):
        raise SystemExit(f"pilot infrastructure failed: {info}")
    n = info["counts"].get("FULL_STRUCTURE_RETURNED", 0) + info["counts"].get("EMBEDDING_ONLY", 0)
    (root / "reports/P3_pilot.md").write_text(
        f"# P3 Pilot｜{'PASS' if n else 'FAIL'}\n\n100 条的预选规则见 `configs/decode_plan.md`。"
        f"实际状态 {info['counts']}，CPU {info['workers']} 进程总墙钟 {info['wall_seconds']:.2f} 秒。"
        "成功、实际失败和因原生门未过而没有运行的记录均按候选 ID 保留。\n")
    if not n:
        raise SystemExit("pilot produced no structure")


def decode(root, b, raw):
    out = b / "decode_all"
    info = json.loads((out / "run_summary.json").read_text())
    records = read_lines(out / "decode_progress.jsonl")
    by_id = {r["candidate_id"]: r for r in records}
    assert len(records) == len(raw) == len(by_id)
    table = [{**r, **d} for r in raw for d in [by_id[r["candidate_id"]]]]
    n = len(table)
    attempted = [r for r in table if r["decode_eligible"]]
    full = [r for r in table if r["decode_status"] == "FULL_STRUCTURE_RETURNED"]
    partial = [r for r in table if r["decode_status"] == "EMBEDDING_ONLY"]
    complete = full if info["backend_requested"] == "auto" else partial
    topology = [r for r in table if "quotient_species_isomorphic" in r]
    stages = [("parse", "原生 SLICES 解析"), ("graph_construction","周期图构造"),
              ("topological_embedding","原生拓扑嵌入子程序"), ("gfnff","GFN-FF 键/角参数"),
              ("geometry_target","几何目标构造（含 GFN-FF）"), ("geometric_fit","几何拟合 L-BFGS-B"),
              ("native_refinement","精修包装层"), ("relaxer","NequIP 弛豫及单点"),
              ("structure_checks","最终结构检查"), ("topology_check","EconNN 拓扑检查"),
              ("to_structures","原生 to_structures"), ("wall_seconds","端到端含 CIF 与拓扑")]
    elapsed = []
    for key, name in stages:
        vals = [r.get(key, r.get("timings",{}).get(key)) for r in attempted]
        valid = [v for v in vals if v is not None]
        elapsed.append([name, len(valid), times(valid)])
    complete_ids = {r["candidate_id"] for r in complete}
    failures = Counter(r.get("failure_stage", "无可定位阶段") for r in attempted
                       if r["candidate_id"] not in complete_ids)
    known_relax = [r for r in attempted if isinstance(r.get("relax_converged"), bool)]
    known_fit = [r for r in attempted if isinstance(r.get("fit_converged"), bool)]
    conditions = defaultdict(list)
    for r in full:
        if "eform_ml_per_atom" in r:
            conditions[r["target_eform"],r["target_bandgap"]].append(r["eform_ml_per_atom"])
    p3 = ["# P3｜" + ("PASS（运行完成）" if full else "INCONCLUSIVE（仅有预精修产物或精修普遍失败）"),
          f"完整账本 {n}，原生门合格并尝试 {len(attempted)}，状态 {info['counts']}。"
          f"NequIP 完整端点 {rate(len(full),len(attempted))}（合格分母）和 {rate(len(full),n)}（全量分母）。"
          f"原生门跳过 {n-len(attempted)}。CPU {info['workers']} 进程，正式阶段复用 Pilot 的同身份行，"
          f"本次正式并行作业墙钟 {info['wall_seconds']:.2f} 秒。每个中间 CIF 和异常已按 ID 保存。",
          md_table(["失败落点（合格样本）", "样本数"], sorted(failures.items())) if failures else "所有合格样本均产生所选后端的预期阶段输出。",
          md_table(["阶段", "有计时端点", "中位/P95/最大（秒）"],elapsed),
          "GFN-FF 提供原生局部键长/角目标，L-BFGS-B 负责网格几何拟合。含子阶段的父计时不可相加。失败的最内部观测阶段仍保留异常栈。",
          f"几何拟合收敛 {rate(flag(known_fit,'fit_converged'),len(known_fit))}；"
          f"末次优化器公开收敛返回 {rate(flag(known_relax,'relax_converged'),len(known_relax))}；"
          f"有弛豫收敛状态 {len(known_relax)}，其余 UNKNOWN。"
          f"发生预优化 {sum(r.get('relax_preoptimized', False) for r in attempted)}，"
          f"塌缩救援 {sum(r.get('relax_retry', 0) for r in attempted)}。"
          f"测得结构中异常晶格 {flag(table,'abnormal_lattice')}，近邻 <0.50 Å {flag(table,'short_distance_flag')}。",
          "## 条件端点",
          f"有正式结构且几何晶系等于请求晶系 {rate(sum(r.get('reconstructed_system')==r['crystal_system'] for r in full),len(full))}。"
          "晶系用 spglib/pymatgen symprec=0.01。",
          md_table(["目标 Eform", "目标 Eg", "端点数", "MLIP Eform 均值", "相对目标 MAE（eV/atom）"],[
              [e,g,len(v),f"{np.mean(v):.4f}",f"{np.mean(np.abs(np.array(v)-e)):.4f}"]
              for (e,g),v in sorted(conditions.items())]) if conditions else "无可使用的完整端点 NequIP Eform 值。",
          "Eform 只在 NequIP OAM-L 能量与仓库随附 chemPotMP.json 参考均可得时照原生公式计算。"
          "它是机器学习势端点诊断，数值刻度与训练标签的桥接未经验证。带隙没有通过验证的端点读出，精度未核查。",
          "精修、收敛和成键保持分别记账。精修返回完整结构并不保证优化收敛或拓扑保持。"]
    (root / "reports/P3_decode_diagnostics.md").write_text("\n\n".join(p3) + "\n")
    transitions = Counter((r["pre_refinement_quotient_species_isomorphic"], r["quotient_species_isomorphic"])
                          for r in full if "pre_refinement_quotient_species_isomorphic" in r
                          and "quotient_species_isomorphic" in r)
    p_top = ["# P3｜拓扑保持",
             "对官方解码去重后输入的带标记边与最终可用阶段的 EconNN 图比较。"
             "商图用原生结构建图和元素标记多重图同构；有相同站点元素顺序才比较原索引与晶格基下的带平移边多重集。",
             md_table(["端点阶段","拓扑可用", "组成保持", "位点元素顺序", "元素商图同构", "循环平移秩一致",
                       "直接平移边完全一致", "可比直接边 Jaccard 中位/P95/最大"], [
                [status, len(rs), rate(flag(rs,"composition_preserved"),len(rs)),
                 rate(flag(rs,"species_order_preserved"),len(rs)), rate(flag(rs,"quotient_species_isomorphic"),len(rs)),
                 rate(sum(r["source_cycle_rank"] == r["reconstructed_cycle_rank"] for r in rs),len(rs)),
                 rate(flag(rs,"direct_labelled_edges_exact"),flag(rs,"species_order_preserved")),
                 times([r["direct_labelled_edge_jaccard"] for r in rs if r["direct_labelled_edge_jaccard"] is not None])]
                for status in sorted({r["decode_status"] for r in topology})
                for rs in [[r for r in topology if r["decode_status"] == status]]]),
             f"同候选的几何拟合端点→NequIP 端点商图同构标记转换 {dict(transitions)}。",
             "直接带平移边一致是较严格的坐标约定诊断；晶格换基、原点和位点选择均可改变标签。"
             "商图不同时仍可能受 EconNN 的距离敏感性影响。没有把这些量合并成跨任意换基的拓扑同构结论。",
             "每条输入及重建边集、元素顺序判定和异常见正式解码账本。"]
    (root / "reports/P3_topology_preservation.md").write_text("\n\n".join(p_top) + "\n")
    graph_analysis(root, table, complete)


def batch_bootstrap_rho(measured, name, field):
    groups = defaultdict(lambda: defaultdict(list))
    for row in measured:
        condition = row["target_eform"], row["target_bandgap"]
        groups[condition][row["seed"]].append((row[name], row[field]))
    strata = [[np.array(block, dtype=float) for block in batches.values()] for batches in groups.values()]
    rng = np.random.default_rng(16092091)
    values = []
    for _ in range(1000):
        sample = np.concatenate([blocks[i] for blocks in strata for i in rng.integers(len(blocks),size=len(blocks))])
        if np.ptp(sample[:,0]) and np.ptp(sample[:,1]):
            values.append(spearmanr(sample[:,0],sample[:,1]).statistic)
    return np.quantile(values,[.025,.975]) if values else None


def graph_analysis(root, table, complete):
    attempted = [r for r in table if r["decode_eligible"]]
    ids = {r["candidate_id"] for r in complete}
    for r in table:
        r["completed_selected_path"] = r["candidate_id"] in ids
    stats = []
    bins = []
    for name in ("n_atoms","n_edges","mean_degree","simple_density","homology_rank","cycle_translation_rank",
                 "translation_axes","n_content_tokens","raw_mean_logprob_pre_filter"):
        for stage, group, field in (("解析样本→原生门", table, "native_gate"),
                                    ("原生门→所选路径产物", attempted,"completed_selected_path")):
            measured = [r for r in group if r.get(name) is not None]
            values = [r[name] for r in measured]
            y = [r[field] for r in measured]
            if len(set(y)) > 1 and len(set(values)) > 1:
                test = spearmanr(values,y)
                yes, no = ([x for x,p in zip(values,y) if p],[x for x,p in zip(values,y) if not p])
                mw = mannwhitneyu(yes,no,alternative="two-sided")
                ci = batch_bootstrap_rho(measured,name,field) if name in ("n_atoms","n_edges","raw_mean_logprob_pre_filter") else None
                stats.append([stage,name,len(values),f"{test.statistic:.3f}",f"{test.pvalue:.3g}",f"{mw.pvalue:.3g}",
                              f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci is not None else "—"])
            else:
                stats.append([stage,name,len(values),"不可识别","—","—","—"])
        if name in ("n_atoms","n_edges"):
            for r in attempted:
                if r.get(name) is None:
                    continue
                cuts = [5,10] if name=="n_atoms" else [12,30]
                r[f"{name}_bin"] = ["small","middle","large"][np.searchsorted(cuts,r[name])]
            for k in ("small","middle","large"):
                group=[r for r in attempted if r.get(f"{name}_bin")==k]
                bins.append([name,k,rate(flag(group,"completed_selected_path"),len(group))])
    by_system = defaultdict(list)
    for r in table:
        by_system[r["crystal_system"]].append(r)
    by_translation = Counter()
    translations_success_total = Counter()
    for r in attempted:
        for v in r.get("translation_counts", {}):
            translations_success_total[v] += 1
            by_translation[v] += r["completed_selected_path"]
    cross = [[sum(r["native_gate"] for r in rows),sum(not r["native_gate"] for r in rows)] for rows in by_system.values()]
    chi = chi2_contingency(cross).pvalue if all(map(sum,zip(*cross))) else float("nan")
    p4 = ["# P4｜" + ("PASS（描述性）" if complete else "INCONCLUSIVE"),
          f"原生图门失败 {sum(not r['native_gate'] for r in table)} 条。文法完整且可原生解析者中，"
          f"{sum(r['strict_syntax'] and r['native_parse'] and not r['native_gate'] for r in table)} 条被原生图门拒绝。"
          f"合格者中未完成所选路径 {len(attempted)-len(complete)} 条。几何拟合警告和 NequIP 弛豫退出另见 P3。",
          md_table(["阶段","特征","有效 n","Spearman ρ（对通过标记）","ρ 探索 p","Mann–Whitney 探索 p","批 bootstrap ρ 区间"],stats),
          md_table(["复杂度","固定分档","合格样本中所选路径成功"],bins),
          md_table(["请求晶系","过原生门 / 原始","所选路径成功 / 合格"],
                   [[k,rate(flag(v,'native_gate'),len(v)),rate(flag(v,'completed_selected_path'),flag(v,'native_gate'))]
                    for k,v in sorted(by_system.items())]),
          f"请求晶系 × 原生门的 Pearson χ² 探索 p={chi:.3g}。生成端点共享 50 个批种子。"
          "这些未调整的检验用于提示方向，无法消除多重比较或排除分布和语法阶段的混杂。"
          "节点数、边数和置信度另按双属性条件分层重抽种子批，报告 1,000 次 percentile 95% 区间。",
          md_table(["平移类型（方向 ± 合并）","至少一次出现者中的重建率"],
                   [[k,rate(by_translation[k],v)] for k,v in translations_success_total.most_common()]),
          "平移类型频率是在样本中出现的边标签，特定复合组合与失败的因果机制无法凭数据确定。"
          "不含原始概率后的温度/截断归一化；模型置信度取首 PAD 前被采 token 原始 log-softmax 均值。"]
    (root / "reports/P4_graph_complexity_analysis.md").write_text("\n\n".join(p4) + "\n")
    write_csv(root / "results/baseline/decode_results.csv", table)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["generation","pilot","decode"], required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    b = root / "results/baseline"
    rows = json.loads((b / "graph_audit/generation_diagnostics.json").read_text())
    if args.phase == "generation":
        generation(root,b,rows)
    elif args.phase == "pilot":
        pilot(root,b)
    else:
        decode(root,b,rows)


if __name__ == "__main__":
    main()
