"""Summarize the optional JARVIS ALIGNN band-gap probe and retain denominators."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def statistics(cohort):
    passed=[r for r in cohort if r["status"]=="PASS"]
    if not passed:
        return [len(cohort),0,"NA","NA","NA"]
    target=[r["target_bandgap"] for r in passed]
    y=[r["prediction_eV"] for r in passed]
    rho=round(float(spearmanr(target,y).statistic),4) if len(set(target))>1 and len(set(y))>1 else "NA"
    return [len(cohort),len(passed),round(float(np.mean(y)),4),
            round(float(np.mean([r["abs_error_eV"] for r in passed])),4),rho]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    rows=[json.loads(line) for line in args.input.read_text().splitlines()]
    ref=[r for r in rows if r["scope"]=="bundled_validation_cif"]
    gen=[r for r in rows if r["scope"]=="generated_endpoint"]
    assert len(rows)==1032 and len(ref)==32 and len(gen)==1000
    groups=sorted({(r["target_eform"],r["target_bandgap"]) for r in gen})
    data=[
        ["附带验证 CIF（对标签）",*statistics(ref)],
        ["全部生成（对目标）",*statistics(gen)],
    ]
    data.extend([str(g),*statistics([r for r in gen if (r["target_eform"],r["target_bandgap"])==g])] for g in groups)
    table="| 范围 (Eform, Eg) | 输入 | 有代理读出 | 预测均值 eV | MAE eV | Spearman ρ |\n|---|---:|---:|---:|---:|---:|\n"
    table+="\n".join("| "+" | ".join(map(str,r))+" |" for r in data)
    failures=Counter(r.get("error") for r in rows if r["status"]=="FAIL")
    native=Counter(r["status"] for r in gen)
    report = ("# P3｜带隙代理补充\n\n"
              "使用固定 SLICES 提交中随 HTS 流程发布的 JARVIS OptB88vdW ALIGNN，CPU batch 1。"
              "根据当前 ALIGNN 原生接口提供图、线图和真实晶胞。使用严格加载的 tensor-only 投影，完整训练 checkpoint 中的 optimizer、"
              "scheduler 等状态未执行。首轮旧二元组 API 的故障保留在独立日志和账本中。\n\n"
              + table + "\n\n"
              + f"生成队列状态 {dict(native)}。失败类型，包括参考组，{dict(failures)}。"
                "MAE 限于有预测结果的端点，所有未通过生成与重建的行保留分母。"
                "参考 32 条按固定哈希从附带验证器 CIF 选择。JARVIS 训练数据与本数据的潜在重叠未核查，"
                "泛函和本训练标签的尺度等价关系未经验证。带隙数据可用于定位条件读出的问题，无 DFT 验证。\n")
    with args.output.open("x") as file:
        file.write(report)
    print(*data,sep="\n")
    print("failures",failures)


if __name__=="__main__":
    main()
