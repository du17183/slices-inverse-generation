"""Attach one result passage to each immutable mechanism definition after evaluation."""
from pathlib import Path
from statistics import mean

from run_panel import TOP, read


def append(report, message):
    p=TOP/"reports"/report
    text=p.read_text()
    marker="\n## 实测补充\n"
    p.write_text(text.split(marker)[0].rstrip()+"\n"+marker+"\n"+message.strip()+"\n")


def rate(q,k):
    return 100*q[k]


def main():
    d=TOP/"runs/9201/manifests"
    held={a:read(d/f"heldout_{a}.json") for a in ("MLE","K2","PRA","HET","FEPT")}
    base=held["MLE"]["structure_summaries"]
    for arm,name in (("PRA","pointer_attention"),("HET","hierarchical_transformer"),("FEPT","factorized_prediction")):
        stage=held[arm]
        st=stage["structure_summaries"]
        module=stage["mechanism"]
        raw=stage["live_C2"]
        text=(f"冻结权重独立留出 {stage['n_structures']} 条。合法组的 U/V 概率质量为 "
              f"{rate(st['U'],'legal_mass'):.2f}% / {rate(st['V'],'legal_mass'):.2f}%。"
              f"当前总词元 NLL 为 {st['All']['nll']:.4f}，配对 MLE 为 {base['All']['nll']:.4f}。"
              f"真正执行 C2 的 {raw['n']} 个请求中，出现 {raw['dead']} 个死前缀。"
              f"受限位置中原始第一候选被改 {raw['argmax_changed']} 次，共检查 {raw['masked_steps']} 次。"
              f"完整边三词教师强制联合正确为 {sum(module['edge_event_exact'])}/{stage['event_total']}。")
        if arm=="PRA" and module["pointer"]:
            tab=module["pointer"]
            count=sum(q["n"] for q in tab)
            far=sum(q["far"] for q in tab)
            text+=f"\n\n原始指针头在 {count} 处目标索引上的 Top1/Top3 为 "
            text+=f"{100*sum(q['top1'] for q in tab)/count:.2f}% / {100*sum(q['top3'] for q in tab)/count:.2f}%。"
            text+=f"超过 96 的 {far} 个位置上裸指针 Top1 为 {100*sum(q['far_top1'] for q in tab)/far:.2f}%。"
            text+=f"指针平均融合概率 {sum(q['mixture_gate_sum'] for q in tab)/count:.6f}，裸指针平均熵 {sum(q['entropy_sum'] for q in tab)/count:.4f}。"
        if arm=="HET" and module["event_delta"]:
            tab=module["event_delta"]
            text+=(f"\n\n留出中提交 {sum(q['committed_one_token_nodes'] for q in tab)} 个单 Token 节点，"
                   f"{sum(q['committed_three_token_edges'] for q in tab)} 个完整三 Token 边。"
                   f"各批事件读出范数均值 {mean(q['mean_readout_norm'] for q in tab):.4f}。"
                   f"当前事件自注意力对自身的平均质量 {mean(q['mean_committed_event_self_attention'] for q in tab):.4f}。")
        if arm=="FEPT" and module["role_delta"]:
            tab=module["role_delta"]
            count=sum(q["n"] for q in tab)
            text+=(f"\n\n词元组 Top1 {100*sum(q['role_top1'] for q in tab)/count:.2f}%。"
                   f"组级 NLL {sum(q['sum_role_nll'] for q in tab)/count:.4f}，"
                   f"组内 NLL {sum(q['sum_value_nll'] for q in tab)/count:.4f}。两项之和恢复总词元 NLL。")
        off=module["disabled_nll"]
        if off:
            n=sum(q["n"] for q in off)
            text+=(f"\n\n同权重启用与关闭的 NLL 分别为 {sum(q['nll_on_sum'] for q in off)/n:.4f} 与 "
                   f"{sum(q['nll_off_sum'] for q in off)/n:.4f}。该干预量针对已训练权重的留出诊断。")
        else:
            text+="\n\n开发选步回到了原始权重，此正式快照没有激活实验模块。"
        text+=f"\n\n[逐批机制与 SHA](../runs/9201/manifests/heldout_{arm}.json) · [自由生成](P92_generation_results.md)。"
        append(f"P92_{name}.md",text)


if __name__=="__main__":
    main()
