"""Reaggregate archived P47 cells and verify train reuse without modifying P46/P47."""
import json
from pathlib import Path

import numpy as np

import stats46 as statistics
import study47 as old


HERE = Path(__file__).resolve().parents[1]
DATA = HERE / "data"
REPORTS = HERE / "reports"
ARMS = ("A0", "A1", "A2", "A3", "A6")
NAMES = ("Frozen", "MLE", "K=2", "A3 半权重", "CA-MTP")


def archive_identity():
    records = {}
    expected = {"A1": "M1", "A2": "M3"}
    order = old.P46 / "data/schedule_42.npy"
    initial_sha = old.sha(old.START)
    assert initial_sha == old.START_SHA
    for a in ARMS:
        model, digest, step = old.weight_path(a)
        assert old.sha(model) == digest
        rec = {"identity": str(model), "model_sha256": digest, "update": step}
        if step:
            train = old.P46 / "runs/seed_42" / expected[a] if a in expected else old.root(a)
            receipt = old.data(train / "receipt.json")
            lines = [json.loads(line) for line in (train / "updates.jsonl").read_text().splitlines()]
            groups = receipt["counts"]
            assert receipt.get("init_sha", receipt.get("initial_sha")) == initial_sha
            assert receipt["seed"] == 42 and receipt["data_order_sha"] == old.sha(order)
            assert len(lines) == step == 2000 and {x["lr"] for x in lines} == {1e-4}
            assert sum(x["input_tokens"] for x in lines) == groups["input_tokens"] == 9266069
            if a in ("A2", "A3"):
                field = "components" if a == "A2" else "used_future_nll"
                coefficient = 1. if a == "A2" else .5
                for x in lines:
                    h1, h2 = x[field] if a == "A2" else (x["next_nll"], x["future_nll"])
                    assert abs(x["loss"] - .5 * (h1 + coefficient * h2)) < 1e-6
                assert sum(x["future_labels"] for x in lines) == 9202069
            rec.update(active_s=sum(x["step_s"] for x in lines), wall_s=receipt["wall_s"],
                       training_receipt=str(train / "receipt.json"), nll=receipt["validation"][str(step)],
                       steps_sha256=old.sha(train / "updates.jsonl"),
                       initial_sha256=initial_sha, schedule_sha256=old.sha(order), tokens=groups)
        else:
            rec.update(active_s=0., wall_s=0., nll=old.data(old.root("A3") / "step_0/validation.json"))
        records[a] = rec
    return records


def main():
    identity = archive_identity()
    statistics.PLAN = {**statistics.PLAN, **old.PLAN, "bootstrap_seed": old.PLAN["stats_seed"]}
    odb = old.data(old.DATA / "results.json")
    saved = {(q["arm"], q["decode"]): q for q in odb["cells"]}
    groups = sorted({q["crystal_group"] for q in old.data(old.DATA / "roster.json")})
    rng = np.random.default_rng(old.key("paired generation bootstrap"))
    boot = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=old.PLAN["bootstrap"])
    derived, draws, locked = {}, {}, {}
    for a in ARMS:
        for d in ("C0", "C2"):
            loc = old.root(a) / d
            statistics.dump = lambda path, result: old.dump(DATA / f"{a}_{d}_{path.name}", result)
            cell, sample_draw = statistics.outcomes(loc, 42, a, d, groups, boot)
            for field in ("unique", "novel", "seen", "rate_proxy_mae", "rate_geometry", "reasonable_unique_min"):
                assert cell[field] == saved[a, d][field], (a, d, field)
            derived[a, d], draws[a, d] = cell, sample_draw
            locked[f"{a}/{d}"] = {p: old.sha(loc / p) for p in ("raw.json", "outcomes.json", "matching.json",
                                                            "distances.npz", "decode_timing.json", "cpu_timing.json")}
    delta = {}
    for a in ("A0", "A1", "A2", "A6"):
        for d in ("C0", "C2"):
            delta[f"A3-{a}:{d}"] = {metric: statistics.effect(v, draws[a, d][metric], metric)[0]
                                    for metric, v in draws["A3", d].items()}
    old.dump(DATA / "historical_audit.json", {"cells": list(derived.values()), "contrasts": delta,
                                            "training": identity, "input_sha256": locked})
    lines = ["# P48-A｜A3 历史复核", "", "【已直接核查】P47 单训练 seed 42。同一请求名单下，从 5 臂 × 2 解码的 5,000 条逐请求结果、匹配图、指纹和计时重聚合，关键字段与冻结结果逐项一致。P47 的 −8.40 pp 对应 A6−A3 的 **C0 合理唯一率**。", "",
             "P46 标准损失为 `(H1 + H2)/2`。A3 使用 `(H1 + 0.5 H2)/2`。因此相对主损失的 λ₀=1，整体 1/2 缩放保留。W0 沿用 P46 单头 H1 损失。A3 和 K=2 的 2,000 个更新逐行重算对应公式。", "",
             "| 指标 | " + " | ".join(NAMES) + " |", "|---|---:|---:|---:|---:|---:|"]
    for d in ("C0", "C2"):
        for title, field, scale in [("合理唯一率 %", "rate_unique", 100), ("训练集外合理唯一率 %", "rate_novel", 100),
                                    ("训练集匹配的合理唯一数", "seen", 1), ("几何两两平均", "rate_geometry", 1),
                                    ("形成能代理 MAE（eV/atom）", "rate_proxy_mae", 1), ("合理唯一／分钟", "reasonable_unique_min", 1)]:
            lines.append(f"| {d} {title} | " + " | ".join(f"{derived[a, d][field]*scale:.4f}" for a in ARMS) + " |")
    for title, fn in [("Next-token NLL", lambda z: z["nll"]["nll"]), ("长序列 NLL", lambda z: z["nll"]["long_nll"]),
                      ("活跃训练 GPU·h", lambda z: z["active_s"] / 3600), ("存档训练进程 GPU·h", lambda z: z["wall_s"] / 3600)]:
        lines.append(f"| {title} | " + " | ".join(f"{fn(identity[a]):.5f}" for a in ARMS) + " |")
    lines.extend(["", "冻结模型 NLL 用 A3 权重更新前的相同 H1 路径。含代理的误差仅用成功且可评分样本。合理唯一、训练集外及训练集匹配指标的分母为每格 500 条。时间包含宿主、共享负载与运行切换，具体设备见 P47 计时档案。", "",
                  "| A3−对照 | 合理唯一率差 pp [95% CI] | 训练集外差 pp [95% CI] | 代理 MAE 差 [95% CI] |", "|---|---:|---:|---:|"])
    for a, effects in delta.items():
        conf = []
        for metric, scale in (("unique", 100), ("novel", 100), ("proxy_mae", 1)):
            effect = effects[metric]
            conf.append(f"{effect['delta']*scale:+.4f} [{effect['ci'][0]*scale:+.4f}, {effect['ci'][1]*scale:+.4f}]")
        lines.append(f"| {a} | " + " | ".join(conf) + " |")
    lines.extend(["", "【由数据推断】A3 在 C0 高于标准 MTP、低于同曝光 MLE。在 C2 与标准 MTP 的合理唯一计数一致。独立比较仍需重新生成。P46 三种子结论保留为 INCONCLUSIVE，C2 局部收益与其余护栏分开解读。", "",
                  "[P47 冻结报告](../../P47_constraint_aware_mtp/reports/P47_decision.md) · [P46 三种子报告](../../P46_mtp_k2_replication/reports/P46_decision.md) · [汇总与 SHA](../data/historical_audit.json)"])
    (REPORTS / "P48_A3_historical_reaudit.md").write_text("\n".join(lines) + "\n")
    print("P48-A PASS: 5000 archived outcomes recomputed, 5 model identities matched", flush=True)


if __name__ == "__main__":
    main()
