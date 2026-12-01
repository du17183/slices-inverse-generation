"""Publish the engineering gate without criterion changes."""
from core import HERE,read

lines = ["# P17 联合条件 seed 42 工程 pilot","",
    "**通过工程门，进入预先固定的三任务三种子对照。**","",
    "| 臂 | 更新步 | 前 50 步训练 CE | 末 50 步训练 CE | 验证正文加 EOS CE 前→后 | 训练秒 |",
    "| --- | ---: | ---: | ---: | ---: | ---: |"]
for arm in ("M1","M2","M3"):
    r=read(HERE/f"runs/joint/42/{arm}/training.json")
    assert r["passed"]
    lines.append(f"| {arm} | {r['steps']} | {r['first50']:.6f} | {r['last50']:.6f} | {r['before']['content_eos_ce']:.6f} → {r['after']['content_eos_ce']:.6f} | {r['train_wall_s']:.2f} |")
lines+=["","三组有效执行 500 次更新，无非有限损失或梯度。M2/M3 的输出投影、Value 和联合任务 Key 有非零梯度，原权重与新参数均更新。M3 gate 权重更新，分生成位置与通道的 gate 统计见 training.json。三组验证正文加 EOS CE 都上升，继续训练造成的过拟合风险已出现。工程门只许可公平验证，不能据此归因或宣布收益。",
        "", "固定 500 步不再延长。此次结果直接作为正式 joint:42 的三个匹配 continuation，不重训挑样。",
        "", "[三臂原始日志](../logs/pilot_gpu.log) · [M3 梯度和 gate](../runs/joint/42/M3/training.json) · [冻结门](../configs/preregistered.md)"]
with (HERE/"reports/P17_pilot_results.md").open("x") as f:
    f.write("\n".join(lines)+"\n")
