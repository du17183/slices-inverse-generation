# P59 一手来源与日期

核查日期 2026-11-25（Asia/Shanghai）。文献是作者论文或原仓库说明。权重和数据的字节证据以 SHA256SUMS 为准。

| 来源 | 已核查内容与可追溯性 |
|---|---|
| [FlowLLM，NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/51d317df78eded9eb3c9d3fb1091c279-Abstract-Conference.html) · [全文](https://arxiv.org/html/2410.23405v1) | 第 4 节和第 5 节，尤其 Table 2 与附录的结构匹配、CHGNet 观测定义 |
| [FlowMM，ICML 2024](https://proceedings.mlr.press/v235/miller24a.html) · [官方仓库](https://github.com/facebookresearch/flowmm) | 流形、坐标和晶格状态、流匹配、作者采样；本地固定 commit `6a96aec3b6eba89f6fa07436f0c8837979abb285` |
| [作者 Crystal Text LLM 仓库](https://github.com/facebookresearch/crystal-text-llm) | LLaMA-2 文本预处理、训练和采样；本地固定 commit `7458b2896e76a389589da1c3ffe2a18a028260fb` |
| [官方 FlowMM 验证 LFS 数据](https://media.githubusercontent.com/media/facebookresearch/flowmm/6a96aec3b6eba89f6fa07436f0c8837979abb285/data/mp20_llama/val.csv) | 仅 32 KiB 与 LFS 指针。见两个 `flowllm_mp20_val.*` 工件。无全量数据复制 |
| [CrystalFlow，Nature Communications 16:9267 (2025)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12537960/) · [官方仓库发布](https://github.com/ixsluo/CrystalFlow/releases) | 论文方法与 A800 实验，源码 HEAD `9c25ff0245d787efd87c9d1d797a8968443608cc` 与权重发布标签分别记录；只取 MPTS-52 CSP |
| [CrystalFlow 原始数据 MPTS-52 验证](https://raw.githubusercontent.com/ixsluo/CrystalFlow/9c25ff0245d787efd87c9d1d797a8968443608cc/data/mpts_52/val.csv) · [Perov 验证](https://raw.githubusercontent.com/ixsluo/CrystalFlow/9c25ff0245d787efd87c9d1d797a8968443608cc/data/perov_5/val.csv) | 各保存前 32 KiB，使用 MPTS-52 第一行成分做作者模型单例。未复制全部基准。数据发布条款不能从 MIT 代码许可证推断 |
| [Riemannian Flow Matching](https://github.com/facebookresearch/riemannian-fm) | 原作者代码，FlowMM 锁定子模块 `a90927909e7df7437a5895ff7174e7b356f8526e` 数值函数测试 |
| [SLICES 原论文](https://www.nature.com/articles/s41467-023-42842-6) · [v4.0.2 仓库](https://github.com/xiaohang007/SLICES) | 真几何后端使用冻结本地 v4.0.2。P26 数据及收据沿用原工程版本 |
| [PCFM 原论](https://arxiv.org/abs/2506.04171) · [Atomistic PCFM workshop](https://openreview.net/pdf?id=QVQjDmIFg0) | 通用与晶体流几何约束的先例 |
| [Geoopt 0.5.1](https://pypi.org/project/geoopt/0.5.1/) · [PyXtal 1.0.9](https://pypi.org/project/pyxtal/1.0.9/) · [Chemparse 0.3.2](https://pypi.org/project/chemparse/0.3.2/) · [p-tqdm 1.4.2](https://pypi.org/project/p-tqdm/1.4.2/) | CPU 复现的小型旁路依赖；仅在本目录安装。下载与许可文件、wheel 和源码哈希同存，原隔离环境未更新 |

[完整输入清单](../data_audit/historical_inputs.csv) · [模型与许可](../reports/P59_license_and_checkpoint_audit.md) · [其他相关论文](../reports/P59_related_crystal_generation_audit.md)
