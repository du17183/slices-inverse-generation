# 许可证与作者权重

| 项目 | 固定提交 | 许可与资产核对 |
|---|---|---|
| FlowMM | `6a96aec3b6eba89f6fa07436f0c8837979abb285` | 根许可证 CC BY-NC 4.0，子模块单独核查；公开源码与划分已定位，核查的官方仓库发布及 README 未取得作者权重 |
| Crystal Text LLM | `7458b2896e76a389589da1c3ffe2a18a028260fb` | CC BY-NC 4.0；LLaMA-2 能力与许可证需单独满足；核查的官方发布及 README 未取得完整两段权重 |
| Riemannian FM | `a90927909e7df7437a5895ff7174e7b356f8526e` | FlowMM 固定 submodule；CC BY-NC 4.0；本次只基于源码数值验证 |
| CrystalFlow | `9c25ff0245d787efd87c9d1d797a8968443608cc` | MIT 源码；发布标签 SHA `d77d6d0ac870d9bab5245276e9b60e569a6b50d8` 区别于源码 HEAD。留存两者。只下载官方较小 CSP MPTS-52 单份权重，没有下载合集 |

【已直接核查】发布 ZIP 206,336,334 字节，作者 SHA256 `8558cc6756734f3aa16420b505c7101d0648baa74e17ff07a1ee1b3939a28e03`，实测一致。内含 checkpoint SHA256 `b5c6c674af98c29d0da618a7bef1a76bd66504a683fe984366df8d24520ff4a3` 及 YAML SHA256 `259984f037185b59bf62a888a095cb77bc990ce4c91dd395fa31b69c838cba6e`。Zenodo 元数据路径的请求返回 403，GitHub release 资产可获取。MIT 源码许可不能替代 LLaMA 或外部数据许可。未确认权重单独再分发条款，成果路径保留来源。

[FlowMM 许可](../official_repositories/flowmm/LICENSE.md) · [语言模型许可](../official_repositories/crystal-text-llm/LICENSE.md) · [CrystalFlow 官方 Release](https://github.com/ixsluo/CrystalFlow/releases) · [CrystalFlow 许可](../official_repositories/CrystalFlow/LICENSE)
