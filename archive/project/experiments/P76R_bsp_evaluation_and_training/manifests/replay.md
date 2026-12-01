# P76-R CPU 复验

实验根目录中的 MD5 已按发布注册表验证，进一步核对 `manifests/*.sha256` 及 `SHA256SUMS`。主要数据处理入口为 `src/data76r.py`，可用 `CUDA_VISIBLE_DEVICES=''` 和项目原 CPU Python 在同布局副本运行。该步骤生成结构审计、逐候选 ledger 和主/同组成名单。WBM 选择始终先于任何预测。输入的 WBM 文件 ID 分别为 53161832、71653870、40387775，NIST MEGNet 文件 ID 为 26724977。

`src/predict76r.py ALIGNN --input-sha <封存结构 JSONL 的 SHA256>` 使用原 Env-A，当前目录设置本地 MPL/XDG/DGL 缓存和 `CUDA_VISIBLE_DEVICES=''`。`src/predict76r.py P0 --input-sha <同上>` 使用项目环境及固定 SLICES 历史源和 NequIP CPU 资产。两者均以排他方式落盘。E2 记录由 `src/e2_exposure.py` 复算。通过项目 CPU Python 运行 `src/stats76r_v2.py` 统计已保存预测。初版统计程式仅有 JSON 布尔序列化问题，修复版的三张结果表逐字节匹配。冻结门槛与输入未改。

`src/render76r.py` 生成主结果表。现存最终报告包含对 P0 预训练边界及统计序列化修复的核查补充。运行时 `PYTHONDONTWRITEBYTECODE=1`，原 P76、P65、P46 及 C2 文件仅作只读输入。无正式训练或生成命令执行。
