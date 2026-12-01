# P8 · NCAO

**STOP NCAO 作为独立算法。** HVP 与受盒限制的负曲率检测技术上可行，无法证明比简单扰动有额外产出。完整版本保留 Stage 1+2 对原生差分的加速，但这与 Lanczos 的研究价值是两个问题。[最终判定](reports/P8_GO_STOP_Decision.md)

- **根因复现。** 原生、解析与独立数值各 5 次，结果逐次相同。原 A1 鞍点在 9 个自由变量上的最低曲率约 −6.21。[根因报告](reports/P8_Root_Cause_Report.md)
- **HVP 验证。** 164 光滑方向通过，8 跨分支单列。Lanczos 在已知点 9 步定位，判定 125 个有参考的实际端点中仅此一例阳性。[HVP 报告](reports/P8_HVP_Report.md)
- **决定性对照。** 已知点 B2 与 B4 各 32/32，两个困难组各 0/40；新组 2 个原生前端失败含在分母。[逃逸和质量](reports/P8_Saddle_Escape_Report.md)
- **整段 CPU。** 新组 B5 1.740× [1.092,2.360]，同组 B2 和 B4 均约 2.18×。P7 困难组原生回退减少，但并未证明曲率搜索增益。[性能](reports/P8_Performance_Report.md)

[来源核查](audit/P7_Reproduction.md) · [环境](audit/environment.json) · [固定方案](configs/protocol.json) · [代码](src/) · [六臂](methods/) · [哈希](FILES_SHA256SUMS)

CPU 复查从 [环境配置](configs/cpu.sh) 加载。先重现 [根因](src/reproduce.py) 和 [HVP](src/validate_hvp.py)，再按 [终点触发](src/trigger8.py)、[同起点对照](src/compare8.py)、[整段复跑](src/integrate8.py) 和 [配对统计](src/assess8.py) 执行。原始群组与阈值由固定资料读取，每次复跑使用独立目录以保存本轮证据。未执行 Stage 3、DFT、生成或训练。

