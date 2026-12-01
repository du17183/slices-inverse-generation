# P53 输入和归档完整性

运行前后以原 P53 `SHA256SUMS` 核验 66 项，清单和全部文件哈希一致。副本另存指定输入和原报告，两个必要的路径改动逐行保存。P53 记录的 34 项源输入由副本 verify 脚本逐项用 SHA256 验证。训练集与验证集只使用 P53 认证的 P29/P27 形成能 A 子集。A_test 没有进入任何探针或新增视图筛选。

| CPU 脚本 | 输入 | 允许写入的独立副本产物 |
|---|---|---|
| sensitivity53.py | 认证图、已存第 8 边前缀、目标、留出预测 | 敏感性 JSON、信息量报告补充 |
| r3_prior53.py | 认证图、前缀、终态标签 | 终态先验 JSON、CPU 探针报告补充 |
| verify53.py | 用户原任务、预注册、预测、前缀和标签、输入 SHA 清单 | 验证 JSON |

三份脚本均不修改 manifest，不运行 StructureMatcher。终态图、最终分量及周期秩只出现在历史对照标签侧。敏感性只使用预测所需的配对标签和先前可见关系。P54 的前缀归档从已认证历史 Token 串恢复，不直接读取 CIF。训练按晶体组拆分，基线使用当时可见的长度。唯独另外列出的离线上界两臂同时使用真实最终长度和边数。

[源输入 SHA](../p53_copy/data/input_sha256.json) · [源版本](../p53_copy/data/source_versions.json) · [P53 清单副本](../data/p53_archive_manifest.txt) · [运行前](../data/p53_archive_before.sha256) · [运行后](../data/p53_archive_after.sha256) · [Env diff](../data/p53_env_diff.patch) · [路径 diff](../data/p53_common_diff.patch) · [原脚本 SHA](../data/p53_original_scripts.sha256)
