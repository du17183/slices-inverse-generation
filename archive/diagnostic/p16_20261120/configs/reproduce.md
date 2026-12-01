# 执行与重现

全部新增文件写入 P1.6。需要使用原生固定提交、已验证的 A 补丁覆盖层、P1.5 干净数据 SHA 和 OAM-S/L CPU 模型。根盘空间不足，因此临时文件与缓存均指向本目录。原始仓库内容未编辑。

1. `build_patch.py` 从固定源码建立独立副本。使用 `PYTHONPATH=p16/runtime/patched/src:$PYTHONPATH` 运行 `audit_basis.py`。A 的启动与本地兜底日志均保存。
2. `budget_traces.py` 逐条回放 P1.5 的四个失败，不改变 token。B 的原生/增量候选、四臂配对、额外 EOS 和四例复现调用见 `sample_p16.py`。同一份 checkpoint 的生成协议一致。
3. `configs/gpu_run.sh B` 调用 compute-2 单卡。CPU 解析及正文重建由 `configs/cpu_eval.sh B` 在释放 GPU 后依次完成。所有已保存结果保留 ID。无须重新执行 B 来补 launcher 退出回执。
4. `configs/run_after_B.sh` 只有完成 B 报告后才调用 C 三个新训练。C 阶段对各模型严格重新加载最佳模型及独立测试，随后运行 200 对请求。CPU 使用固定上游解码。C 结果记录完成后才调用 D。
5. `geometry_stages.py` 在 CPU 拷贝 S0、S1、预优化、S2、S3 与 OAM-L 能量读取前后的数据。它不改计算数学及输出。图比较使用 P1.5 的有界周期图等价函数。E 由 `report_de.py` 只读计算。

原始结果与进程证据见 logs、results/p16、阶段源文件 SHA 和完整清单。重跑时用另一个独立目录以保留原始证据。
