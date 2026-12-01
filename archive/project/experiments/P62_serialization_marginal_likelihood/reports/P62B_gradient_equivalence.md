# 训练目标的数学和 CPU/GPU 工程门

【已直接核查】原概率参考、解析梯度、K=1 回退、τ=1、τ→∞、极端 NLL、重复视图、EOS、Padding，以及按共同总分母梯度累积等价均由 CPU 测试覆盖。排序增量在随机事件图单调且保持边身份。第五项专门模拟 90 秒机制的短时间版本，超时子 worker 被清除，下一任务由新 worker 正常结算。正式配置无分批梯度累积，因为 batch32 直接装入。GPU 24 更新前测实际观测有限梯度、参数更新、权重严格重载和因果前缀检查。这里只验证模型权重恢复，训练器 Optimizer/RNG 的整状态断点恢复尚无证据。

[5 项测试结果](../logs/cpu_all_checks.log) · [概率单测](../tests/test_p62.py) · [CPU timeout 单测](../tests/test_watchdog62.py) · [基准记录](../metrics/)
