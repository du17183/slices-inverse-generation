# 实现与只读输入

[P43 Parser 与 Token 回环](../../P43_structured_sequence_research/scripts/event43.py) 的半开索引直接给声明和边的 Token 位置。实现在 Graph.parse / encode / verify，逐项复核原生解析。程序只重排完整已知结构，输入分组继承 P66。P62 原目标和优化器未改，NRLS 边交换日志与原优化器输出和次数比对。原始、随机、Degree、Degree/Span、RCM、谱序、BFS、TLS 全纳入。

锁定模型起点 SHA 为 ec952a4de9e207b4686e3ae16f195243f64dc3b0f88ebe1108aa63aaa8f5230e。旧模型及词表不写入。冻结输入、运行资源和实际输出有独立清单。

[nrls67.py](../src/nrls67.py) · [certify67.py](../src/certify67.py) · [input_lock.json](../manifests/input_lock.json) · [unit_tests.log](../logs/unit_tests.log)
