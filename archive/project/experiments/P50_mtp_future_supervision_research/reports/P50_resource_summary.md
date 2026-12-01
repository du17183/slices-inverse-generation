# P50 实测算力汇总

|阶段|GPU|启动状态|持卡秒|GPU·h|证据|
|---|---|---|---:|---:|---|
|LightMTP|compute-2 GPU0|PASS|931.965|0.258879|[LightMTP_gpu_receipt.json](../data/LightMTP_gpu_receipt.json)|
|MuToR|compute-2 GPU0|PASS|1291.321|0.358700|[MuToR_gpu_receipt.json](../data/MuToR_gpu_receipt.json)|
|TOP|compute-2 GPU0|PASS|986.344|0.273985|[TOP_gpu_receipt.json](../data/TOP_gpu_receipt.json)|
|TOP|compute-2 GPU0|STOP|14.922|0.004145|[TOP_gpu_receipt.json](../TOP/attempt_001_smoke/TOP_gpu_receipt.json)|

总计 3224.552 卡秒，0.895709 GPU·h。计入失败冒烟及控制组生成，CPU 后端与最终统计在无 CUDA 的环境中完成。三个阶段均只用 GPU0。
- TOP CPU pipeline 墙钟 1185.49 秒（含等待生成），固定 24 核，6,000 条请求。
- MuToR CPU pipeline 墙钟 1528.71 秒（含等待生成），固定 24 核，4,000 条请求。
- LightMTP CPU pipeline 墙钟 637.02 秒（含等待生成），固定 24 核，4,000 条请求。
