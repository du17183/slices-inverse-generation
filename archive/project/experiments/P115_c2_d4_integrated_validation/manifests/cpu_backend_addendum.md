# P115 CPU 几何后端接续

C0 Pilot 在 compute-1 的 GPU 已结束且释放。随后 compute-1 的 P96 CPU worker 初始化超出原 120 s 期限，未完成完整评价。初始重构日志和两条局部完成凭据保存在 evaluation_compute-1_startup_stop。后续把不可变的 C0 候选交到 P113 使用的 compute-2 CPU 后端，按原软件、120 s 初始化限制、90 s 单结构限制及质量指标完整评价，无任何 GPU 生成重跑。Pilot 仍须取得完整结果后才能扩大。正式 GPU 与 CPU 评价分离，GPU 记录所在宿主和 UUID，CPU 采用 compute-2。失败端点及初始化中止全部保留。
