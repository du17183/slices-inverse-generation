# Canon-B 卷积偏置修正

在首次开发及正式评价前发现，作者固定提交的 configuration_llama_canon.py 将 canon_bias 默认设为 False，canon_helper.py 对启用偏置的默认构造还会拒绝。首版把偏置作为与卷积核并联的零初始化参数。保留其实现、CPU 记录、训练日志和快照作为 superseded/canon_with_bias，与 P85 正式候选隔离。这一版本的训练和原测速计入实际预算。

正式 Canon-B 关闭偏置，复用原训练 Seed、数据顺序、全局冻结时间/曝光、目标、工程误差及全部评估规则。除移除偏置外卷积核、C2 和其他实验臂照旧。重新完成 CPU、GPU 冒烟及 2,000 步训练。该调整先于任何开发或正式生成结果，其他方法保留，不改既有 SHA 封存。
