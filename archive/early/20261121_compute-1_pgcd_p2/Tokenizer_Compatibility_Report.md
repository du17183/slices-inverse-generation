# Tokenizer 与权重迁移可行性

**STOP【已直接核查】** 结束 HF→v4.0.2 的权重迁移准入。完整字符串与 ID 对照共 186 行，在 [token_mapping.csv](audit/token_mapping.csv)。HF 映射基于 P1 封存的 130 行官方可见文本，按 wrapper 加特殊词再字典序排序。v4.0.2 从联合配置的 stoi 直接读取。共有 129 项，零项同 ID。旧独有 Ar、Ne、Xe。新独有 54 项，净增 51，含群头 token 和六种新增元素（Ac、Np、Pa、Pu、Th、U）。

| 合同 | HF 发布 | v4.0.2 目标 |
|---|---|---|
| 切分与编码 | SimpleTokenizer 用 text.split()，任意空白分隔，未知词查字典抛错 | dataset 用 strip().split(" ")，含重复空格时行为不同，训练文本使用单空格。前缀可有 SLICES-PLUS 群头，其后是元素、边端点、三字符像移。 |
| 特殊词 | 实际 wrapper 的大于号 ID 39、小于号 ID 38。config 中 BOS/EOS 130/131，与 wrapper 取法不一致。 | 大于号 ID 40、小于号 ID 39，开始 / 填充语义由训练实现定义。P2 使用首小于号终止以及达到上限时的同义合法性检查。 |
| token embedding 与 LM head | 132×768，两张独立权重表 | 183×256（已发布 INI）或 183×512（联合训练脚本 / 本地历史），同样解绑定 |
| 位置编码 | 学习式绝对位置 397×768，模型输入含起始符，属性另前置 | 学习式绝对位置 415×d，属性和晶系在各自分支分别前置 |
| 注意力 | 有属性时 398×398 下三角，位置由序列前缀逐索引拿取 | 每分支学习位置从同一表切片，416×416 causal buffer 兼容 checkpoint。源码标准 attention 由 SDPA 因果机制约束，Flash 走 causal=True。默认原生采样在超长时裁剪模型上下文，正式比较始终停在 415 步。 |

[HF 词表与包装器](https://huggingface.co/xiaohang07/MatterGPT/blob/main/mattergpt_wrapper.py#L231) · [HF config](https://huggingface.co/xiaohang07/MatterGPT/blob/main/config.json) · [HF GPT](https://huggingface.co/xiaohang07/MatterGPT/blob/main/model.py) · [v4.0.2 dataset.py:17](../../slices_baseline_diagnostic_20261120/upstream/MatterGPT/1_train_generate/dataset.py#L17) · [v4.0.2 model.py:73](../../slices_baseline_diagnostic_20261120/upstream/MatterGPT/1_train_generate/model.py#L73) · [位置及输出定义:180](../../slices_baseline_diagnostic_20261120/upstream/MatterGPT/1_train_generate/model.py#L180)

【由数据推断】在完全相同的网络、上下文和 token 字符串集合下，双表按字符串同时重排，令 E'π(i)=Eᵢ、W'π(i)=Wᵢ，隐藏状态和对应 logits 等价。此处即使假设隐藏向量不变，129 个公共 logits 一致只保证在公共集合上重新归一时一致。删除旧列、新列进入 softmax 分母会改变全词表概率，原采样的 top-k/top-p 集合也可能变。CPU 合成实验的共有 logit 和共有子集概率最大差均为 0，全词表概率最大差 0.02739。该值仅是构造反例，无法外推到生成模型。实际旧模型和新模型的隐藏宽度、注意力栈、条件输入本身已经不同，直接行拷贝无定义。 [CPU 结果](results/tokenizer_cpu.json)

【由数据推断】若另立迁移研究且先固定原主干，同宽新增行可用公开实现的独立 N(0,0.02²) 初始化作为对照。保留旧位置的前 397 行，再用独立记录种子的初始化给 18 个新位置分配参数，同时重建因果 mask、位置切片及训练长度处理。随机行没有已学语义。旧前缀仅在旧输入可表达、旧主干和条件接口完全一致、独立函数检查通过时才可谈保真。新位置、新词和新增晶系分支需要训练和留出验证。此处未导出迁移权重，改写词元数量或配置不构成兼容性证据。
