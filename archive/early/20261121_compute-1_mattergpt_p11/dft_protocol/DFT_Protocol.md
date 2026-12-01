# 待冻结的独立 PBE 验证协议

工程草案，生成队列 DFT 权限为 0。所有设置先在独立技术样本上做数值收敛核验，再冻结生产参数，工程样本不进主分析。优先申请可核验的 CPU Quantum ESPRESSO。若用户已有授权 VASP，可单独锁同等科学口径。不同程序或标度不直接拼接。 [QE 输入说明](https://www.quantum-espresso.org/Doc/INPUT_PW.html)

| 项目 | 拟采用的口径 |
|---|---|
| 结构输入 | Stage 3 原 CIF SHA 锁定，确认占位、元素和初始几何合法。保留原始输入。先对同构型做固定晶胞/位置的单点与带隙，作为与原代理同构型的主比较。另作 DFT 晶格和坐标弛豫及终态 SCF，报告结构漂移、成分与体积匹配、终态性质 |
| 交换关联 | 主协议标量相对论 PBE。工作流为自旋极化并固定电荷中性。跟候选分别锁定 SCF 与磁态初值。轻元素验证零/低磁起点，过渡金属及 f 区枚举预写 FM 与可实现 AFM/不同初值，保存各解。基准达到同协议收敛后按最低总能选择 |
| 势和截断 | 候选为 PBE SSSP Precision 固定发布及逐元素 SHA。按整个计算的最大推荐 ecutwfc 和 ecutrho 起步，再承受至少 1.25×截断核验，不能跨势族混用纯元素参考。任何势缺失先标明，不改抽中名单 |
| k 点和 SCF | 以倒格矢含 2π 的间距 ≤0.22 Å⁻¹ 起步，Γ 为中心，密网 ≤0.17 Å⁻¹。SCF conv_thr 初始 1e−9 Ry/cell，出具残差与迭代状态，实际阈值靠工程数据锁定。过密晶胞、低维/近零带隙出现异议时单列 |
| 弛豫 | 变胞及原子弛豫，工程草案 MaxF ≤0.02 eV/Å，应力 ≤0.5 GPa，分别检查。最大 150 离子步，达到上限仍不达标为未收敛。单点固定构型的有效能量不依赖几何达到 MaxF，终态合格性依赖弛豫报告 |
| 占据与带隙 | 初始 SCF 在一套固定、经验证的窄展宽下稳定收敛，单独存档占据和 Fermi 信息。用致密均匀网的 NSCF 读取占据和本征值，同时检查两个自旋通道及跨带穿越，报告 PBE Kohn–Sham 间接带隙。简单高对称路径不用于主带隙汇报。0.05 eV 为计划金属边界，0.05–0.20 eV 另报近零不确定层 |
| U、SOC、高精度 | d/f 局域化、磁序或重元素明显作用时，执行预锁定独立敏感性分支。U 值与引入准则先锁，对全套元素参考及竞争相同口径；SOC 需 fully relativistic 势，同样不能和主标度混用。若主与专门分支跨判定窗，标“方法敏感”。HSE06 只在单独授权下抽少量有问题的样本 |
| 工程收敛 | 精化基组/k 点时能量每原子变化 ≤10 meV、带隙 ≤0.05 eV，重复已知相的力与输出路径记录一致。以材料化学与数值查错为主，不用生成件目标命中做放行依据。失败保留，修改协议另起哈希 |

【已直接核查】PBE Kohn–Sham 带隙是电子结构方法给出的本征值差，Fundamental Gap 模型、实验光学带隙和温压条件分开。DFT+U、SOC、HSE06 也各属明确的独立协议。 [QE 电子结构](https://www.quantum-espresso.org/Doc/pw_user_guide/node10.html) · [SSSP](https://sssp.materialscloud.org/) · [MP 电子结构](https://docs.materialsproject.org/methodology/materials-methodology/electronic-structure)

## 形成能与凸包

若所有元素参考都按同 XC、势版本、SOC/U、能量修正、收敛与参考相化学状态重算或已严格匹配，形成能为 (E_total−Σnᵢμᵢ)/Σnᵢ。元素可能需要多个晶态或分子参考，禁止将气相/固相随意代替。候选总能不足以推出稳定性。凸包必须先为候选化学系统的元素及竞争相建同协议能量，自洽处理参考修正，记录数据库 release、被遗漏的相与拟纳入的多晶型。可用公开条目确定待测竞争相，但未经认证不能把其能量填进新 PBE 凸包。Q4 阈值提案为 E-hull ≤0.05 eV/atom（严格零容差作为描述性敏感性），未有同协议凸包时为 UNASSESSED。 [MP 计算协议](https://docs.materialsproject.org/methodology/materials-methodology/calculation-details) · [能量标度修正](https://docs.materialsproject.org/methodology/materials-methodology/thermodynamic-stability/thermodynamic-stability/anion-and-gga-gga%2Bu-mixing)

## 任务产物和判定

输入/最终 CIF、软件版本和二进制 SHA、源事例 ID、资源账本、赝势文件及 SHA、输入参数、网格和对称性、电子/离子收敛、全部磁性初始化、总能、力、应力、带边和占据、失败类型与完整日志。几何偏离原输入则同时列固定构型与终态结果，不把不同结构的差值写成模型误差。无最终 SCF 收敛不产生 L3 标签，有可靠固定构型性质但弛豫失败时分开标记。

[4 个技术样本](Technical_Pilot_Manifest.csv) · [抽样的各档候选输入](DFT_Input_Manifest.csv)
