# MDLM 后验与揭示顺序

冻结 P60 的 \(t_i=1-i/16\)，吸收反向转移以 \(s/t\) 留 MASK、\(1-s/t\) 揭示，已知位置拷贝。A2/A3/A5 均用先于职位采样的同形状均匀随机 tape，保留独立 reveal gate。A5 条件化的是本步 clean-token 因子，不把它当作完整反向转移概率；未选揭示位置不提交，相关概率只边际化。无额外网络调用，没有绑定事件级揭示改变时钟。

A4 使同一 inpaint 的最后候选从已缓存 logits 局部回修，不改变原一轮去噪步数，但终点修复和训练后的原扩散分布不同。A1 使用同路径同 tape 测试逐位相等。A5 无激活因子与 A3 同路径，作用范围从联合记录和不同 raw 结果数核对。

[P60 原 sampler](../../P60_structure_aware_discrete_diffusion/src/mdlm60.py) · [测试](../tests/test_joint61.py)
