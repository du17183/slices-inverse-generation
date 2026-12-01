# P47 形成能代理、组成和晶系

冻结 P0/P17 NequIP OAM-L 加元素参考。历史 238 结构代理误差约 0.186 eV/atom。固定目标 −1.0 eV/atom，命中窗 ±.35。MAE 仅针对合理且可评估输出；命中率以全请求及合理结构为两分母。组成及晶系偏移是结果的一部分，可改变可评分样本构成。

| 臂 | 解码 | MAE | 预测分母 | 覆盖合理% | 命中/全部 | 命中/合理 |
| --- | --- | --- | --- | --- | --- | --- |
| A0 | C0 | 0.54092 | 260 | 100.00% | 15.00% | 28.85% |
| A0 | C2 | 0.56564 | 457 | 100.00% | 22.60% | 24.73% |
| A1 | C0 | 0.35811 | 336 | 100.00% | 38.00% | 56.55% |
| A1 | C2 | 0.41178 | 479 | 100.00% | 46.40% | 48.43% |
| A2 | C0 | 0.36955 | 277 | 100.00% | 30.80% | 55.60% |
| A2 | C2 | 0.42716 | 482 | 100.00% | 43.40% | 45.02% |
| A3 | C0 | 0.37844 | 313 | 100.00% | 34.00% | 54.31% |
| A3 | C2 | 0.41911 | 484 | 100.00% | 45.60% | 47.11% |
| A4 | C0 | 0.40770 | 254 | 100.00% | 22.80% | 44.88% |
| A4 | C2 | 0.46502 | 484 | 100.00% | 37.80% | 39.05% |
| A5 | C0 | 0.40479 | 250 | 100.00% | 24.40% | 48.80% |
| A5 | C2 | 0.45164 | 483 | 100.00% | 39.20% | 40.58% |
| A6 | C0 | 0.38774 | 265 | 100.00% | 25.80% | 48.68% |
| A6 | C2 | 0.44102 | 478 | 100.00% | 39.00% | 40.79% |
| A6T | C0 | 0.46105 | 241 | 100.00% | 18.40% | 38.17% |
| A6T | C2 | 0.50053 | 476 | 100.00% | 31.80% | 33.40% |

| 比较 | MAE Δ[95%] | 全请求命中 Δpp |
| --- | --- | --- |
| A6-A0:C0 | -0.15318 [-0.19508, -0.10959] | 10.80 [5.60, 15.80] |
| A6-A0:C2 | -0.12462 [-0.15805, -0.09144] | 16.40 [10.80, 21.80] |
| A6-A1:C0 | 0.02962 [-0.01570, 0.07158] | -12.20 [-17.20, -7.60] |
| A6-A1:C2 | 0.02924 [-0.01155, 0.06483] | -7.40 [-12.20, -2.80] |
| A6-A2:C0 | 0.01819 [-0.01519, 0.05443] | -5.00 [-9.40, -0.80] |
| A6-A2:C2 | 0.01386 [-0.00679, 0.03452] | -4.40 [-8.80, -0.40] |
| A6-A3:C0 | 0.00930 [-0.02136, 0.04062] | -8.20 [-11.40, -5.00] |
| A6-A3:C2 | 0.02191 [-0.00115, 0.04500] | -6.60 [-10.40, -2.80] |
| A6-A4:C0 | -0.01996 [-0.04570, 0.00616] | 3.00 [0.00, 6.00] |
| A6-A4:C2 | -0.02400 [-0.04297, -0.00633] | 1.20 [-2.00, 4.80] |
| A6-A5:C0 | -0.01705 [-0.04636, 0.01310] | 1.40 [-1.80, 4.40] |
| A6-A5:C2 | -0.01062 [-0.03026, 0.00872] | -0.20 [-4.40, 3.60] |
| A6T-A2:C0 | 0.09150 [0.04232, 0.14154] | -12.40 [-17.60, -7.40] |
| A6T-A2:C2 | 0.07337 [0.04612, 0.10269] | -11.60 [-16.60, -6.60] |

| 臂 | 解码 | 常见组成（前三） | 实际晶系 |
| --- | --- | --- | --- |
| A0 | C0 | [('TmAs', 3), ('CeGe', 3), ('LuRh', 3)] | {'triclinic': 163, 'tetragonal': 9, 'cubic': 64, 'orthorhombic': 7, 'monoclinic': 13, 'trigonal': 2, 'hexagonal': 2} |
| A0 | C2 | [('TmAs', 3), ('CeGe', 3), ('LuRh', 3)] | {'triclinic': 346, 'tetragonal': 9, 'cubic': 64, 'orthorhombic': 9, 'monoclinic': 25, 'trigonal': 2, 'hexagonal': 2} |
| A1 | C0 | [('TmAs', 7), ('LaSb2Pd', 6), ('ZnS', 6)] | {'triclinic': 151, 'monoclinic': 30, 'tetragonal': 43, 'cubic': 61, 'orthorhombic': 33, 'hexagonal': 8, 'trigonal': 10} |
| A1 | C2 | [('LaSb2Pd', 7), ('TmAs', 7), ('MgTaN2', 6)] | {'triclinic': 283, 'monoclinic': 36, 'tetragonal': 45, 'cubic': 61, 'orthorhombic': 36, 'hexagonal': 8, 'trigonal': 10} |
| A2 | C0 | [('LuRh', 5), ('TbPd', 4), ('NdSnPt', 4)] | {'triclinic': 135, 'tetragonal': 25, 'monoclinic': 27, 'cubic': 57, 'orthorhombic': 24, 'hexagonal': 7, 'trigonal': 2} |
| A2 | C2 | [('LuRh', 5), ('TbPd', 4), ('LaPt', 4)] | {'triclinic': 306, 'tetragonal': 27, 'monoclinic': 46, 'cubic': 59, 'orthorhombic': 31, 'hexagonal': 9, 'trigonal': 4} |
| A3 | C0 | [('LaSb2Pd', 5), ('TbPd', 5), ('NdSnPt', 5)] | {'triclinic': 143, 'tetragonal': 29, 'cubic': 59, 'orthorhombic': 32, 'hexagonal': 14, 'monoclinic': 32, 'trigonal': 4} |
| A3 | C2 | [('LaSb2Pd', 6), ('TbPd', 5), ('TmAs', 5)] | {'triclinic': 293, 'tetragonal': 30, 'cubic': 60, 'monoclinic': 41, 'orthorhombic': 40, 'trigonal': 6, 'hexagonal': 14} |
| A4 | C0 | [('LuRh', 5), ('Nb2Se3', 4), ('HoAlPd', 4)] | {'triclinic': 128, 'tetragonal': 18, 'monoclinic': 27, 'cubic': 58, 'orthorhombic': 20, 'hexagonal': 3} |
| A4 | C2 | [('CeGaIr', 6), ('LuRh', 5), ('Nb2Se3', 4)] | {'triclinic': 330, 'orthorhombic': 28, 'tetragonal': 19, 'monoclinic': 38, 'cubic': 60, 'hexagonal': 6, 'trigonal': 3} |
| A5 | C0 | [('CeGaIr', 5), ('LuRh', 5), ('TbPd', 4)] | {'triclinic': 128, 'tetragonal': 18, 'monoclinic': 23, 'cubic': 56, 'orthorhombic': 19, 'hexagonal': 5, 'trigonal': 1} |
| A5 | C2 | [('CeGaIr', 6), ('NdSnPt', 5), ('LuRh', 5)] | {'triclinic': 328, 'tetragonal': 18, 'monoclinic': 44, 'cubic': 57, 'orthorhombic': 27, 'hexagonal': 7, 'trigonal': 2} |
| A6 | C0 | [('CeGaIr', 5), ('LuRh', 5), ('LaCePt2', 4)] | {'triclinic': 132, 'monoclinic': 21, 'tetragonal': 19, 'cubic': 58, 'orthorhombic': 28, 'hexagonal': 4, 'trigonal': 3} |
| A6 | C2 | [('CeGaIr', 6), ('LuRh', 5), ('Nb2Se3', 4)] | {'triclinic': 313, 'monoclinic': 36, 'tetragonal': 20, 'cubic': 59, 'orthorhombic': 39, 'hexagonal': 6, 'trigonal': 5} |
| A6T | C0 | [('TbIr', 6), ('LuRh', 5), ('Tl6BS7', 4)] | {'triclinic': 134, 'tetragonal': 15, 'cubic': 59, 'orthorhombic': 10, 'monoclinic': 19, 'hexagonal': 1, 'trigonal': 3} |
| A6T | C2 | [('TmAs', 7), ('TbIr', 6), ('LuRh', 5)] | {'triclinic': 341, 'monoclinic': 35, 'tetragonal': 17, 'cubic': 64, 'orthorhombic': 14, 'hexagonal': 2, 'trigonal': 3} |

[全部组成及晶系预测覆盖](../data/property_distributions.json)。形成能是模型代理。
