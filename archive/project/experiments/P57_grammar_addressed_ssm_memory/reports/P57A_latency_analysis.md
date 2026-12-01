# 稳态时延与开销

P50 单步开销增加 10.5%–14.8%（相对同缓存路径）。真实最长跨度夹具 P46:43:M3:C2:300 的 U 查询距节点声明 404 Token。

| 真实案例 | Token | P50 增量 | P95 增量 | 当前消耗角色 |
| --- | --- | --- | --- | --- |
| 32 | 32 | 11.06% | 9.72% | V |
| 64 | 64 | 14.79% | 17.63% | U |
| 128 | 128 | 14.03% | 29.55% | U |
| 256 | 256 | 10.51% | 12.98% | V |
| longest | 415 | 10.84% | 11.55% | V |

| 组 | 算例 | 重复 | P50 ms | P95 ms | P99 ms | Token/s | 已量 launch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| prefill_32 | native | 30 | 4.1075 | 4.4797 | 4.7597 | 7790.56 | — |
| prefill_32 | cached_baseline | 30 | 4.7294 | 4.9006 | 5.0766 | 6766.12 | — |
| prefill_32 | ga_srm | 30 | 5.4825 | 5.7042 | 5.8039 | 5836.72 | — |
| decode_32 | cached_baseline | 30 | 3.8169 | 3.9257 | 4.7801 | 261.99 | — |
| decode_32 | ga_srm | 30 | 4.2390 | 4.3072 | 4.3492 | 235.91 | — |
| prefill_64 | native | 30 | 4.1501 | 4.2556 | 4.2774 | 15421.34 | — |
| prefill_64 | cached_baseline | 30 | 4.9132 | 5.0533 | 5.2465 | 13026.21 | — |
| prefill_64 | ga_srm | 30 | 5.7231 | 5.9934 | 6.1088 | 11182.79 | — |
| decode_64 | cached_baseline | 30 | 3.9282 | 4.0267 | 4.0295 | 254.57 | — |
| decode_64 | ga_srm | 30 | 4.5092 | 4.7366 | 5.7047 | 221.77 | — |
| prefill_128 | native | 30 | 4.0676 | 4.2816 | 4.4666 | 31468.54 | 264 |
| prefill_128 | cached_baseline | 30 | 5.0552 | 5.6867 | 5.9985 | 25320.23 | 295 |
| prefill_128 | ga_srm | 30 | 5.9944 | 6.3620 | 6.4117 | 21353.36 | 320 |
| decode_128 | cached_baseline | 30 | 4.6937 | 4.7991 | 5.0981 | 213.05 | 265 |
| decode_128 | ga_srm | 30 | 5.3520 | 6.2172 | 6.8426 | 186.85 | 286 |
| prefill_256 | native | 30 | 4.7174 | 4.8759 | 5.8907 | 54267.08 | — |
| prefill_256 | cached_baseline | 30 | 6.3096 | 6.5625 | 6.7418 | 40573.33 | — |
| prefill_256 | ga_srm | 30 | 7.2864 | 7.5262 | 8.0122 | 35133.95 | — |
| decode_256 | cached_baseline | 30 | 4.7265 | 4.8654 | 5.0442 | 211.57 | — |
| decode_256 | ga_srm | 30 | 5.2234 | 5.4968 | 5.7006 | 191.45 | — |
| prefill_longest | native | 30 | 5.3971 | 5.5864 | 6.0848 | 76893.17 | 213 |
| prefill_longest | cached_baseline | 30 | 7.2675 | 7.7433 | 8.0551 | 57103.41 | 244 |
| prefill_longest | ga_srm | 30 | 8.2845 | 8.6106 | 8.6909 | 50093.52 | 269 |
| decode_longest | cached_baseline | 30 | 4.7138 | 4.9590 | 6.5831 | 212.15 | 265 |
| decode_longest | ga_srm | 30 | 5.2246 | 5.5315 | 5.5654 | 191.40 | 284 |
| component_prefill_32 | baseline_head_on_captured_state | 30 | 0.1011 | 0.1332 | 0.1556 | 316613.82 | — |
| component_prefill_32 | p56_ssm | 30 | 0.2929 | 0.3857 | 1.3707 | 109233.66 | — |
| component_prefill_32 | ssm_node_memory | 30 | 0.7238 | 0.7778 | 0.9947 | 44211.47 | — |
| component_prefill_32 | ssm_grammar_retrieval | 30 | 0.7073 | 0.7485 | 0.7638 | 45242.41 | — |
| component_prefill_32 | complete | 30 | 0.7002 | 0.7307 | 0.7400 | 45700.18 | — |
| component_prefill_64 | baseline_head_on_captured_state | 30 | 0.0989 | 0.1226 | 0.1248 | 647412.88 | — |
| component_prefill_64 | p56_ssm | 30 | 0.2854 | 0.3139 | 0.3342 | 224260.03 | — |
| component_prefill_64 | ssm_node_memory | 30 | 0.7551 | 0.7981 | 0.8886 | 84760.91 | — |
| component_prefill_64 | ssm_grammar_retrieval | 30 | 0.7314 | 0.7614 | 0.7744 | 87501.56 | — |
| component_prefill_64 | complete | 30 | 0.7253 | 0.7713 | 0.8001 | 88243.91 | — |
| component_prefill_128 | baseline_head_on_captured_state | 30 | 0.1001 | 0.1203 | 0.1290 | 1278236.03 | 3 |
| component_prefill_128 | p56_ssm | 30 | 0.3102 | 0.3559 | 0.5053 | 412645.66 | 11 |
| component_prefill_128 | ssm_node_memory | 30 | 0.7832 | 0.8425 | 0.8731 | 163428.11 | 24 |
| component_prefill_128 | ssm_grammar_retrieval | 30 | 0.7673 | 0.8096 | 0.8523 | 166810.89 | 23 |
| component_prefill_128 | complete | 30 | 0.7599 | 0.8180 | 0.8279 | 168453.19 | 23 |
| component_prefill_256 | baseline_head_on_captured_state | 30 | 0.1008 | 0.1296 | 0.1602 | 2540615.11 | — |
| component_prefill_256 | p56_ssm | 30 | 0.3490 | 0.3685 | 0.3780 | 733503.34 | — |
| component_prefill_256 | ssm_node_memory | 30 | 0.8354 | 0.9069 | 2.1459 | 306438.56 | — |
| component_prefill_256 | ssm_grammar_retrieval | 30 | 0.8124 | 0.8652 | 0.8789 | 315122.11 | — |
| component_prefill_256 | complete | 30 | 0.8124 | 0.8516 | 0.8972 | 315101.55 | — |
| component_prefill_415 | baseline_head_on_captured_state | 30 | 0.1063 | 0.1565 | 0.3555 | 3903622.84 | — |
| component_prefill_415 | p56_ssm | 30 | 0.4146 | 0.4690 | 0.4904 | 1000879.09 | — |
| component_prefill_415 | ssm_node_memory | 30 | 0.9008 | 1.0531 | 1.1297 | 460681.14 | — |
| component_prefill_415 | ssm_grammar_retrieval | 30 | 0.8765 | 1.0497 | 1.1070 | 473466.48 | — |
| component_prefill_415 | complete | 30 | 0.8732 | 1.0487 | 1.7741 | 475281.63 | — |
| component_prefill_512 | baseline_head_on_captured_state | 30 | 0.1052 | 0.1233 | 0.1265 | 4869072.36 | 3 |
| component_prefill_512 | p56_ssm | 30 | 0.4338 | 0.4741 | 0.4840 | 1180319.10 | 11 |
| component_prefill_512 | ssm_node_memory | 30 | 0.9265 | 0.9958 | 1.0494 | 552613.20 | 24 |
| component_prefill_512 | ssm_grammar_retrieval | 30 | 0.9071 | 0.9463 | 0.9497 | 564451.05 | 23 |
| component_prefill_512 | complete | 30 | 0.9040 | 0.9562 | 1.2158 | 566371.99 | 23 |
| node_storage_0 | read | 30 | 0.1107 | 0.1293 | 0.1314 | — | 3 |
| node_storage_0 | write_with_copy | 30 | 0.0550 | 0.0633 | 0.0731 | — | 0 |
| node_storage_0 | snapshot | 30 | 0.0347 | 0.0386 | 0.0419 | — | 0 |
| node_storage_0 | restore | 30 | 0.0331 | 0.0366 | 0.0450 | — | 0 |
| node_storage_0 | fusion | 30 | 0.1478 | 0.1726 | 0.1766 | — | 7 |
| node_storage_8 | read | 30 | 0.1114 | 0.1273 | 0.1405 | — | — |
| node_storage_8 | write_with_copy | 30 | 0.0541 | 0.0657 | 0.0694 | — | — |
| node_storage_8 | snapshot | 30 | 0.0349 | 0.0437 | 0.0491 | — | — |
| node_storage_8 | restore | 30 | 0.0332 | 0.0439 | 0.0495 | — | — |
| node_storage_8 | fusion | 30 | 0.1511 | 0.1769 | 0.1932 | — | — |
| node_storage_16 | read | 30 | 0.1099 | 0.1274 | 0.1333 | — | — |
| node_storage_16 | write_with_copy | 30 | 0.0546 | 0.0614 | 0.0681 | — | — |
| node_storage_16 | snapshot | 30 | 0.0353 | 0.0448 | 0.0558 | — | — |
| node_storage_16 | restore | 30 | 0.0335 | 0.0508 | 0.0513 | — | — |
| node_storage_16 | fusion | 30 | 0.1458 | 0.1791 | 0.1824 | — | — |
| node_storage_20 | read | 30 | 0.1127 | 0.1422 | 0.1478 | — | 3 |
| node_storage_20 | write_with_copy | 30 | 0.0560 | 0.0688 | 0.0734 | — | 0 |
| node_storage_20 | snapshot | 30 | 0.0358 | 0.0395 | 0.0428 | — | 0 |
| node_storage_20 | restore | 30 | 0.0337 | 0.0369 | 0.0403 | — | 0 |
| node_storage_20 | fusion | 30 | 0.1516 | 0.1720 | 0.1850 | — | 7 |
| node_storage_32 | read | 30 | 0.1144 | 0.1409 | 0.1533 | — | — |
| node_storage_32 | write_with_copy | 30 | 0.0570 | 0.0683 | 0.0727 | — | — |
| node_storage_32 | snapshot | 30 | 0.0359 | 0.0511 | 0.0545 | — | — |
| node_storage_32 | restore | 30 | 0.0342 | 0.0463 | 0.0546 | — | — |
| node_storage_32 | fusion | 30 | 0.1531 | 0.1698 | 0.1941 | — | — |
| c2_transaction | snapshot | 30 | 0.4227 | 0.4507 | 0.4558 | — | 0 |
| c2_transaction | restore | 30 | 0.4097 | 0.4385 | 0.4469 | — | 0 |
| c2_transaction | branch_and_rollback | 30 | 5.8134 | 6.1887 | 7.3550 | — | 286 |
| component_decode_32 | original_lm_head_on_frozen_hidden | 30 | 0.0713 | 0.0967 | 0.1147 | 14027.02 | — |
| component_decode_32 | p56_ssm | 30 | 0.2047 | 0.2362 | 0.2489 | 4886.27 | — |
| component_decode_32 | ssm_node_write_no_retrieval | 30 | 0.3338 | 0.3545 | 0.3828 | 2995.57 | — |
| component_decode_32 | ssm_grammar_retrieval_on_preseeded_bank | 30 | 0.3699 | 0.4159 | 0.4263 | 2703.76 | — |
| component_decode_32 | complete_at_node | 30 | 0.3364 | 0.3749 | 0.3783 | 2972.66 | — |
| component_decode_32 | complete_at_u | 30 | 0.3757 | 0.4020 | 0.4461 | 2661.35 | — |
| component_decode_64 | original_lm_head_on_frozen_hidden | 30 | 0.0709 | 0.1049 | 0.1231 | 14107.36 | — |
| component_decode_64 | p56_ssm | 30 | 0.2087 | 0.2371 | 0.2531 | 4790.48 | — |
| component_decode_64 | ssm_node_write_no_retrieval | 30 | 0.3340 | 0.3758 | 0.3945 | 2994.39 | — |
| component_decode_64 | ssm_grammar_retrieval_on_preseeded_bank | 30 | 0.3766 | 0.4041 | 0.4148 | 2655.54 | — |
| component_decode_64 | complete_at_node | 30 | 0.3251 | 0.3526 | 0.4271 | 3075.61 | — |
| component_decode_64 | complete_at_u | 30 | 0.3793 | 0.4391 | 0.5057 | 2636.27 | — |
| component_decode_128 | original_lm_head_on_frozen_hidden | 30 | 0.0786 | 0.0982 | 0.1025 | 12726.53 | 2 |
| component_decode_128 | p56_ssm | 30 | 0.2271 | 0.2727 | 0.8281 | 4403.79 | 11 |
| component_decode_128 | ssm_node_write_no_retrieval | 30 | 0.3560 | 0.4225 | 0.4772 | 2808.83 | 17 |
| component_decode_128 | ssm_grammar_retrieval_on_preseeded_bank | 30 | 0.4028 | 0.4490 | 0.4604 | 2482.60 | 19 |
| component_decode_128 | complete_at_node | 30 | 0.3603 | 0.3901 | 0.4054 | 2775.39 | 17 |
| component_decode_128 | complete_at_u | 30 | 0.4001 | 0.4715 | 0.5008 | 2499.18 | 19 |
| component_decode_256 | original_lm_head_on_frozen_hidden | 30 | 0.0866 | 0.1095 | 0.1106 | 11544.48 | — |
| component_decode_256 | p56_ssm | 30 | 0.2560 | 0.3063 | 0.3099 | 3906.89 | — |
| component_decode_256 | ssm_node_write_no_retrieval | 30 | 0.3996 | 0.4549 | 0.4681 | 2502.32 | — |
| component_decode_256 | ssm_grammar_retrieval_on_preseeded_bank | 30 | 0.4609 | 0.5358 | 0.6139 | 2169.57 | — |
| component_decode_256 | complete_at_node | 30 | 0.4110 | 0.4496 | 0.5026 | 2432.85 | — |
| component_decode_256 | complete_at_u | 30 | 0.4569 | 0.4923 | 0.5513 | 2188.78 | — |
| component_decode_415 | original_lm_head_on_frozen_hidden | 30 | 0.0899 | 0.1202 | 0.1257 | 11122.98 | — |
| component_decode_415 | p56_ssm | 30 | 0.2629 | 0.3074 | 0.4138 | 3803.02 | — |
| component_decode_415 | ssm_node_write_no_retrieval | 30 | 0.4343 | 0.5421 | 0.7564 | 2302.77 | — |
| component_decode_415 | ssm_grammar_retrieval_on_preseeded_bank | 30 | 0.4729 | 0.5758 | 0.6664 | 2114.42 | — |
| component_decode_415 | complete_at_node | 30 | 0.4263 | 0.5323 | 1.1736 | 2345.76 | — |
| component_decode_415 | complete_at_u | 30 | 0.4823 | 0.5593 | 0.7522 | 2073.43 | — |
| component_decode_512 | original_lm_head_on_frozen_hidden | 30 | 0.0865 | 0.1097 | 0.1215 | 11563.77 | 2 |
| component_decode_512 | p56_ssm | 30 | 0.2597 | 0.2870 | 0.2901 | 3850.57 | 11 |
| component_decode_512 | ssm_node_write_no_retrieval | 30 | 0.4079 | 0.4280 | 0.4301 | 2451.56 | 17 |
| component_decode_512 | ssm_grammar_retrieval_on_preseeded_bank | 30 | 0.4601 | 0.4916 | 0.5763 | 2173.61 | 19 |
| component_decode_512 | complete_at_node | 30 | 0.4081 | 0.4474 | 0.4547 | 2450.39 | 17 |
| component_decode_512 | complete_at_u | 30 | 0.4456 | 0.4913 | 0.5149 | 2243.99 | 19 |
| real_node_declaration | cached_baseline | 30 | 4.7938 | 5.0336 | 5.2210 | 208.60 | 265 |
| real_node_declaration | ga_srm | 30 | 5.4339 | 6.4611 | 6.5049 | 184.03 | 284 |
| real_long_reference_u | cached_baseline | 30 | 4.6352 | 5.2476 | 6.4135 | 215.74 | 265 |
| real_long_reference_u | ga_srm | 30 | 5.2091 | 6.6136 | 7.3936 | 191.97 | 286 |

CUDA event span、每次原始值、预热和首次调用留存。Token/s 为单 CUDA 请求的模型与指定缓存流程，不含采样和重构。节点写的微基准包含克隆，使各轮写入状态一致。复合回滚时间覆盖解析、SSM 和双流 KV。没有根据未测批大小外推吞吐量。

[时延原始值](../benchmarks/steady_timings.jsonl) · [组件补齐](../benchmarks/supplemental/steady_timings.jsonl) · [开销门](../benchmarks/performance_gate.json)
