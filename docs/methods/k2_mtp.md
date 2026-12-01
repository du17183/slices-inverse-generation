# K2 Parallel Multi-Token Prediction

The historical K2 arm learns an auxiliary future-token prediction while keeping the original primary autoregressive head. See the [training objective source](../../archive/project/experiments/P93_pra_k2_synergy_validation/sources/mtp45.py) and [P114 archive](../../archive/project/experiments/P114_c2_k2_incremental_benefit/README.md). The final P115 default uses MLE.
