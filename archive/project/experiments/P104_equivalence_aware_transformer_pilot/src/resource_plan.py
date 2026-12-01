import math
from common104 import *

lease=load(M/"lease_smoke_0.json")
assert lease["status"]=="PASS" and lease["contexts_released"] and lease["seconds"]<=360
smokes=[load(D/"smoke"/x/"done.json") for x in ("MLE","REVA")]
rate=max(r["totals"]["update_wall_s"]/r["updates"] for r in smokes)
event_rate=max(r["totals"]["event_s"]/r["updates"] for r in smokes)
# Conservative shared-card allowance and per-arm fixed checkpoint/validation allowance.
estimate=1.5*rate*625+75
assert 4*estimate<2325 and 6*estimate<4680, (rate,estimate)
# Sampling billing includes test NLL and model loading; compare the 15/25 × P101 rate.
history=load(asset(101,"manifests/formal_resources.json"))
reference=max(q["seconds"] for q in history["leases"])
estimated_sampling_two_cards=1.5*sum(q["seconds"] for q in history["leases"])*1800/7500+90
assert estimated_sampling_two_cards<=1440
save(M/"P104_phase_resource_plan.json",dict(decision="PASS",updates_per_arm=625,smoke_seconds=lease["seconds"],
     conservative_train_gpu_seconds=6*estimate,conservative_max_card_train_s=4*estimate,
     conservative_sampling_gpu_seconds=estimated_sampling_two_cards,update_wall_s=rate,update_cuda_s=event_rate,
     seed_card_map={"10401":0,"10402":6,"10403":0},
     stage_limits_wall_each_worker_s=dict(training=2325,sampling=705),
     historical_reference_max_card_s=reference))
