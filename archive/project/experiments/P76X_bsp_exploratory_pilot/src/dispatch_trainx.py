"""Run one existing, now explicitly assigned formal arm without rewriting shared manifests."""
import json
import sys

import trainx as tx

arm=sys.argv[1]
if arm not in tx.ARMS:
    raise ValueError(arm)
tx.budget()
tx.bind()
input_data=tx.inputs()
original=json.loads((tx.OUT/"manifests/train_data_identity.json").read_text())
assert original["train_groups"]==[x["group"] for x in input_data[0]]
assert original["val_groups"]==[x["group"] for x in input_data[1]]
assert original["schedule_sha"]==tx.sha(tx.SCHEDULE)
tx.formal(arm,*input_data[:5],json.loads((tx.OUT/"configs/execution_lock.json").read_text()))
