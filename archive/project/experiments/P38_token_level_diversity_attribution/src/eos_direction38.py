"""Descriptive, post-gate breakdown of stopping-vs-continuing interventions."""
from collections import defaultdict
import csv

import numpy as np
from core38 import DATA,EOS,dump


def main():
    groups=defaultdict(list)
    with (DATA/"counterfactual_pair_results.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            if row["category"]!="EOS":
                continue
            if int(row["reference_token"])==EOS:
                k="historical_stop_force_continue"
            elif int(row["alternative_token"])==EOS:
                k="historical_continue_force_stop"
            else:
                k="historical_continue_alternate_continue"
            groups[k].append(row)
    result={}
    for k,records in groups.items():
        within=defaultdict(list)
        for r in records:
            if r["excess"]:
                within[r["prefix_id"]].append(float(r["excess"]))
        result[k]=dict(prefixes=len({r["prefix_id"] for r in records}),paired_comparisons=len(records),
            alternative_not_reasonable=sum(r["alternative_reasonable"]=="False" for r in records),
            complete_prefixes=len(within),prefix_mean_excess=float(np.mean([np.mean(values) for values in within.values()])))
    dump(DATA/"eos_direction_exploratory.json",dict(scope="post-gate descriptive, groups can share prefixes",EOS=EOS,summary=result))


if __name__=="__main__":
    main()
