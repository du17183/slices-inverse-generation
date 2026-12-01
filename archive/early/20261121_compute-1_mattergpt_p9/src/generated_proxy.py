"""A descriptive check on previously scored MatterGPT endpoints."""
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from pymatgen.core import Structure
from scipy.stats import spearmanr

from data_audit import composition_features
from predictors import OUT, csv_output
from search import RANDOM_SEEDS, TOL


def main():
    led=pd.read_csv(OUT/"reconstruction/available_reconstruction_records.csv")
    legacy=led[led.cohort=="historical_legacy_1000"]
    models=joblib.load(OUT/"predictors/models.joblib")
    preds,summary,selected=[],[],[]
    for ti,(target,block) in enumerate(legacy.groupby(["target_eform","target_gap"])):
        features=[]
        for row in block.itertuples():
            d={"candidate_id":row.candidate_id,"target_eform":target[0],"target_gap":target[1]}
            if row.full_endpoint and np.isfinite([row.mlip_eform,row.alignn_gap]).all():
                try:
                    structure=Structure.from_file(row.stage3)
                    elements=structure.composition.get_el_amt_dict()
                    _,x=composition_features({"elements":elements,"n_atoms_CIF":len(structure)})
                    features.append(x)
                    preds.append({**d,"status":"PASS","mlip_eform":row.mlip_eform,"alignn_gap":row.alignn_gap})
                except (OSError, ValueError, TypeError) as e:
                    preds.append({**d,"status":"ERROR","reason":str(e)})
            else:
                preds.append({**d,"status":"NO_PAIRED_ENDPOINT"})
        rows=[r for r in preds[-len(block):] if r["status"]=="PASS"]
        ref=np.array([[r["mlip_eform"],r["alignn_gap"]] for r in rows])
        p=np.column_stack((models["eform_comp_ET"].predict(features),
                           np.maximum(0.,models["gap_comp_ET"].predict(features))))
        true_d=np.abs(ref-target)/TOL
        predicted_d=np.abs(p-target)/TOL
        for r,x in zip(rows,p,strict=True):
            r.update({"p9_eform":x[0],"p9_gap":x[1]})
        eligible=np.arange(len(rows))
        order=np.argsort(predicted_d.mean(axis=1),kind="stable")
        for method in ("composition_point","random"):
            ix=[(0,order[:16])] if method=="composition_point" else [
                (seed,np.random.default_rng(seed+100*ti).choice(eligible,16,replace=False)) for seed in RANDOM_SEEDS]
            summary.append({"target_eform":target[0],"target_gap":target[1],"method":method,"n_requested":len(block),
                            "n_proxy_eligible":len(rows),"forward_cost_incomplete":True,"actual_dft_labels":0,"k":16,
                            "spearman_energy_proxy":spearmanr(ref[:,0],p[:,0]).statistic,
                            "spearman_bandgap_proxy":spearmanr(ref[:,1],p[:,1]).statistic,
                            "spearman_target_distance_proxy":spearmanr(true_d.mean(axis=1),predicted_d.mean(axis=1)).statistic,
                            "pool_joint_proxy_hits":np.all(true_d<=1.,axis=1).sum(),
                            "selected_joint_proxy_hits":np.mean([np.all(true_d[z]<=1.,axis=1).sum() for _,z in ix]),
                            "selected_mean_joint_proxy_distance":np.mean([true_d[z].mean() for _,z in ix]),
                            "selected_mean_p9_predicted_distance":np.mean([predicted_d[z].mean() for _,z in ix])})
            selected.extend({"seed":seed,"method":method,"rank":i+1,**rows[j]} for seed,z in ix for i,j in enumerate(z))
    csv_output("reconstruction/generated_proxy_predictions.csv",preds)
    csv_output("reconstruction/generated_proxy_selection.csv",selected)
    csv_output("reconstruction/generated_proxy_agreement.csv",summary)
    print(Counter(r["status"] for r in preds))


if __name__=="__main__":
    main()
