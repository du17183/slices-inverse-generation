"""Conditional coverage for evaluation and rare discordance sensitivity."""
from collections import defaultdict
from scipy.stats import beta
from io110 import *

def main():
    for name in ("pilot","test"):
        table=read(D/name/"property_records.json")
        result=[]
        groups=defaultdict(list)
        for x in table:groups[x["decode"],"greedy" if x["sampling_seed"] is None else str(x["sampling_seed"]),x["view"]].append(x)
        for (mode,seed,arm),data in sorted(groups.items()):
            valid=[x for x in data if x["geometry"]["valid"]]
            n=len(valid)
            fv=[x for x in valid if x["property"]["eform"] is not None]
            gv=[x for x in valid if x["property"]["gap"] is not None and x["reference_gap"] is not None]
            gl=[x for x in valid if x["property"]["gap"] is not None]
            e=sum(abs(x["property"]["eform"]-x["condition"][0]["formation_energy_per_atom"])<=.35 for x in fv)
            g=sum(abs(x["property"]["gap"]-x["reference_gap"])<=.5 for x in gv)
            joint=sum(x["property"]["eform"] is not None and
                      abs(x["property"]["eform"]-x["condition"][0]["formation_energy_per_atom"])<=.35 and
                      abs(x["property"]["gap"]-x["reference_gap"])<=.5 for x in gv)
            cn=sum(x["geometry"]["relax_converged"] is True for x in data if "relax_converged" in x["geometry"])
            attempted=sum(x["geometry"].get("relax_ran") is True for x in data)
            result.append(dict(scope=name,decode=mode,seed=seed,view=arm,n=len(data),valid=n,
                     eform_hits=e,eform_predictions=len(fv),eform_hit_all=e/len(data),
                     eform_hit_valid=e/n if n else None,eform_hit_predicted=e/len(fv) if fv else None,eform_proxy_failed=n-len(fv),
                     gap_ref_available=sum(x["reference_gap"] is not None for x in data),gap_proxy_failed=n-len(gl),
                     gap_predictions_with_label=len(gv),gap_ref_hits=g,gap_hit_all=g/len(data),gap_hit_valid=g/n if n else None,
                     joint_ref_hits=joint,joint_hit_all=joint/len(data),joint_hit_valid=joint/n if n else None,
                     relax_attempted=attempted,relax_converged=cn,relax_rate_if_attempted=cn/attempted if attempted else None))
        emit(D/name/"conditional_denominators.csv",result)
    data=read(D/"test/final_analysis.json")
    rare=[]
    for x in data["primary"]:
        k=x["only_a"]+x["only_b"]
        n=x["n"]
        hi=float(beta.ppf(.975,k+1,n-k)) if k<n else 1.
        rare.append(dict(outcome=x["outcome"],observed_discordant=k,n=n,upper_95_discordance=hi,
                    RD_ci_conservative=[-hi,hi],warning="Upper bound on discordance bounds the absolute risk difference. Sensitivity only."))
    save(D/"test/discordance_sensitivity.json",rare)

if __name__=="__main__":main()
