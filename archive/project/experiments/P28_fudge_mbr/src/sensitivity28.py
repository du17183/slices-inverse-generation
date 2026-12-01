"""Report fixed structural-utility ablations without any new selection gate."""
import numpy as np
from io28 import HERE,MODES,PLAN,read,rows,csv_out
from mbr28 import mbr_expected,dmbr_greedy,dmbr_improve,evaluate_set

def main():
    all_rows=read(HERE/"data/mbr_pool_enriched.json")
    results=[]
    for d in MODES:
        p=[r for r in all_rows if r["arm"]==d and r["valid"]]
        sim=np.load(HERE/"data"/f"{d}_similarity.npy",allow_pickle=False)
        n=len(sim)
        assert n==len(p)
        expected=mbr_expected(sim,np.full(n,1/n))
        geom=np.array([1-.15*np.log1p(r["lattice_condition"])+.1*bool(r["relax_converged"]) for r in p])
        beta=PLAN["mbr_quality_similarity_weight"]
        penalty=PLAN["mbr_structure_diversity_penalty"]
        for k in (5,10):
            for tag,q,pen in [
                ("full",geom+beta*expected,penalty),
                ("drop_pair_penalty",geom+beta*expected,0.),
                ("drop_mbr_reference",geom,penalty),
                ("drop_geom_quality",beta*expected,penalty),
            ]:
                valid=range(n)
                chosen=dmbr_improve(dmbr_greedy(valid,q,sim,k,pen),valid,q,sim,pen)
                results.append(dict(decoder=d,k=k,ablation=tag,**evaluate_set(chosen,p,sim)))
    csv_out(HERE/"data/mbr_structure_weight_sensitivity.csv",results)

if __name__=="__main__":
    main()
