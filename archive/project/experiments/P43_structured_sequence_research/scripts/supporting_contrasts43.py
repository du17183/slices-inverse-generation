"""Derive supportive, non-gating contrasts from already scored rows."""
from collections import defaultdict
from common43 import M,csvrows,grouped_sample,np,write


def main():
    groups=defaultdict(list)
    for row in csvrows(M/"denoise_probe_rows.csv"):
        groups[row["split"],row["group"],row["train_mask"]].append(row)
    answers={}
    for cohort in ("B_external_validation","A_val"):
        identities=sorted({g for s,g,a in groups if s==cohort})
        summary={}
        for arm in ("D1","D3","D5"):
            ave=[]
            for g in identities:
                rows=groups[cohort,g,arm]
                assert len(rows)==5
                nll=np.mean([float(row["token_nll"]) for row in rows])
                exact=sum(int(row["edges_exact"]) for row in rows)/sum(int(row["complete_edge_slots"]) for row in rows)
                ave.append((nll,exact))
            summary[arm]=np.asarray(ave)
        answers[cohort]={}
        for cand,ctl in (("D3","D1"),("D5","D1"),("D5","D3")):
            d=summary[cand]-summary[ctl]
            answers[cohort][f"{cand}-{ctl}"]={"nll":grouped_sample(d[:,0]),"edge_exact":grouped_sample(d[:,1])}
    write(M/"denoise_supporting_contrasts.json",answers)
    print(answers["B_external_validation"])


if __name__=="__main__":
    main()
