"""Pure CPU conformance for schedule balance, next-two labels and PRA address targets."""
import os
import torch
from core112 import *
from reva_train112 import chooser,ARM_VIEWS
from data45 import BOS,EOS,aux_targets
from models92 import full_state,tables,NODE_IDS
from equivalent_view_validator import TOKENS,GRAMMAR,C2
from mask30 import Prefix

def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    lock=read(M/"reva_lock.json")
    pool=read(P104/"data/P104_training_views_token_ids.json")
    train={r["group"]:r for r in read(lock["dataset"])}
    checked(P104/"data/P104_training_views_token_ids.json",lock["train_views_sha"])
    seen=read(D/"reva_seen_unseen.json")
    omit={g["heldout_hash"] for g in seen}
    count=Counter(); roles,ends,periods=tables()
    vocabulary={i:w for w,i in TOKENS.items()}
    labels=[]
    for group,options in list(pool.items())[:256]:
        r=train[group]
        choices={a:[chooser(a,11200,group,i,r["ids"],options) for i in range(2*len(options))] for a in ARM_VIEWS}
        assert all(v==r["ids"] for v in choices["A0"])
        assert len(set(map(tuple,choices["A1"])))==1
        assert all(choices[a]==[chooser(a,11200,group,i,r["ids"],options) for i in range(2*len(options))] for a in ARM_VIEWS)
        assert set(Counter(map(tuple,choices["A3"])).values())=={2}
        for selected in options:
            assert text_sha(bytes(selected).hex()) not in omit
            x=torch.tensor([selected[:-1]])
            y=torch.tensor([selected[1:]])
            y2=aux_targets(y,torch.zeros_like(y,dtype=torch.bool))[0]
            assert torch.equal(y2[0,:-1],torch.tensor(selected[2:])) and y2[0,-1]==-100
            a=full_state(x,roles,ends,periods)
            prefix=Prefix(GRAMMAR)
            for i,truth in enumerate(selected[1:]):
                phase=prefix.phase
                if phase in ("second","edge","atoms") and truth in NODE_IDS:
                    assert a["good"][0,i] and a["phase"][0,i]!=2 and ends[truth]<a["n"][0,i]
                    assert 0<=int(ends[truth])<prefix.n
                    count["declared_target_ids"]+=1
                    labels.append(dict(group=group,view_sha=text_sha(bytes(selected).hex()),position=i,
                           role="V" if phase=="second" else "U",target_token_id=truth,visible_nodes=prefix.n,
                           declaration_index=int(ends[truth])))
                assert truth in C2.allowed_ids(prefix,415-i)
                prefix.append(vocabulary[truth])
            count["views"]+=1
            count["t2_exact_labels"]+=len(selected)-2
        count["groups"]+=1
    emit(D/"REVA_pointer_labels_cpu.csv",labels)
    save(M/"REVA_schedule_CPU_gate.json",dict(status="PASS",counts=count,groups_tested=256))
    print(count,flush=True)
if __name__=="__main__":main()
