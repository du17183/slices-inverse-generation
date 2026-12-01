"""Reuse audited crystal groups and official 183-token IDs without mutating them."""
import csv
import gzip
import json

import numpy as np

from common60 import EXP, HERE, sha, dump, load
from event43 import BOS, EOS, G, VOCAB, read_events, serialized

PAD,MASK=183,184
WIDTH=416
SPLITS=("B_external_train","B_external_validation","A_train","A_val")
EXPECTED=(21680,1141,1847,238)
MANIFEST=EXP/"P27_pretrain_transfer/data_manifest"
P43=EXP/"P43_structured_sequence_research"


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def audit():
    assert set(G.stoi.values())==set(range(PAD)) and PAD!=MASK
    p27=json.loads((MANIFEST/"data_lock.json").read_text())
    p43=json.loads((P43/"manifests/source_manifest.json").read_text())
    meta={}
    keys={}
    heldout=[]
    for name in (*SPLITS,"A_test","B_overlap_A_train"):
        path=MANIFEST/f"{name}.csv"
        assert sha(path)==p27["manifest_sha256"][path.name],path
        if name!="A_test":
            assert sha(path)==p43[str(path.relative_to(EXP.parent))],path
        keys[name]=read_csv(path)
        meta[str(path)]=sha(path)
    assert set(r["Group_ID"] for r in keys["B_overlap_A_train"])==set(r["Group_ID"] for r in keys["A_train"])
    batches={}
    used_groups=set()
    used_materials=set()
    used_cifs=set()
    used_seqs=set()
    for name,n in zip(SPLITS,EXPECTED,strict=True):
        rows=keys[name]
        assert len(rows)==n
        groups,materials,cifs,seqs=({r[k] for r in rows} for k in ("Group_ID","Material_ID","CIF_SHA256","SLICES"))
        assert all(len(old&new)==0 for old,new in zip((used_groups,used_materials,used_cifs,used_seqs),(groups,materials,cifs,seqs)))
        for old,new in zip((used_groups,used_materials,used_cifs,used_seqs),(groups,materials,cifs,seqs)):
            old.update(new)
        data=np.full((n,WIDTH),PAD,dtype=np.int16)
        cond=np.full(n,np.nan,dtype=np.float32)
        event_widths=set()
        checked=0
        old_events=P43/"processed/event_sequences"/f"{name}.jsonl.gz"
        manifest={s.split(maxsplit=1)[1].removeprefix("./"):s.split(maxsplit=1)[0] for s in (P43/"SHA256SUMS").read_text().splitlines()}
        assert sha(old_events)==manifest[str(old_events.relative_to(P43))]
        meta[str(old_events)]=sha(old_events)
        with (HERE/"manifests"/f"{name}.jsonl.gz").open("xb") as raw:
            with gzip.GzipFile(fileobj=raw,mode="wb",mtime=0) as receipt, gzip.open(old_events,"rt") as frozen:
                for i,(row,entry) in enumerate(zip(rows,frozen,strict=True)):
                    as_read=json.loads(entry)
                    ids=[BOS,*[G.stoi[w] for w in row["SLICES"].split()],EOS]
                    assert len(ids)<=WIDTH and as_read["group"]==row["Group_ID"] and as_read["ids"]==ids
                    events=as_read["events"]
                    assert serialized(events)==ids
                    if i%101==0:
                        assert read_events(ids,audit=True)==events
                        checked+=1
                    data[i,:len(ids)]=ids
                    if "Energy" in row:
                        cond[i]=float(row["Energy"])
                    event_widths.update(e[3]-e[2] for e in events if e[1]=="EDGE")
                    receipt.write((json.dumps(dict(group=row["Group_ID"],material=row["Material_ID"],
                       cif_sha256=row["CIF_SHA256"],length=len(ids),
                       sequence_sha256=__import__("hashlib").sha256(bytes(ids)).hexdigest()))+"\n").encode())
        np.savez_compressed(HERE/"manifests"/f"{name}.npz",ids=data,condition=cond)
        batches[name]=dict(rows=n,real_tokens=int((data!=PAD).sum()),max_length=int((data!=PAD).sum(1).max()),
                           edge_widths=sorted(event_widths),full_parser_replay=checked)
    for row in keys["A_test"]:
        assert row["Group_ID"] not in used_groups and row["Material_ID"] not in used_materials
        assert row["CIF_SHA256"] not in used_cifs and row["SLICES"] not in used_seqs
        heldout.append(row["Group_ID"])
    tokenizer=EXP/"baseline_eform_seed42/vocab.json"
    meta[str(tokenizer)]=sha(tokenizer)
    dump("manifests/source_identity.json",meta)
    dump("manifests/data_receipt.json",dict(splits=batches,unlabelled_total=24668,unlabelled_used=21680,
         holdout_id_audit=len(heldout),test_training_rows=0,pretrain_corpus_overlap_A_train=1847,
         novel_pool_size=23527,original_tokenizer_sha256=sha(tokenizer),bos=BOS,eos=EOS,pad=PAD,mask=MASK))
    dump("manifests/vocab_extended.json",dict(stoi={**G.stoi,"[P60_PAD]":PAD,"[P60_MASK]":MASK}))
    print(batches,flush=True)


def arrays(split):
    with np.load(HERE/"manifests"/f"{split}.npz",allow_pickle=False) as f:
        return f["ids"],f["condition"]


if __name__=="__main__":
    audit()
