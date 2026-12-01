"""Export one causal snapshot per prefix used in the archived graph statistics."""
from io32 import DATA,G,P31,STOI,VOCAB,dump,member,read
from constraints import Grammar
from signature32 import capture


def main():
    targets=P31/"data/pool_manifest.json"
    requests=P31/"data/p30_request_index.json"
    for path in (targets,requests):
        member(P31,path)
    ids={s for p in read(targets) if p["decoder"]=="C2" for s in p["candidate_ids"]}
    g=Grammar(STOI)
    file=DATA/"prefix_graph_snapshots.json"
    assert not file.exists()
    results=[]
    for r in read(requests):
        if r["sample_id"] not in ids:
            continue
        words=[VOCAB[k] for k in r["token_ids"][:r["first_eos"]]]
        times={f"r{int(100*p):02d}":max(1,int(len(words)*p)) for p in G["relative_sections"]}
        times.update({f"t{j}":j for j in G["absolute_tokens"] if j<=len(words)})
        found=capture(g,words,set(times.values()))
        results.append(dict(sample_id=r["sample_id"],task=r["task"],train_seed=r["train_seed"],
           model_sha256=r["weight_sha"],snapshots={k:dict(found[t],visible_tokens=t) for k,t in times.items()}))
    assert len(results)==len(ids)==len({r["sample_id"] for r in results})
    dump(file,results)


if __name__=="__main__":
    main()
