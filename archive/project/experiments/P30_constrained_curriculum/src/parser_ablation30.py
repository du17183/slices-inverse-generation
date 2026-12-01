"""Separate incremental update from the inherited full-prefix alternative."""
from statistics import median
import time

from constraints import Grammar,State
from io30 import HERE,P16,STOI,dump,jsonl


def main():
    vocab=Grammar(STOI)
    paths=sorted((P16/"runs").glob("*/C2.jsonl"))
    cases=[[vocab.itos[t] for t in jsonl(file)[0]["token_ids"][:128]] for file in paths]
    assert len(cases)==27
    out={}
    for mode in ("incremental","full_prefix_rebuild"):
        numbers=[]
        for repeat in range(3):
            started=time.perf_counter()
            evaluated=[]
            for tokens in cases:
                state=State(vocab)
                for i,w in enumerate(tokens):
                    if mode=="incremental":
                        state.append(w)
                    else:
                        state=State(vocab)
                        for prefix in tokens[:i+1]:
                            state.append(prefix)
                    evaluated.append((state.phase,state.n,len(state.covered),state.duplicates,state.ready(2)))
            numbers.append(time.perf_counter()-started)
            if mode=="incremental":
                baseline=evaluated
            else:
                assert evaluated==baseline
        out[mode]=dict(seconds=numbers,median_seconds=median(numbers),n_prefixes=len(evaluated))
    dump(HERE/"data/append_ablation.json",out)

if __name__=="__main__":
    main()
