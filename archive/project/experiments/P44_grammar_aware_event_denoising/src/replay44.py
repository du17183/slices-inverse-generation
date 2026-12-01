"""Run the P43 CPU probe under P44 without writing its sealed run."""
from data44 import D,P43,data,dump
from denoise_probe43 import chunks,fit,evaluate,summarize


def main():
    original=data(P43/"manifests/denoise_probe.json")
    models=fit(set(data(P43/"manifests/probe_train_ids.json")))
    scores={}
    for split in ("B_external_validation","A_val"):
        rows=evaluate(chunks(split),models,split)
        groups=sorted({r["group"] for r in rows})
        got=summarize(rows,groups)
        assert got==original["data"][split],split
        scores[split]=got["relative_to_D2"]
    dump(D/"p43_cpu_replay.json",dict(status="BITWISE_SUMMARY_MATCH",result=scores))
    print("P43 complete CPU replay matched from independently rebuilt count models",flush=True)

if __name__=="__main__":
    main()
