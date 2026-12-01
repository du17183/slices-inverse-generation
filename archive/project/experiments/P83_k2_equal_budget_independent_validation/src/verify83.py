"""Check delivered IDs, denominators, snapshot and resource identities."""
import csv
import math

from core83 import AUTH, BOOT, OUT, PHASES, SEEDS, case_name, manifest, read, roster

def main():
    conf = read(OUT/"configs/compute_lock.json")
    with (OUT/"reports/P83_experiment_summary.csv").open() as f:
        table = list(csv.DictReader(f))
    leases = read(OUT/"logs/gpu_budget.json")
    auth = AUTH["cards"]
    assert all(q["host"]==AUTH["host"] and auth[str(q["card"])]==q["uuid"] and q["status"]==0 for q in leases)
    held = sum(q["wall_s"] for q in leases)
    assert held <= AUTH["max_gpu_seconds"]
    total = 0
    for phase in conf["phases"]:
        root=OUT/phase
        panel=roster(phase)
        n=len(panel)
        cases=manifest(phase)
        receipt=read(root/"reconstruction/formal_receipt.json")
        score=read(root/"evaluators/receipt_83.json")
        compare=read(root/"analysis/paired_results.json")
        assert receipt["n"]==receipt["total"]==score["count"]==len(cases)*n
        assert score["weights_sha"]=="8cac6193945de611ad9dbfb71b9ebb28a3bdadfd06b9cc409fb34a9c2801e3a6"
        for seed in SEEDS:
            for method in ("MLE","K2"):
                key=case_name(method,seed)
                row,=(r for r in table if r["budget"]==phase and r["case"]==key)
                assert int(row["requests"])==n and int(row["seed"])==seed
                for index, request in enumerate(panel):
                    rec=read(root/"reconstruction/results"/key/f"{index:04d}.json")
                    ali=read(root/"evaluators/alignn"/key/f"{index:04d}.json")
                    assert rec["sample_id"]==ali["sample_id"]==f"P83:{phase}:{key}:{index:04d}"
                    assert ali["weights_sha"]==score["weights_sha"]
                total+=n
        a=compare["ALIGNN"]["joint"]
        assert len(a["per_seed"])==3 and [u["seed"] for u in a["per_seed"]]==list(SEEDS)
        assert math.isclose(a["delta_pp"],sum(u["delta"] for u in a["per_seed"])/3,abs_tol=1e-10)
    assert total==sum(int(q["requests"]) for q in table)
    assert not read(OUT/"manifests/resource_release.json")["ours_remaining"]
    print(f"PASS {total} reconstructed and scored records, exact arm/seed counts, release verified, {held/3600:.5f} GPU h")
if __name__=="__main__":
    main()
