"""Flake guard for worker import and the native P29 replay path."""
from route_A30 import Pipeline,choose_cpus
from io30 import HERE,P29,read


def main():
    pool=Pipeline(HERE/"runtime/spawn_smoke",2,2,choose_cpus(0,2))
    try:
        cases=[r for r in read(P29/"runs/42/eval/serialization/outcomes.json") if r["reasonable"]][:2]
        for j,r in enumerate(cases):
            row={k:r[k] for k in ("candidate_id","condition","target_system","rng_seed","slices",
                                 "decode_this","readout_status","first_eos","sample_id","dead_step")}
            pool.send(HERE/"runtime"/f"spawn_demo_{j}",row)
        result=pool.drain()
        assert len(result)==2 and all(r["reasonable"] for r in result)
    finally:
        pool.close()
    print("Spawned CPU workers PASS",len(result),pool.worker_pids,flush=True)

if __name__=="__main__":
    main()
