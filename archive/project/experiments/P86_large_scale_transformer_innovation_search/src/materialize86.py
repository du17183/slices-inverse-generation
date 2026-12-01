"""Record terminal training states and reserve a single common evaluation scale."""
import math
from core86 import AUTH, METHODS, OUT, dump, read, sha

def main():
    from recovery86 import run as finish_memory_oom_cases
    finish_memory_oom_cases()
    lock=read(OUT/"configs/round1_execution_lock.json")
    lanes={}
    clocks={}
    for arm in METHODS:
        d=OUT/"training"/arm
        attempted=OUT/"candidates"/arm/"status.txt"
        engine=OUT/"manifests"/f"cpu_check_{arm}.json"
        card=AUTH["training_cards"][arm]
        bench=OUT/"manifests"/f"benchmark_gpu{card}_{arm}.json"
        if (d/"done.json").exists():
            a=read(d/"done.json")
            assert a["step"]+a.get("auxiliary_warmup_updates",0)==lock["max_updates"]
            assert read(d/"tokens.json")["totals"]["tokens"]==2_000_000
            assert read(engine)["status"]=="PASS" and read(bench)["arms"][arm]["status"]=="PASS"
            lanes[arm]=dict(status="TRAINED",snapshot_updates=a["step"],warmup=a.get("auxiliary_warmup_updates",0),
                clock60=(d/"clock.json").exists(),clock120=(d/"clock120.json").exists(),card=card)
            clocks[arm]=read(bench)["arms"][arm]["decode"]
        else:
            assert attempted.is_file(),arm
            lanes[arm]=dict(status="ENGINEERING BLOCKED" if "ENGINEERING BLOCKED" in attempted.read_text() else "BUDGET OR EXECUTION STOP",
                       card=card,reason=attempted.read_text().strip())
    assert all(lanes[q]["status"]=="TRAINED" for q in ("MLE","K2"))
    ok=[a for a,v in lanes.items() if v["status"]=="TRAINED"]
    hold=sum(x["wall_s"] for x in read(OUT/"logs/gpu_budget.json"))
    rate={key:max(4.5,1.45*max(clocks[a][mode]["wall_s"] for a in clocks))
          for key,mode in (("c0_batch_reserve_s","C0"),("c2_batch_reserve_s","C2"))}
    approx=lambda n,rate,ncase: ncase*(n/20*rate+16)
    primary=600+approx(lock["dev_n"],rate["c2_batch_reserve_s"],4*len(ok)+1)+approx(lock["test_n"],rate["c2_batch_reserve_s"],3*len(ok)+2)
    use120=lanes["MLE"]["clock120"] and hold+primary+approx(lock["test_n"],rate["c2_batch_reserve_s"],len(ok))+approx(lock["c0_n"],rate["c0_batch_reserve_s"],len(ok)+1)<AUTH["max_gpu_seconds"]-300
    c0=lock["c0_n"]
    estimate=hold+primary+approx(lock["test_n"],rate["c2_batch_reserve_s"],len(ok) if use120 else 0)+approx(c0,rate["c0_batch_reserve_s"],len(ok)+1)
    if estimate>AUTH["max_gpu_seconds"]:
        c0=0
        estimate=hold+primary
    if estimate>AUTH["max_gpu_seconds"] and hold+.65*primary>AUTH["max_gpu_seconds"]:
        raise TimeoutError("GPU remainder insufficient for expected minimum C2 panel; retain trained models")
    config=dict(lock,arms=ok,c0_n=c0,**rate,train_actual_s=hold,evaluation_projected_gpu_s=estimate,use_clock120=use120)
    dump(OUT/"configs/compute_lock.json",config)
    dump(OUT/"manifests/training_status.json",lanes)
    dep=[OUT/"configs/compute_lock.json",OUT/"manifests/training_status.json",
         *(OUT/"manifests"/f"{k}_source_requests.json" for k in ("dev","test","benchmark")),
         OUT/"reports/P86_round1_protocol.md"]
    path=OUT/"manifests/compute_freeze.sha256"
    path.write_text("".join(f"{sha(p)}  {p.relative_to(OUT)}\n" for p in dep))
    print(config,flush=True)

if __name__=="__main__":
    main()
