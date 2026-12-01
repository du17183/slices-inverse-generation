"""Namespace P86's frozen generator readouts to the actual P87 cohort and case."""
def bind(engine,seed):
    parent=engine.batch
    def recorded(model,grammar,rows,phase,key,conf,mode):
        packet=parent(model,grammar,rows,phase,key,conf,mode)
        for r,q in zip(packet["records"],rows,strict=True):
            assert r["request_id"]==q["request_id"]
            scope=f"P87:{seed}:{phase}:{key}"
            r.update(sample_id=f"{scope}:{q['candidate_id']:04d}",block=f"{scope}:{q['batch_id']}",cohort_seed=seed)
        return packet
    engine.batch=recorded
