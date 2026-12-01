"""Load the audited P107 FP32 checkpoint without touching historical outputs."""
from pathlib import Path
import torch
from common108 import EXP, HERE, read, sha, stage
from b2_scheduler_adapter import validate_engine_sources

def load_frozen_inputs(config_path=HERE/"inference/scheduler_config.json"):
    validate_engine_sources()
    from inference.scheduler_interface import SchedulerConfig
    from arch46 import Replica
    from benchmark import p16
    cfg=read(config_path)
    service_config=SchedulerConfig(**cfg["service"])
    supplied=cfg["files"]
    historical=read(stage(107)/"manifests/execution_plan.json")["model"]
    expected=dict(checkpoint=Path(historical["path"]), vocabulary=stage(100)/"manifests/vocabulary.json",
                  c2=EXP/"P30_constrained_curriculum/src/mask30.py",training=stage(104)/"manifests/training_contract.json")
    checks=dict(checkpoint=service_config.checkpoint_sha256,vocabulary=service_config.vocabulary_sha256,
                c2=service_config.c2_source_sha256,training=cfg["training_contract_sha256"])
    if set(supplied)!=set(expected) or any((HERE/supplied[k]).resolve()!=p.resolve() for k,p in expected.items()):
        raise ValueError("Config points outside its frozen file identities")
    if checks["checkpoint"]!=historical["sha256"] or any(sha(p)!=checks[k] for k,p in expected.items()):
        raise ValueError("Checkpoint, vocabulary, C2, or training source bytes differ")
    if cfg["frozen_policy"]!=dict(width=20,window=415,temperature=.9,top_k=50,top_p=.9):
        raise ValueError("Frozen sampling/scheduling budget mismatch")
    row=torch.load(expected["checkpoint"],weights_only=True,map_location="cpu")
    source=read(expected["training"])["source"]["sha"]
    if (row["seed"],row["arm"],row["source_sha256"],row["step"])!=(10401,"MLE",source,historical["step"]):
        raise ValueError("Internal trained checkpoint identity mismatch")
    model=Replica("M1",42)
    model.load_state_dict(row["model"],strict=True)
    model=model.base.eval()
    if any(p.dtype!=torch.float32 for p in model.parameters()):
        raise ValueError("Expected FP32 checkpoint")
    grammar=p16.p15.Grammar(read(expected["vocabulary"]))
    if len(grammar.stoi)!=183:
        raise ValueError("Expected the frozen 183-entry vocabulary")
    return model,grammar,service_config
