"""Train unchanged upstream network and objective on the grouped clean split on the authorized card."""
import argparse
import configparser
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import torch


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",type=Path,required=True)
    ap.add_argument("--split",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--threads",type=int,default=24)
    ap.add_argument("--dtype",choices=("float32","bfloat16"),default="bfloat16")
    ap.add_argument("--seed",type=int,required=True)
    a=ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="GPU-REDACTED" or torch.cuda.device_count()!=1:
        raise ValueError("isolated authorized GPU entrypoint required")
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    sys.path.insert(0,str(a.source.resolve()))
    import model
    from dataset import SliceDataset
    from trainer_fixed_budget import Trainer,TrainerConfig
    from utils import set_seed

    class CPUTrainer(Trainer):
        def run_epoch(self, split, epoch):
            # CUDA AMP remains disabled in the original entrypoint. On Sapphire Rapids,
            # outer CPU autocast provides BF16 eligible ops with FP32 master state.
            answer=super().run_epoch(split,epoch)
            if not math.isfinite(answer):
                raise FloatingPointError(f"{split} nonfinite")
            return answer

    split=a.split.resolve()
    out=a.out.resolve()
    manifest=json.loads((split/"split_manifest_v2.json").read_text())
    vocab=manifest["vocab"]
    n=manifest["block_size"]
    config={"vocab_size":len(vocab),"block_size":n,"num_props":2,"n_layer":8,"n_head":8,"n_embd":512,"sym_dim":7}

    def data(name):
        with (split/f"{name}.csv").open() as f:
            rows=list(csv.DictReader(f))
        return SliceDataset(None,[r["SLICES"] for r in rows],vocab,n,
                            [[float(r["formation_energy_per_atom"]),float(r["band_gap"])] for r in rows],
                            [r["crystal_system"] for r in rows])

    train,val=data("train"),data("val")
    out.mkdir(parents=True)
    os.chdir(out)
    set_seed(a.seed)
    network=model.MatterGPT(model.MatterGPTConfig(**config))
    conf=TrainerConfig(max_epochs=20,batch_size=36,learning_rate=3.3e-4,lr_decay=True,
                       warmup_tokens=.1*len(train)*n,final_tokens=20*len(train)*n,
                       num_workers=0,ckpt_path="./clean.pt",block_size=n,generate=False)
    parser=configparser.ConfigParser()
    parser["ModelParameters"]={k:str(v) for k,v in config.items()}
    with open("clean.ini","x") as f:
        parser.write(f)
    with open("clean_vocab.json","x") as f:
        json.dump({"stoi":train.stoi,"itos":train.itos},f)
    with open("execution.json","x") as f:
        json.dump({"PID":os.getpid(),"dt":"native CUDA fp16 AMP","threads":a.threads,"seed":a.seed,
                   "max_epochs":20,"batch":36,"lr":3.3e-4,"train":len(train),"validation":len(val),
                   "model_parameters":sum(p.numel() for p in network.parameters())},f)
    runner=CPUTrainer(network,train,val,conf,train.stoi,train.itos)
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    runner.train()
    assert len(runner.val_losses)==20
    elapsed=time.monotonic()-start
    network.load_state_dict(torch.load("clean.pt",map_location="cpu",weights_only=True),strict=True)
    runner.val_dataset=data("test")
    test=runner.run_epoch("val",0)
    with open("summary.json","x") as f:
        json.dump(dict(train_wall_seconds=elapsed,test_CE=test,best_val_CE=runner.best_val_loss,
                       epochs=len(runner.val_losses),train_CE=runner.train_losses,
                       val_CE=runner.val_losses,test_n=len(runner.val_dataset),
                       device=torch.cuda.get_device_name(0),training_seed=a.seed,
                       gpu_peak_allocated=torch.cuda.max_memory_allocated(),gpu_peak_reserved=torch.cuda.max_memory_reserved(),peak_threads=a.threads),f,indent=2)


if __name__=="__main__":
    main()
