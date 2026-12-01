"""Call the fixed official MatterGPT sampler and retain every raw endpoint."""
import argparse
import configparser
import csv
import json
from pathlib import Path
import sys
import time

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "upstream/MatterGPT/1_train_generate"))
from model import MatterGPT, MatterGPTConfig
from dataset import SliceDataset
from utils import set_seed

SYSTEMS = ("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")
TARGETS = ((-2.,1.),(-1.,2.),(-2.,2.),(-1.,3.),(-1.,0.))
SEED_START = 1609200000
SETTINGS = {"temperature":.9, "top_k":50, "top_p":.9, "do_sample":True}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    w=args.checkpoint
    c=configparser.ConfigParser()
    assert c.read(w.with_suffix(".ini"))
    params={k:int(v) for k,v in c["ModelParameters"].items()}
    vocab=json.loads(w.with_name(w.stem+"_vocab.json").read_text())["stoi"]
    inv={i:t for t,i in vocab.items()}
    model=MatterGPT(MatterGPTConfig(**params))
    model.load_state_dict(torch.load(w,map_location="cpu",weights_only=True),strict=True)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    model.to("cuda").eval()
    s=SliceDataset(None,[],list(vocab),params["block_size"])
    batch_size=8 if args.smoke else 20
    plan=[(TARGETS[0],batch_size)] if args.smoke else [(target,200) for target in TARGETS]
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    receipts=out/"generation_batches.jsonl"
    retained=out/"generated_candidates.jsonl"
    rows=[]
    batch=0
    logits=[]
    def capture(_module,_inputs,output):
        logits.append(torch.log_softmax(output[0][:,-1,:].float(),dim=-1))
    hook=model.register_forward_hook(capture)
    started=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with retained.open("x",encoding="utf-8") as raw, receipts.open("x",encoding="utf-8") as log:
        for condition,n in plan:
            for lo in range(0,n,batch_size):
                systems=[SYSTEMS[(lo+i)%len(SYSTEMS)] for i in range(batch_size)]
                seed=SEED_START+(5000 if args.smoke else 0)+batch
                set_seed(seed)
                x=torch.full((batch_size,1),vocab[">"],device="cuda",dtype=torch.long)
                prop=torch.tensor(condition,dtype=torch.float32,device="cuda").repeat(batch_size,1)
                sym=torch.stack([s._encode_crystal_system(t) for t in systems]).to("cuda")
                logits.clear()
                torch.cuda.synchronize()
                t=time.monotonic()
                with torch.inference_mode():
                    sampled=model.sample(x,params["block_size"],prop=prop,sym=sym,**SETTINGS)
                    assert len(logits)==params["block_size"]
                    likelihood=torch.stack(logits,dim=1).gather(-1,sampled.unsqueeze(-1)).squeeze(-1)
                tok=sampled.cpu().tolist()
                lp=likelihood.cpu().tolist()
                elapsed=time.monotonic()-t
                for i,(seq,values,crystal_system) in enumerate(zip(tok,lp,systems,strict=True)):
                    words=[inv[x] for x in seq]
                    stop=words.index("<") if "<" in words else len(words)
                    maintext=" ".join(x for x in words if x!="<").strip()
                    nlp=values[:stop]
                    row={"candidate_id":f"{'smoke' if args.smoke else 'SP'}-{len(rows):04d}",
                         "target_eform":condition[0],"target_bandgap":condition[1],
                         "crystal_system":crystal_system,"seed":seed,"batch_index":batch,
                         "index_in_batch":i, "temperature":SETTINGS["temperature"],
                         "top_k":SETTINGS["top_k"],"top_p":SETTINGS["top_p"],
                         "n_sampled_tokens":len(seq),"n_content_tokens":len(maintext.split()),
                         "first_pad_index":stop if stop!=len(seq) else None,
                         "batch_wall_seconds":elapsed,"wall_seconds_per_requested":elapsed/batch_size,
                         "raw_mean_logprob_pre_filter":sum(nlp)/len(nlp) if nlp else None,
                         "SLICES":maintext, "SLICES_to_first_pad":" ".join(words[:stop]),"token_ids":seq}
                    raw.write(json.dumps(row,allow_nan=False)+"\n")
                    rows.append(row)
                raw.flush()
                log.write(json.dumps({"batch":batch,"seed":seed,"n":batch_size,"seconds":elapsed})+"\n")
                log.flush()
                print(f"batch={batch} cumulative={len(rows)} seconds={elapsed:.3f}",flush=True)
                batch+=1
    hook.remove()
    assert len(rows)==(8 if args.smoke else 1000)
    with (out/"generated_candidates.json").open("x") as f:
        json.dump(rows,f,ensure_ascii=False,allow_nan=False)
    with (out/"generated_candidates.csv").open("x",newline="") as f:
        wr=csv.DictWriter(f,list(rows[0]))
        wr.writeheader()
        for row in rows:
            wr.writerow({**row,"token_ids":json.dumps(row["token_ids"])})
    (out/"generation_runtime.json").write_text(json.dumps({
        "device":torch.cuda.get_device_name(),"cuda":torch.version.cuda,
        "torch":torch.__version__,"candidates":len(rows),"elapsed_seconds":time.monotonic()-started,
        "memory_allocated_peak":torch.cuda.max_memory_allocated(),"memory_reserved_peak":torch.cuda.max_memory_reserved(),
        "sample_configs":SETTINGS,"checkpoint":str(w),"parameters":params},indent=2)+"\n")


if __name__=="__main__":
    main()
