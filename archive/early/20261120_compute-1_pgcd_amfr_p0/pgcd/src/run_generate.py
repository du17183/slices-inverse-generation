"""Run fixed-version author weights only, keeping every raw token and failure."""
import argparse
import configparser
import csv
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(os.environ["ROOT"])
UP = Path(os.environ["UPSTREAM"]) / "MatterGPT/1_train_generate"
from constrained_decoder import sample
from prefix_graph_state import TokenGrammar

sys.path.insert(0, str(UP))
from model import MatterGPT, MatterGPTConfig, FlashCausalSelfAttention
from dataset import SliceDataset
from utils import set_seed

PROTOCOL = json.loads((ROOT/"pgcd/configs/protocol.json").read_text())


def sha(path):
    with open(path,"rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest() if sys.version_info >= (3,11) else digest(stream)


def digest(stream):
    h=hashlib.sha256()
    for block in iter(lambda:stream.read(8<<20),b""):
        h.update(block)
    return h.hexdigest()


def confirmed_assets(path):
    lock = json.loads(path.read_text())
    if (lock["author_release_verified"] is not True
        or lock["upstream_commit"] != "94ef8e079b69c37138159805e3c701b8df87a5d7"
        or not lock["publisher_url"].startswith("https://") or not lock["publisher_revision"]):
        raise RuntimeError("missing compatible author release provenance")
    paths = {k:Path(lock[k]["path"]) for k in ("weight","ini","vocabulary")}
    for key,p in paths.items():
        if sha(p) != lock[key]["sha256"]:
            raise RuntimeError(f"{key} SHA mismatch: {p}")
    reference = UP/"model"
    ini = configparser.ConfigParser()
    expected = configparser.ConfigParser()
    ini.read(paths["ini"])
    expected.read(reference/"eform_bandgap.ini")
    if (dict(ini["ModelParameters"]) != dict(expected["ModelParameters"]) or
        json.loads(paths["vocabulary"].read_text())["stoi"] !=
        json.loads((reference/"eform_bandgap_vocab.json").read_text())["stoi"]):
        raise RuntimeError("the checkpoint must match the frozen architecture, token indices and replay")
    return paths


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--author-lock",type=Path,required=True)
    cli.add_argument("--mode",choices=("smoke","formal"),required=True)
    cli.add_argument("--arm", type=int,choices=range(6),required=True)
    args=cli.parse_args()
    gate=json.loads((ROOT/"pgcd/results/prefix_gate.json").read_text())
    if not gate["gate"]:
        raise RuntimeError("prefix safety gate did not pass")
    paths = confirmed_assets(args.author_lock)
    ini=configparser.ConfigParser()
    ini.read(paths["ini"])
    params={k:int(v) for k,v in ini["ModelParameters"].items()}
    words=json.loads(paths["vocabulary"].read_text())["stoi"]
    if sorted(words.values())!=list(range(len(words))) or params["vocab_size"]!=len(words):
        raise RuntimeError("vocabulary is not a dense one-to-one map")
    if params["block_size"]!=415:
        raise RuntimeError("unexpected context")
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="3" or torch.cuda.device_count()!=1:
        raise RuntimeError("expected one logical device mapped to physical H20 GPU3")
    model=MatterGPT(MatterGPTConfig(**params))
    model.load_state_dict(torch.load(paths["weight"],map_location="cpu",weights_only=True),strict=True)
    model=model.to("cuda:0").eval()
    for layer in model.modules():
        if isinstance(layer,FlashCausalSelfAttention):
            layer.to(dtype=torch.bfloat16)
    ds=SliceDataset(None,[],list(words),params["block_size"])
    grammar=TokenGrammar(set(words))
    inverse={v:k for k,v in words.items()}
    with (UP.parent/"0_dataset/train_data.csv").open() as stream:
        crystal_types=[r["crystal_system"] for r in csv.DictReader(stream)]
    rng = random.Random()
    n = PROTOCOL["batch_size"]
    num_batches=50 if args.mode=="formal" else 1
    seeds=PROTOCOL["seeds"] if args.mode=="formal" else [1609210399]
    outfile=ROOT/"pgcd/candidates"/f"{args.mode}_B{args.arm}.jsonl"
    with outfile.open("x") as out:
        for seed in seeds:
            set_seed(seed)
            rng.seed(seed)
            for batch in range(num_batches):
                systems=rng.choices(crystal_types,k=n)
                targets=PROTOCOL["targets"][batch%len(PROTOCOL["targets"])]
                bos=torch.full((n,1),words[">"],device="cuda",dtype=torch.long)
                prop=torch.tensor(targets,dtype=torch.float32,device="cuda").repeat(n,1)
                sym=torch.stack([ds._encode_crystal_system(s) for s in systems]).to("cuda")
                torch.cuda.synchronize()
                start=time.perf_counter()
                state=torch.cuda.get_rng_state() if args.mode=="smoke" and args.arm==0 else None
                receipts, failures=sample(model,bos,prop,sym,words,grammar,level=args.arm,rank=gate["min_train_rank"],
                    connect=gate["train_connected_assumption"],steps=params["block_size"],
                    temperature=PROTOCOL["temperature"],top_k=PROTOCOL["top_k"],top_p=PROTOCOL["top_p"])
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-start
                if state is not None:
                    after=torch.cuda.get_rng_state()
                    torch.cuda.set_rng_state(state)
                    official=model.sample(bos,params["block_size"],PROTOCOL["temperature"],True,PROTOCOL["top_k"],
                                          PROTOCOL["top_p"],prop=prop,sym=sym).cpu().tolist()
                    assert official==[[entry["id"] for entry in row] for row in receipts]
                    assert torch.equal(after,torch.cuda.get_rng_state())
                for i,(packet,system,reason) in enumerate(zip(receipts,systems,failures,strict=True)):
                    raw=[inverse[p["id"]] for p in packet]
                    n_content=raw.index("<") if "<" in raw else len(raw)
                    row={"id":f"B{args.arm}-{seed}-{batch*n+i:04d}","arm":args.arm,"seed":seed,"batch":batch,
                         "condition":targets,"system":system,"status":"GENERATED" if reason is None else "MASK_DEAD_END",
                         "error":reason,"raw":" ".join(raw),"raw_token_count":len(raw),
                         "SLICES_to_first_pad":" ".join(raw[:n_content]),"content_token_count":n_content,
                         "post_first_pad_content":sum(w!="<" for w in raw[n_content:]),
                         "tokens":packet,"wall_s_per_request":elapsed/n}
                    out.write(json.dumps(row,allow_nan=False)+"\n")
                out.flush()
                print("B"+str(args.arm),seed,batch,elapsed,flush=True)


if __name__=="__main__":
    main()
