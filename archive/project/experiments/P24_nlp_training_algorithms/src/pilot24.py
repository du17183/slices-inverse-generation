"""Single-device seeded ICL-SC pilot on the frozen P17 joint M1."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time

import torch
from torch import nn

from common24 import HERE, digest, read, write
from model24 import PLAN, SEED, TASK, data, eos_id, groups, load_m1, optimizer
from training_objectives import Schedule, genuine_targets, objective, suffix_mask, token_loss


def environment(card):
    if not read(HERE/"data/cpu_test_result.json")["passed"]:
        raise RuntimeError("CPU gate failed")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(card):
        raise RuntimeError("GPU visibility mismatch")
    query = subprocess.check_output(["nvidia-smi", "-i", str(card),
        "--query-gpu=index,name,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
    index, name, uuid, used, busy = [v.strip() for v in query.strip().split(",")]
    apps = subprocess.check_output(["nvidia-smi", "-i", str(card),
        "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader,nounits"], text=True)
    if index != str(card) or name != "NVIDIA H20" or int(used) > 30 or int(busy) != 0 or apps.strip():
        raise RuntimeError(f"GPU must be idle | {query} | {apps}")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == name
    assert str(torch.cuda.get_device_properties(0).uuid).lower() == uuid.removeprefix("GPU-").lower()
    return {"index": card, "name": name, "uuid": uuid, "initial_used_mib": int(used),
            "initial_utilization": int(busy), "torch": torch.__version__}


def assert_exclusive(use):
    apps = subprocess.check_output(["nvidia-smi", "-i", str(use["index"]),
        "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True).split()
    if set(apps) - {str(os.getpid())}:
        raise RuntimeError(f"GPU resource conflict {apps}, current PID {os.getpid()}")


def schedule(length):
    rng = torch.Generator().manual_seed(PLAN["permutation_seed"])
    needed = PLAN["batch"] * PLAN["update_cap"]
    rows = torch.cat([torch.randperm(length, generator=rng) for _ in range(math.ceil(needed/length))])
    return rows[:needed].reshape(-1, PLAN["batch"])


def lr_at(step):
    spec = PLAN["optimizer"]
    if step <= spec["warmup"]:
        return spec["lr"] * step / spec["warmup"]
    ratio = (step - spec["warmup"] - 1) / (PLAN["update_cap"] - spec["warmup"] - 1)
    return spec["floor"]+(spec["lr"]-spec["floor"])*(.5+.5*math.cos(math.pi*ratio))


@torch.inference_mode()
def validation(model, batch, keys, eos):
    model.eval()
    rows = []
    for x, y, props, systems in zip(*(item.split(16) for item in batch)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, prop=props, sym=systems)[0]
        raw = token_loss(logits, y)
        valid = genuine_targets(y, eos)
        length = valid.sum(1)
        at = torch.arange(y.shape[1], device=y.device)
        masks = dict(full=valid, eos=at == (length-1)[:, None], long=valid & (length>=256)[:, None],
                     final_third=valid & (at >= ((length*2)//3)[:, None]),
                     final_two_thirds=valid & (at >= (length//3)[:, None]),
                     native=torch.ones_like(valid))
        predictions = logits.argmax(-1).eq(y)
        stats = torch.stack([length, *[m.sum(1) for m in masks.values()],
            *[(raw * m).sum(1) for m in masks.values()], *[(predictions & m).sum(1) for m in masks.values()]], dim=1).cpu().tolist()
        for row in stats:
            result = {"actual_tokens": int(row[0])}
            for j,key in enumerate(masks):
                result[key] = [float(row[1+len(masks)+j]), int(row[1+j]), int(row[1+2*len(masks)+j])]
            rows.append(result)
    for key,row in zip(keys,rows,strict=True):
        row["crystal_group"] = key
    model.train()
    values = {}
    for metric in masks:
        total, n, correct = map(sum, zip(*(r[metric] for r in rows)))
        values[metric] = dict(nll=total/n, ppl=math.exp(total/n), accuracy=correct/n, tokens=n)
    return values, rows


def save_weights(model, folder):
    destination = folder/"model.pt"
    if destination.exists():
        raise FileExistsError(destination)
    partial = destination.with_suffix(".partial")
    torch.save(model.state_dict(), partial)
    partial.rename(destination)
    return digest(destination)


def train_arm(arm, use, limit, indices, tr, val, keys, eos):
    folder = HERE/"runs"/str(SEED)/arm
    folder.mkdir(parents=True)
    assert_exclusive(use)
    model, provenance = load_m1(TASK, SEED)
    model = model.cuda()
    opt = optimizer(model)
    controller = Schedule(PLAN["icl_start_tenths"], PLAN["icl_stride_tenths"], PLAN["patience"])
    prng_seed = PLAN["dropout_seed"]
    torch.manual_seed(prng_seed)
    torch.cuda.manual_seed(prng_seed)
    model.train()
    validation_start, baseline_rows = validation(model,val,keys,eos)
    write(folder/"validation_000.json",{"groups":baseline_rows,"metrics":validation_start})
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    total = {"target_tokens": 0, "real_supervised_tokens": 0, "real_forward_tokens": 0,
             "forward_positions": 0, "sample_exposures": 0, "full_span_updates": 0}
    history = []
    gpu_train_seconds = 0.
    write(folder/"config.json",dict(arm=arm, plan=PLAN, gpu=use, limit_updates=limit, initial_weight=provenance))
    started = time.monotonic()
    with (folder/"train.jsonl").open("x", buffering=1) as log:
        for step,row in enumerate(indices[:limit],1):
            x,y,props,systems = (item[row] for item in tr)
            valid = genuine_targets(y,eos)
            tenths = controller.ratio if arm == "I2" else (PLAN["fixed_tenths"] if arm == "I1" else 0)
            active = torch.ones_like(valid) if arm=="M0" else suffix_mask(valid,tenths)
            lr = lr_at(step)
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            start_step = time.monotonic()
            with torch.autocast("cuda",dtype=torch.bfloat16):
                if arm == "M0":
                    loss = model(x,targets=y,prop=props,sym=systems)[1]
                else:
                    logits = model(x,prop=props,sym=systems)[0]
                    loss = objective(logits,y,active)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), PLAN["optimizer"]["clip"],error_if_nonfinite=True)
            opt.step()
            loss_v, norm_v = float(loss.detach()), float(norm)
            gpu_train_seconds += time.monotonic() - start_step
            total["target_tokens"] += int(active.sum())
            total["real_supervised_tokens"] += int((active & valid).sum())
            total["real_forward_tokens"] += int(valid.sum())
            total["forward_positions"] += y.numel()
            total["sample_exposures"] += len(y)
            total["full_span_updates"] += tenths == 0
            log.write(json.dumps(dict(step=step,lr=lr,loss=loss_v,gradient_norm=norm_v,prefix_tenths=tenths,
                train_s=gpu_train_seconds,**total),allow_nan=False)+"\n")
            if step % PLAN["check_interval"] == 0 or step == limit:
                assert_exclusive(use)
                metrics, rows = validation(model,val,keys,eos)
                event = controller.observe(metrics["full"]["nll"]) if arm=="I2" else "fixed"
                snapshot = dict(step=step, prefix_tenths=tenths, next_prefix_tenths=controller.ratio if arm=="I2" else tenths,
                    event=event, train_s=gpu_train_seconds, wall_s=time.monotonic()-started,
                    metrics=metrics, **total)
                history.append(snapshot)
                write(folder/f"validation_{step:03}.json", {"groups":rows, **snapshot})
                print(arm,step,tenths,metrics["full"]["nll"],metrics["long"]["nll"],event,flush=True)
                if event=="stopped":
                    break
    receipt = dict(arm=arm, steps=step, baseline=validation_start, history=history, train_s=gpu_train_seconds,
        validation_training_wall_s=time.monotonic()-started, peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(), gpu=use, weight_sha256=save_weights(model,folder),
        initial_weight=provenance, final=history[-1])
    write(folder/"training.json",receipt)
    return step


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--card", type=int, required=True)
    options = args.parse_args()
    begun = time.monotonic()
    use = environment(options.card)
    write(HERE/"data/training_gpu_preflight.json",use)
    tr,val = [tuple(x.cuda() for x in data(split)) for split in ("train","val")]
    keys,eos = groups("val"),eos_id()
    indices = schedule(len(tr[0]))
    write(HERE/"data/pilot_batch_order.json",indices.tolist())
    limit = PLAN["update_cap"]
    results = {}
    for arm in PLAN["arms"]:
        n = train_arm(arm,use,limit,indices.cuda(),tr,val,keys,eos)
        if arm == "I2":
            limit = n
        else:
            assert n == limit
        results[arm] = n
        torch.cuda.empty_cache()
    write(HERE/"data/training_gpu_receipt.json",dict(gpu=use,steps=results,seconds=time.monotonic()-begun))


if __name__ == "__main__":
    main()
