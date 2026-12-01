"""Run only the frozen P16 blocks assigned to one physical GPU."""
import argparse
import json
import os
import time

import torch

import infer as p15
from constraints import State
from freeze import ROOT, P14, sha
from policies import allowed

PLAN = json.loads((ROOT / "configs/design.json").read_text())


@torch.inference_mode()
def decode(model, grammar, rows, rng, arm, trace=True):
    p15.set_seed(rng)
    x, props, sym = p15.inputs(rows, grammar)
    steps = model.get_block_size()
    states = [State(grammar) for _ in rows] if arm != "C0" else []
    receipts = [dict(changed_top_choice=0, eos_rejected_steps=[], dead_step=None, masked_steps=0,
                     raw_argmax_element_at_cap_steps=0) for _ in rows]
    for step in range(steps):
        logits = model(x, prop=props, sym=sym)[0][:, -1, :] / PLAN["t"]
        if states:
            mask = torch.zeros(logits.shape, dtype=torch.bool)
            tracked = []
            for i, (state, record) in enumerate(zip(states, receipts)):
                ended = state.phase == "ended"
                legal = {"<"} if record["dead_step"] is not None else allowed(state, steps-step, arm)
                if legal == set():
                    record["dead_step"] = step
                    legal = {"<"}
                if legal is None:
                    continue
                mask[i, :] = True
                mask[i, [grammar.stoi[word] for word in legal]] = False
                if not ended and record["dead_step"] is None:
                    tracked.append(i)
                    record["masked_steps"] += 1
                    if "<" not in legal:
                        record["eos_rejected_steps"].append(step)
            mask = mask.to(x.device)
            top = logits.argmax(dim=1)
            blocked = mask.gather(1, top[:, None]).flatten()
            if trace:
                for i, (word, change) in enumerate(zip(top.tolist(), blocked.tolist())):
                    if i not in tracked:
                        continue
                    record, state = receipts[i], states[i]
                    record["changed_top_choice"] += int(change)
                    record["raw_argmax_element_at_cap_steps"] += int(
                        state.phase == "atoms" and state.n >= len(grammar.indices) and
                        grammar.itos[word] in grammar.elements)
            logits = logits.masked_fill(mask, float("-inf"))
        prob = torch.softmax(p15.filtered(logits, PLAN["k"], PLAN["p"]), dim=-1)
        new = torch.multinomial(prob, 1)
        for state, idx in zip(states, new.flatten().tolist() if states else []):
            state.append(grammar.itos[idx])
        x = torch.cat((x, new), dim=1)
    ids = x[:, 1:].tolist()
    for words, record in zip(ids, receipts):
        state = State(grammar)
        for idx in words:
            state.append(grammar.itos[idx])
        record.update(final_phase=state.phase, n_nodes=state.n, covered=len(state.covered),
                      duplicates=state.duplicates, first_unaddressable_node=state.n > len(grammar.indices))
    return ids, receipts


def serialize(output, ids, records, block, arm, grammar, stats):
    path = output / f"{arm}.jsonl"
    temp = path.with_suffix(".partial")
    with temp.open("x") as log:
        for row, tokens, receipt in zip(block["requests"], ids, records, strict=True):
            sample_id = f"{block['task']}:{block['train_seed']}:{row['candidate_id']:03d}:{arm}"
            data = p15.readout(row, grammar.itos, tokens, arm, receipt, block["rng"])
            data.update(sample_id=sample_id, block=block["id"], task=block["task"], train_seed=block["train_seed"],
                        physical_gpu=block["gpu"], checkpoint_sha=stats["checkpoint_sha"])
            log.write(json.dumps(data, allow_nan=False) + "\n")
    temp.rename(path)


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--gpu", type=int, choices=(3, 4), required=True)
    options = arg.parse_args()
    gpu = options.gpu
    assert os.environ["CUDA_VISIBLE_DEVICES"] == str(gpu)
    assert torch.cuda.device_count() == 1
    assert torch.cuda.get_device_name(0) == "NVIDIA H20"
    assert str(torch.cuda.get_device_properties(0).uuid) == {
        3:"2039727b-863c-3e9b-1afd-e86dcf85faa3",4:"c88dde9b-2dd9-d071-2dd7-adb5376e6946"}[gpu]
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run = None
    entrance_checked = False
    for index, block in enumerate(PLAN["blocks"]):
        if block["gpu"] != gpu:
            continue
        if block["run"] != run:
            run = block["run"]
            if entrance_checked:
                del model
            model, grammar, _, provenance = p15.load_run(run)
        output = ROOT / "runs" / block["id"]
        output.mkdir()
        arms = PLAN["arms"][index % 6:] + PLAN["arms"][:index % 6]
        stats = dict(block=block["id"], gpu=gpu, torch=str(torch.__version__), order=arms,
                     checkpoint_sha=provenance["weight_sha256"], physical_forwards_per_arm=PLAN["horizon"],
                     seconds={}, peak_allocated_bytes={})
        for arm in arms:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            ids, records = decode(model, grammar, block["requests"], block["rng"], arm)
            torch.cuda.synchronize()
            stats["seconds"][arm] = time.monotonic() - start
            stats["peak_allocated_bytes"][arm] = torch.cuda.max_memory_allocated()
            if arm == "C0" and not entrance_checked:
                official, _ = p15.decode(model, grammar, block["requests"], block["rng"], PLAN, native=True)
                assert ids == official, "C0 differs from official MatterGPT.sample"
                print("NATIVE_EQUIVALENCE", block["id"], len(ids), flush=True)
                entrance_checked = True
            serialize(output, ids, records, block, arm, grammar, stats)
            print(block["id"], arm, round(stats["seconds"][arm], 4), flush=True)
        with (output / "timing.tmp").open("x") as f:
            json.dump(stats, f, indent=2)
        (output / "timing.tmp").rename(output / "timing.json")


if __name__ == "__main__":
    main()
