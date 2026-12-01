"""Paired 415-token inference on each of the three frozen checkpoints."""
import json
from pathlib import Path

import torch

from sample_p16 import TARGETS, conditions, load, parity, rollout

ROOT = Path(__file__).resolve().parents[1]
P16 = ROOT.parent / "p16_20261120"


def run():
    torch.set_num_threads(1)
    for train_seed in (43, 44, 45):
        ckpt = P16 / f"results/p16/C_train/seed_{train_seed}/clean.pt"
        out = ROOT / f"results/p17/A_samples/seed_{train_seed}"
        out.mkdir(parents=True)
        model, vocab, encoder = load(ckpt)
        inverse = {i: t for t, i in vocab.items()}
        use_cache, checks = parity(model, vocab, encoder)
        if not use_cache:
            raise RuntimeError(f"Frozen causal cache qualification failed for {train_seed}")
        (out / "parity.json").write_text(json.dumps(checks, indent=2))
        with (out / "sample_progress.jsonl").open("x", buffering=1) as file:
            for group in range(10):
                target = TARGETS[group // 2]
                labels, props, syms = conditions(encoder, target, 50, group)
                seed = 1609710000 + 100 * (train_seed - 43) + group
                for arm in ("Base", "Reserve"):
                    ids, status, calls, elapsed = rollout(model, vocab, props, syms, seed, arm, 415, use_cache)
                    for i, (tokens, state) in enumerate(zip(ids, status, strict=True)):
                        words = [inverse[t] for t in tokens]
                        pair = group * 50 + i
                        row = dict(candidate_id=f"A-{train_seed}-{arm}-{pair:04}", pair_id=pair,
                                   train_seed=train_seed, sampling_seed=seed, group=group, arm=arm,
                                   target_eform=target[0], target_bandgap=target[1], crystal_system=labels[i],
                                   max_tokens=len(tokens), status=state,
                                   SLICES=" ".join(words).replace("<", "").strip(),
                                   sampled_tokens=sum(w != "<" for w in words), batch_forward_calls=calls,
                                   batch_seconds=elapsed, amortized_seconds=elapsed / 50, token_ids=tokens)
                        file.write(json.dumps(row, allow_nan=False) + "\n")
                    print(train_seed, group, arm, calls, round(elapsed, 3), flush=True)
        del model


if __name__ == "__main__":
    run()
