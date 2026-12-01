"""Audit frozen maps and test the algebra of a hypothetical row permutation on CPU."""
import csv
import json
import os
from pathlib import Path

import numpy as np

root = Path(os.environ["ROOT"])
p1 = Path(os.environ["P1"])
bank = Path(os.environ["BANK"])
metadata = json.loads((p1 / "audit/hf_web_metadata.json").read_text())
old = {token: i for i, token in enumerate(sorted(set(metadata["native_vocab_words"]) | {"<", ">"}))}
new = json.loads((bank / "upstream/MatterGPT/1_train_generate/model/eform_bandgap_vocab.json").read_text())["stoi"]
common = sorted(old.keys() & new.keys())
assert len(old) == 132 and len(new) == 183 and len(common) == 129
assert all(old[word] != new[word] for word in common)
assert sorted(new.values()) == list(range(len(new)))
old_order = [old[word] for word in common]
new_order = [new[word] for word in common]
rng = np.random.default_rng(2601121)
head = rng.normal(size=(len(old), 12))
vectors = rng.normal(size=(9, 12))
new_head = rng.normal(0, 0.02, size=(len(new), 12))
new_head[new_order] = head[old_order]
z_old = vectors @ head.T
z_new = vectors @ new_head.T


def softmax(z):
    exp = np.exp(z - z.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


shared_logit_error = float(np.max(np.abs(z_old[:, old_order] - z_new[:, new_order])))
conditional_error = float(np.max(np.abs(softmax(z_old[:, old_order]) - softmax(z_new[:, new_order]))))
full_softmax_change = float(np.max(np.abs(softmax(z_old)[:, old_order] - softmax(z_new)[:, new_order])))
assert shared_logit_error < 1e-12 and conditional_error < 1e-12
assert full_softmax_change > 1e-6
with (root / "audit/token_mapping.csv").open("x", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(("token", "hf_id", "v402_id", "kind"))
    for token in sorted(old.keys() | new.keys()):
        kind = "shared" if token in common else "HF_only" if token in old else "v402_only"
        writer.writerow((token, old.get(token), new.get(token), kind))
out = {
    "source_size": len(old), "target_size": len(new), "shared": len(common), "same_id": 0,
    "removed": sorted(old.keys() - new.keys()), "added": sorted(new.keys() - old.keys()),
    "seed": 2601121, "test_dtype": str(head.dtype),
    "toy_max_shared_logit_difference": shared_logit_error,
    "toy_max_subset_softmax_difference": conditional_error,
    "toy_max_full_softmax_difference": full_softmax_change,
    "models_called": 0,
}
with (root / "results/tokenizer_cpu.json").open("x") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out))
