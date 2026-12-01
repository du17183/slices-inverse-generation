"""Statically verify the frozen clean split against the release tokenizer and horizon."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import csv
import json
import math
import os

root = Path(os.environ["ROOT"])
bank = Path(os.environ["BANK"])
split = bank / "p15_20261120/configs"
manifest = json.loads((split / "split_manifest_v2.json").read_text())
vocabfile = bank / "upstream/MatterGPT/1_train_generate/model/eform_bandgap_vocab.json"
vocab = json.loads(vocabfile.read_text())["stoi"]
assert len(vocab) == 183 and {s: i for i, s in enumerate(sorted(set(manifest["vocab"])))} == vocab
assert manifest["block_size"] == 415
out = {"vocab_identity": True, "block_size": 415, "splits": {}}
previous = set()
for name in ("train", "val", "test"):
    path = split / f"{name}.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == manifest["per_split"][name]
    seqs = set()
    token_lengths = []
    tokens = set()
    cs = Counter()
    bandgap_zero = 0
    for row in rows:
        s = row["SLICES"].strip()
        words = s.split(" ")
        token_lengths.append(len(words))
        tokens.update(words)
        seqs.add(s)
        assert all(math.isfinite(float(row[key])) for key in ("formation_energy_per_atom", "band_gap"))
        bandgap_zero += float(row["band_gap"]) == 0
        cs[row["crystal_system"]] += 1
    assert not (tokens - vocab.keys()) and max(token_lengths) <= 415
    assert not (seqs & previous)
    previous.update(seqs)
    out["splits"][name] = {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest(),
                           "rows": len(rows), "unique_exact_strings": len(seqs),
                           "max_content_tokens": max(token_lengths), "zero_bandgap": bandgap_zero,
                           "crystal_systems": dict(cs)}

with (root / "audit/frozen_training_inputs.json").open("x") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
