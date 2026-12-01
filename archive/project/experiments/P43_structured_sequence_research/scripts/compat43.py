"""Read checkpoint dimensions on the meta device and validate causal infilling I/O."""
import torch

from common43 import M, ROOT, data, sha, write
from denoise_probe43 import chunks
from event43 import BOS, EOS, VOCAB


def pack(tokens, holes, cap):
    if not (tokens[0] == BOS and tokens[-1] == EOS and tokens.count(EOS) == 1):
        raise ValueError("Unexpected original BOS/EOS")
    if not holes or holes != sorted(set(holes)) or not all(0 < i < len(tokens) - 1 for i in holes):
        raise ValueError("Invalid missing positions")
    hidden = set(holes)
    visible = [i for i in range(len(tokens)) if i not in hidden]
    prompt = [tokens[i] for i in visible]
    answer = [tokens[i] for i in holes]
    inputs = prompt + answer[:-1]
    labels = [-100] * (len(prompt) - 1) + answer
    # A query gets the position of the token to predict, never the value at that position.
    query_positions = [-1] * (len(prompt) - 1) + holes
    input_positions = visible + holes[:-1]
    if len(inputs) != len(labels) or len(inputs) > cap:
        raise ValueError("Packed infilling context outside contract")
    return inputs, labels, query_positions, input_positions, len(prompt)


def main():
    p = ROOT / "experiments" / "baseline_eform_seed42"
    lock = data(M / "source_manifest.json")
    state_path = p / "baseline.pt"
    config_path = p / "config.yaml"
    for path in (state_path, config_path):
        assert sha(path) == lock[str(path.relative_to(ROOT))]
    cfg = data(config_path)
    state = torch.load(state_path, weights_only=True, map_location="meta")
    dims = {key: list(state[key].shape) for key in
            ("tok_emb.weight", "type_emb.weight", "pos_emb", "prop_nn.weight", "sym_nn.weight",
             "linear.weight", "head.weight")}
    assert dims == {"tok_emb.weight": [183,512], "type_emb.weight": [3,512],
                    "pos_emb": [1,415,512], "prop_nn.weight": [512,1], "sym_nn.weight": [512,7],
                    "linear.weight": [512,1024], "head.weight": [183,512]}
    blocks = {s: sorted({int(k.split(".")[1]) for k in state if k.startswith(s+".")}) for s in
              ("blocks_1","blocks_2")}
    assert len(VOCAB) == 183 and all(x == list(range(8)) for x in blocks.values())
    # Historical attention mask buffers are not trainable parameters.
    checkpoint_parameter_count = sum(v.numel() for k,v in state.items() if not k.endswith(".mask"))
    assert checkpoint_parameter_count == cfg["parameters"]
    n = 0
    longest = 0
    targets = 0
    for event, corruption in chunks("B_external_validation"):
        for arm in corruption["arms"]:
            ids, labels, qp, inp, cutoff = pack(event["ids"], arm["positions"], 415)
            assert [t for t in labels if t != -100] == arm["targets"]
            assert qp[cutoff-1:] == arm["positions"]
            assert all(i not in set(arm["positions"]) for i in inp[:cutoff])
            assert ids[cutoff-1] == EOS
            assert len(ids) == len(event["ids"]) - 1
            # Replacing a future answer at slot j affects labels at j and
            # inputs only after the corresponding query.
            altered = event["ids"].copy()
            position = arm["positions"][-1]
            altered[position] = BOS
            altered_ids, altered_labels, *unused = pack(altered, arm["positions"], 415)
            assert altered_ids == ids and altered_labels[:-1] == labels[:-1] and altered_labels[-1] == BOS
            n += 1
            longest = max(longest,len(ids))
            targets += len(arm["targets"])
    sample = [BOS]+[next(x for x in VOCAB if x not in (BOS,EOS))]*414+[EOS]
    assert len(pack(sample,[2,3,4],415)[0]) == 415
    try:
        pack(sample,[0,2,3],415)
        raise AssertionError("BOS hidden")
    except ValueError:
        pass
    write(M / "checkpoint_and_packing.json",dict(checkpoint=str(state_path.relative_to(ROOT)),
          checkpoint_sha256=sha(state_path),checkpoint_device="meta", tensor_shapes=dims,
          tensor_dtypes=sorted(set(str(x.dtype) for x in state.values())),
          parameters=checkpoint_parameter_count, blocks_per_stream={k:len(v) for k,v in blocks.items()},
          tokenizer_size=len(VOCAB), packing_rows=n, max_eval_input=longest, max_boundary_pass=415,
          targets=targets, new_token_ids=0, forward_calls=0, future_answer_mutation_checks=n))


if __name__ == "__main__":
    main()
