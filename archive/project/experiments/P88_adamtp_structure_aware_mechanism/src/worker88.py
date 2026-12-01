"""Bind the frozen upstream algorithms to P88 paths before importing them."""
import sys
from pathlib import Path
import torch

from common88 import ARMS, ROOT, SEED, bind_core

def main():
    stage, *args = sys.argv[1:]
    bind_core()
    if stage == "calibration":
        from calibrate88 import run
        run()
    elif stage == "train":
        from train88 import run
        assert len(args) == 1 and args[0] in ARMS
        run(args[0])
    elif stage == "generate":
        import generate86
        from architecture86 import build
        from core86 import sha

        original = generate86.model_for
        def model_for(config, disable=False):
            if config["method"] in ARMS[:3] or config["method"] == "Frozen":
                return original(config, disable)
            path = Path(config["path"])
            assert sha(path) == config["sha256"]
            obj = torch.load(path, map_location="cpu", weights_only=True)
            assert (obj["seed"], obj["arm"], obj["step"]) == (SEED, config["method"], config["step"])
            assert obj["source_sha256"] == generate86.START_SHA
            model = build("AdaMTP")
            model.load_state_dict(obj["model"], strict=True)
            return model.base.cuda().eval()
        generate86.model_for = model_for

        original_batch = generate86.batch
        def record(model, grammar, rows, phase, key, config, mode):
            packet = original_batch(model, grammar, rows, phase, key, config, mode)
            scope = f"P88:{SEED}:{phase}:{key}"
            for a, b in zip(packet["records"], rows, strict=True):
                assert a["request_id"] == b["request_id"]
                a.update(sample_id=f"{scope}:{b['candidate_id']:04d}", block=f"{scope}:{b['batch_id']}", cohort_seed=SEED)
            return packet
        generate86.batch = record
        for phase in args:
            generate86.run(phase)
    else:
        raise ValueError(stage)

if __name__ == "__main__":
    main()
