"""Fixed-horizon sampler with transparent safe masking and candidate evidence."""
import torch

from prefix_graph_state import PrefixState


def filter_scores(logits, top_k, top_p):
    if top_k > 0:
        bound = torch.topk(logits, min(top_k, logits.size(-1)))[0][..., -1, None]
        logits = logits.masked_fill(logits < bound, -torch.inf)
    if top_p > 0:
        ordered, ids = torch.sort(logits, descending=True)
        over = ordered.softmax(dim=-1).cumsum(dim=-1) > top_p
        over[..., 1:] = over[..., :-1].clone()
        over[..., 0] = False
        exclude = torch.zeros_like(over).scatter(-1, ids, over)
        logits = logits.masked_fill(exclude, -torch.inf)
    return logits


@torch.inference_mode()
def sample(model, x, prop, sym, vocab, grammar, *, level, rank, connect, steps,
           temperature=.9, top_k=50, top_p=.9):
    device = x.device
    id_to_word = {i: k for k, i in vocab.items()}
    states = [PrefixState(grammar, level, rank, connect) for _ in range(len(x))]
    dead = [None] * len(x)
    pad = vocab["<"]
    receipts = [[] for _ in states]
    for step in range(steps):
        raw_logits = model(x[:, -model.block_size:], targets=None, prop=prop, sym=sym)[0][:, -1, :]
        if not torch.isfinite(raw_logits).all():
            raise FloatingPointError("nonfinite raw logits")
        masked = raw_logits / temperature
        allowed = None
        if level:
            allowed = torch.zeros((len(states), len(vocab)), dtype=torch.bool)
            for i, s in enumerate(states):
                choices = {"<"} if dead[i] is not None else s.allowed(steps - step)
                if not choices:
                    dead[i] = {"step": step, "phase": s.phase, "reason": "EMPTY_ALLOWED_SET"}
                    # Padding continues tensor accounting only and is never allowed to create a valid candidate.
                    choices = {"<"}
                allowed[i, [vocab[k] for k in choices]] = True
            masked = masked.masked_fill(~allowed.to(device), -torch.inf)
        scores = filter_scores(masked, top_k, top_p)
        distribution = scores.softmax(dim=-1)
        draws = distribution.multinomial(num_samples=1)
        raw_lp = raw_logits.float().log_softmax(-1).gather(-1, draws)
        final_lp = distribution.gather(-1, draws).log()
        packet = torch.cat((draws, raw_lp, final_lp), dim=1).cpu().tolist()
        for i, (token_id, raw, final) in enumerate(packet):
            token = id_to_word[int(token_id)]
            if level and dead[i] is None:
                states[i].append(token)
            receipts[i].append({"id": int(token_id), "raw_logprob": raw, "sample_logprob": final,
                                "allowed_count": None if allowed is None else int(allowed[i].sum())})
        x = torch.cat((x, draws), dim=1)
    return receipts, dead
