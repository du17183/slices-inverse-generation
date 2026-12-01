"""Opt-in wrapper around frozen C2. The original sampler is untouched."""


def allowed_with_eos_reserve(state, remaining, masks):
    """Sampled EOS consumes one slot; original grammar and EOS predicate still apply."""
    if remaining < 1:
        return ()
    # Original C2 budgets content events and has zero threshold for legal EOS.
    # Feeding r-1 preserves those predicates while budgeting one sampled EOS.
    return masks.allowed_ids(state, remaining-1)
