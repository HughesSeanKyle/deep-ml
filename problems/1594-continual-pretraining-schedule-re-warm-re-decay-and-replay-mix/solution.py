import math
import numpy as np


def _cosine_anneal(p, lr_start, lr_end):
    """Cosine decay from lr_start (p=0) to lr_end (p=1), clamping p to [0, 1]."""
    p_clamped = min(max(float(p), 0.0), 1.0)
    return float(lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * p_clamped)))


def rewarm_cosine_lr(step, total_steps, warmup_steps, lr_max, lr_min):
    """Linear warmup from 0 to lr_max, followed by cosine decay to lr_min at total_steps - 1."""
    if step < warmup_steps:
        return float(lr_max * step / warmup_steps)

    decay_steps = (total_steps - 1) - warmup_steps
    if decay_steps <= 0:
        return float(lr_min)

    p = (step - warmup_steps) / decay_steps
    return _cosine_anneal(p, lr_max, lr_min)


def infinite_schedule_lr(step, warmup_steps, constant_steps, cooldown_steps, lr_max, lr_const, lr_min):
    """Three-phase schedule: linear warmup -> cosine decay to lr_const -> linear cooldown to lr_min."""
    # Phase 1: Linear warmup [0, warmup_steps)
    if step < warmup_steps:
        return float(lr_max * step / warmup_steps)

    # Phase 2: Cosine decay [warmup_steps, warmup_steps + constant_steps)
    phase2_end = warmup_steps + constant_steps
    if step < phase2_end:
        if constant_steps <= 1:
            return float(lr_const)
        p = (step - warmup_steps) / (constant_steps - 1)
        return _cosine_anneal(p, lr_max, lr_const)

    # Phase 3: Linear cooldown [phase2_end, phase2_end + cooldown_steps)
    phase3_end = phase2_end + cooldown_steps
    if step < phase3_end:
        if cooldown_steps <= 1:
            return float(lr_min)
        p = (step - phase2_end) / (cooldown_steps - 1)
        return float(lr_const + p * (lr_min - lr_const))

    # Beyond Phase 3
    return float(lr_min)


def replay_mix_counts(batch_size, replay_frac, n_batches, rng):
    """(list of per-batch replayed counts, realised old fraction)."""
    counts = [int(rng.binomial(batch_size, replay_frac)) for _ in range(n_batches)]
    total_examples = batch_size * n_batches
    old_fraction = float(sum(counts) / total_examples) if total_examples > 0 else 0.0
    return counts, old_fraction


def tokens_for_replay(new_tokens, replay_frac):
    """Total old replay tokens consumed alongside `new_tokens` when old data makes up `replay_frac`."""
    return float(new_tokens * replay_frac / (1.0 - replay_frac))