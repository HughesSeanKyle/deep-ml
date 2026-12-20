import numpy as np


def uniform_soup(states):
    """Element-wise mean over the list of state dicts."""
    keys = states[0].keys()
    return {
        k: np.mean(np.stack([np.asarray(s[k], dtype=float) for s in states]), axis=0)
        for k in keys
    }


def interpolate(base, ft, alpha):
    """(1 - alpha) * base + alpha * ft for every parameter."""
    return {
        k: (1.0 - alpha) * np.asarray(base[k], dtype=float)
        + alpha * np.asarray(ft[k], dtype=float)
        for k in base.keys()
    }


def best_interpolation(base, ft, alphas, score_fn):
    """Alpha with the highest score, first on ties."""
    best_alpha = None
    best_score = -float("inf")

    for a in alphas:
        cand = interpolate(base, ft, a)
        score = score_fn(cand)
        if score > best_score:
            best_score = score
            best_alpha = a

    return best_alpha


def greedy_soup(states, score_fn):
    """Return (member_indices_in_original_order, soup)."""
    individual_scores = [score_fn(s) for s in states]
    # Sort descending by score; negate score with stable sort so lower original index wins ties
    ranked_indices = sorted(range(len(states)), key=lambda i: -individual_scores[i])

    members = [ranked_indices[0]]
    current_soup = uniform_soup([states[members[0]]])
    current_score = individual_scores[members[0]]

    for idx in ranked_indices[1:]:
        trial_members = members + [idx]
        trial_soup = uniform_soup([states[i] for i in trial_members])
        trial_score = score_fn(trial_soup)

        if trial_score >= current_score:
            members = trial_members
            current_soup = trial_soup
            current_score = trial_score

    members_sorted = sorted(members)
    return members_sorted, uniform_soup([states[i] for i in members_sorted])