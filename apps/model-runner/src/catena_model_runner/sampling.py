"""Sampling utilities shared by autoregressive model adapters."""
def sample(logits, temperature, top_p, rng):
    import numpy as np
    if not np.all(np.isfinite(logits)):
        raise ValueError("non-finite logits from model")
    if temperature == 0:
        return int(np.argmax(logits))
    scores = logits.astype(np.float64)
    scores = (scores - scores.max()) / temperature
    probabilities = np.exp(scores)
    probabilities /= probabilities.sum()
    order = np.argsort(-probabilities, kind="stable")
    sorted_p = probabilities[order]
    # Keep the first token that crosses the requested probability mass.
    count = min(len(order), int(np.searchsorted(np.cumsum(sorted_p), top_p)) + 1)
    candidates = order[:count]
    p = probabilities[candidates]
    return int(rng.choice(candidates, p=p / p.sum()))


