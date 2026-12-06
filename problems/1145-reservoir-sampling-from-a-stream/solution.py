import random

def reservoir_sample(stream, k, seed):
    # Return a list of at most k items sampled uniformly from the stream
    # using a single pass and O(k) memory.
    if k <= 0:
        return []

    rng = random.Random(seed)
    reservoir = []

    for i, item in enumerate(stream):
        if i < k:
            reservoir.append(item)
        else:
            j = rng.randint(0, i)
            if j < k:
                reservoir[j] = item

    return reservoir