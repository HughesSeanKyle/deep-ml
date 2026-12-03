def welford_stats(data, ddof=1):
    # data: iterable of numbers
    # return (count, mean, variance)
    count = 0
    mean = 0.0
    m2 = 0.0

    for x in data:
        count += 1
        delta = x - mean
        mean += delta / count
        delta2 = x - mean
        m2 += delta * delta2

    if count == 0:
        return (0, 0.0, 0.0)

    denom = count - ddof
    variance = m2 / denom if denom > 0 else 0.0

    return (int(count), float(mean), float(variance))