def recall_at_k(retrieved, expected):
    if not expected:
        return None
    exp = set(expected)
    return len(exp & set(retrieved)) / len(exp)


def precision_at_k(retrieved, expected):
    if not expected or not retrieved:
        return None
    exp = set(expected)
    return sum(1 for r in retrieved if r in exp) / len(retrieved)


def average_precision_at_k(retrieved, expected):
    if not expected:
        return None
    exp = set(expected)
    seen = set()
    hits = 0
    total = 0.0
    for rank, name in enumerate(retrieved, start=1):
        if name in exp and name not in seen:
            seen.add(name)
            hits += 1
            total += hits / rank
    return total / len(exp)


def reciprocal_rank_at_k(retrieved, expected):
    if not expected:
        return None
    exp = set(expected)
    for rank, name in enumerate(retrieved, start=1):
        if name in exp:
            return 1 / rank
    return 0.0


def hit_at_k(retrieved, expected):
    if not expected:
        return None
    return 1 if set(expected) & set(retrieved) else 0


def time_precision(results, max_minutes):
    if not results:
        return None
    return sum(r["TotalTimeInMins"] <= max_minutes for r in results) / len(results)
