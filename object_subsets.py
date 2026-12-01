"""Deterministic subset coverage without materializing the power set."""
import hashlib
import math
import random


def _unrank(items, size, rank):
    result = []
    start = 0
    for remaining in range(size, 0, -1):
        for index in range(start, len(items) - remaining + 1):
            count = math.comb(len(items) - index - 1, remaining - 1)
            if rank < count:
                result.append(items[index])
                start = index + 1
                break
            rank -= count
    return tuple(result)


def sample_subsets(instance_tokens, *, seed, context, additional_budget):
    """All singletons plus a size-balanced, unique sample of larger subsets.

    Budget limits combinations at one capture, never an asset's time interval.
    Canonical input ordering makes retries and inventory reordering equivalent.
    """
    items = tuple(sorted(instance_tokens))
    if len(items) != len(set(items)) or any(not isinstance(x, str) or not x for x in items):
        raise ValueError('Require distinct nonempty instance tokens')
    if type(additional_budget) is not int or additional_budget < 0:
        raise ValueError('additional_budget must be a nonnegative integer')
    digest = hashlib.sha256((str(seed) + '\0' + context).encode()).digest()
    rng = random.Random(int.from_bytes(digest, 'big'))
    output = [(item,) for item in items]
    # Each size walks a random permutation of combination ranks using a
    # coprime stride. This is bounded-memory and cannot stall on collisions.
    walks = {}
    for size in range(2, len(items) + 1):
        total = math.comb(len(items), size)
        stride = rng.randrange(1, total + 1)
        while math.gcd(stride, total) != 1:
            stride = rng.randrange(1, total + 1)
        walks[size] = [total, rng.randrange(total), stride, 0]
    while additional_budget and walks:
        sizes = list(walks)
        rng.shuffle(sizes)
        for size in sizes:
            total, offset, stride, used = walks[size]
            output.append(_unrank(items, size, (offset + stride * used) % total))
            additional_budget -= 1
            walks[size][3] += 1
            if used + 1 == total:
                del walks[size]
            if not additional_budget:
                break
    return output


def capture_signature(plan):
    cameras = {'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
               'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'}
    rows = plan['rows']
    if len(rows) != 6 or {r['camera'] for r in rows} != cameras:
        raise ValueError('Require six distinct physical cameras')
    if len({r['sample_data_token'] for r in rows}) != 6:
        raise ValueError('Physical exposure tokens must be distinct')
    return tuple(sorted((r['camera'], r['sample_data_token'], r['timestamp_us']) for r in rows))
