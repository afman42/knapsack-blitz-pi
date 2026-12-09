"""Exact, adaptive 0/1 knapsack. Python 3.13; standard library only."""

import sys
from bisect import bisect_right
from functools import cmp_to_key
from math import gcd


# Estimates count Python-level transitions, not the much cheaper bit operations.
DP_WORK = 12_000_000
DP_SIZE = 500_000
BITSET_SIZE = 32_000_000


def capacity_dp(items, capacity):
    """At-most-capacity DP, with only the reachable prefix updated."""
    dp = [0] * (capacity + 1)
    reach = total = 0
    for weight, value in sorted(items):
        end = min(capacity, reach + weight)
        if end > reach:
            dp[reach + 1 : end + 1] = [total] * (end - reach)
        dp[weight : end + 1] = [
            a if a >= (candidate := b + value) else candidate
            for a, b in zip(dp[weight : end + 1], dp)
        ]
        reach = end
        total += value
    return dp[reach]


def value_dp(items, capacity):
    """Exact-value DP: minimum weight for each attainable value."""
    dp = [0]
    infinity = capacity + 1
    for weight, value in sorted(items, key=lambda item: item[1]):
        dp.extend([infinity] * value)
        dp[value:] = [
            a if a <= (candidate := b + weight) else candidate
            for a, b in zip(dp[value:], dp)
        ]
    for value in range(len(dp) - 1, -1, -1):
        if dp[value] <= capacity:
            return value
    return 0


def pareto_half(items, capacity):
    """Sorted subset sums, discarding dominated states after every item."""
    states = [(0, 0)]
    for weight, value in items:
        shifted = [(w + weight, v + value) for w, v in states if w + weight <= capacity]
        states.extend(shifted)
        del shifted
        states.sort()
        best = -1
        frontier = []
        append = frontier.append
        for w, v in states:
            if v > best:
                if frontier and frontier[-1][0] == w:
                    frontier[-1] = (w, v)
                else:
                    append((w, v))
                best = v
        states = frontier
    return states


def meet_in_middle(items, capacity):
    """Pareto-pruned meet in the middle, joined in linear time."""
    middle = len(items) // 2
    left = pareto_half(items[:middle], capacity)
    right = pareto_half(items[middle:], capacity)
    j = len(right) - 1
    best = 0
    for weight, value in left:
        while weight + right[j][0] > capacity:
            j -= 1
        candidate = value + right[j][1]
        if candidate > best:
            best = candidate
    return best


def subset_sum_mitm(items, capacity):
    """Equal-density MITM stores integers rather than (weight, value) tuples."""
    middle = len(items) // 2
    halves = []
    for half in (items[:middle], items[middle:]):
        sums = [0]
        for w, _ in half:
            sums += [s + w for s in sums if s + w <= capacity]
        sums.sort()
        halves.append(sums)
    left, right = halves
    j = len(right) - 1
    best = 0
    for weight in left:
        while weight + right[j] > capacity:
            j -= 1
        candidate = weight + right[j]
        if candidate > best:
            best = candidate
            if best == capacity:
                break
    return best


def density_order(a, b):
    # No floating point: even ratios of enormous, nearly equal integers sort
    # correctly. An incorrectly sorted fractional bound could lose the optimum.
    difference = b[1] * a[0] - a[1] * b[0]
    return (difference > 0) - (difference < 0)


def branch_and_bound(items, capacity, incumbent=0, defer_reduction=False):
    """Iterative DFS with exact integer fractional-knapsack upper bounds."""
    items = sorted(items, key=cmp_to_key(density_order))
    weights = [w for w, _ in items]
    values = [v for _, v in items]
    n = len(items)
    prefix_w = [0]
    prefix_v = [0]
    for w, v in items:
        prefix_w.append(prefix_w[-1] + w)
        prefix_v.append(prefix_v[-1] + v)

    # Density greedy, plus its best single-item alternative.
    remaining = capacity
    greedy = 0
    for w, v in items:
        if w <= remaining:
            remaining -= w
            greedy += v
    best = max(incumbent, greedy, max(values, default=0))

    def bound(i, room, value):
        target = prefix_w[i] + room
        j = bisect_right(prefix_w, target, i, n + 1) - 1
        upper = value + prefix_v[j] - prefix_v[i]
        if j < n:
            upper += (target - prefix_w[j]) * values[j] // weights[j]
        return upper

    if not n or bound(0, capacity, 0) <= best:
        return best

    # First fix variables using the LP's reduced costs. Any solution strictly
    # better than best must pay less than (LP_bound - best) in reduced cost.
    split = bisect_right(prefix_w, capacity) - 1
    if split < n:
        p, q = values[split], weights[split]
        upper_numerator = prefix_v[split] * q + (capacity - prefix_w[split]) * p
        gap = upper_numerator - best * q
        fixed_value = fixed_weight = 0
        core = []
        for w, v in items:
            reduced = v * q - w * p
            if reduced >= gap:
                fixed_weight += w
                fixed_value += v
            elif -reduced < gap:
                core.append((w, v))
        if len(core) < n:
            room = capacity - fixed_weight
            if not core or room <= 0:
                return best
            core = [(w, v) for w, v in core if w <= room]
            if not core:
                return best
            # These fixes need preserve improving solutions only; best itself
            # need not be feasible in the residual problem.
            if defer_reduction:
                return core, room, best - fixed_value, fixed_value, 1
            result = solve_positive(core, room, best - fixed_value)
            return max(best, fixed_value + result)

    # If the LP cannot shrink a moderately sized dense instance, pay a
    # predictable DP cost instead of exploring a difficult correlated tree.
    if capacity <= DP_SIZE and n * capacity <= 40_000_000:
        return max(best, capacity_dp(items, capacity))
    total_value = prefix_v[-1]
    if total_value <= DP_SIZE and n * total_value // 2 <= 40_000_000:
        return max(best, value_dp(items, capacity))

    # Include first; stack only the exclusion alternatives. This avoids Python
    # recursion depth limits even for many thousands of items.
    stack = [(0, capacity, 0)]
    while stack:
        i, room, value = stack.pop()
        while i < n:
            if value > best:
                best = value
            if bound(i, room, value) <= best:
                break
            if prefix_w[n] - prefix_w[i] <= room:
                best = max(best, value + prefix_v[n] - prefix_v[i])
                break
            w = weights[i]
            if w <= room:
                if bound(i + 1, room, value) > best:
                    stack.append((i + 1, room, value))
                room -= w
                value += values[i]
            i += 1
        if value > best:
            best = value
    return best


def choose_strategy(items, capacity, incumbent):
    """Return an exact answer or an equivalent, smaller search problem."""
    if not items or capacity <= 0:
        return max(0, incumbent)
    total_w = sum(w for w, _ in items)
    total_v = sum(v for _, v in items)
    if total_w <= capacity:
        return max(incumbent, total_v)
    n = len(items)
    if n == 1:
        return max(incumbent, items[0][1])

    weight_gcd = gcd(*(w for w, _ in items))
    value_gcd = gcd(*(v for _, v in items))
    if weight_gcd > 1 or value_gcd > 1:
        scaled = [(w // weight_gcd, v // value_gcd) for w, v in items]
        # Searching for > incumbent allows flooring an incumbent not divisible
        # by value_gcd, provided the original lower bound is retained on return.
        return scaled, capacity // weight_gcd, incumbent // value_gcd, 0, value_gcd

    first_w, first_v = items[0]
    if all(w == first_w for w, _ in items):
        count = capacity // first_w
        return max(incumbent, sum(sorted((v for _, v in items), reverse=True)[:count]))
    if all(v == first_v for _, v in items):
        used = count = 0
        for w in sorted(w for w, _ in items):
            used += w
            if used > capacity:
                break
            count += 1
        return max(incumbent, count * first_v)

    if all(w == v for w, v in items):
        if capacity <= BITSET_SIZE:
            bits = 1
            mask = (1 << (capacity + 1)) - 1
            for w, _ in items:
                bits = (bits | (bits << w)) & mask
                if bits >> capacity:
                    return max(incumbent, capacity)
            return max(incumbent, bits.bit_length() - 1)
        if n <= 44:
            return max(incumbent, subset_sum_mitm(items, capacity))

    capacity_cost = n * capacity
    value_cost = n * total_v // 2
    if capacity <= DP_SIZE and capacity_cost <= DP_WORK and capacity_cost <= value_cost:
        return max(incumbent, capacity_dp(items, capacity))
    if total_v <= DP_SIZE and value_cost <= DP_WORK:
        return max(incumbent, value_dp(items, capacity))
    if capacity <= DP_SIZE and capacity_cost <= DP_WORK:
        return max(incumbent, capacity_dp(items, capacity))
    # Small, huge-integer instances are cheaply solved by Pareto MITM. For
    # larger counts B&B usually fixes most items before choosing again.
    if n <= 44:
        return max(incumbent, meet_in_middle(items, capacity))
    return branch_and_bound(items, capacity, incumbent, defer_reduction=True)


def solve_positive(items, capacity, incumbent=0):
    """Process GCD/core reductions iteratively, retaining all lower bounds."""
    offset = 0
    multiplier = 1
    lower_bound = incumbent
    while True:
        result = choose_strategy(items, capacity, incumbent)
        if isinstance(result, int):
            return max(lower_bound, offset + multiplier * result)
        # A reduction maps the original value to offset + multiplier * value.
        # Retain lower bounds before rounding or fixing; they need not remain
        # achievable within a core that preserves only improving solutions.
        items, capacity, incumbent, fixed_value, value_scale = result
        offset += multiplier * fixed_value
        multiplier *= value_scale
        lower_bound = max(lower_bound, offset + multiplier * incumbent)


def solve_case(items, capacity):
    bonus = 0
    useful = []
    for weight, value in items:
        if value <= 0:
            continue
        if weight == 0:
            bonus += value
        elif weight <= capacity:
            useful.append((weight, value))
    return bonus + solve_positive(useful, capacity)


def main():
    # The input contract puts no decimal-digit limit on integers or answers.
    sys.set_int_max_str_digits(0)
    data = iter(map(int, sys.stdin.buffer.read().split()))
    cases = next(data, 0)
    output = []
    for _ in range(cases):
        n = next(data)
        capacity = next(data)
        items = [(next(data), next(data)) for _ in range(n)]
        output.append(str(solve_case(items, capacity)))
    sys.stdout.write("\n".join(output) + ("\n" if output else ""))


if __name__ == "__main__":
    main()
