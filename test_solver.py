"""Subprocess correctness checks and reproducible wall/CPU benchmarks.

Run with Python 3.13: python3.13 test_solver.py
"""

import bisect
import itertools
import random
import resource
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROGRAM = ROOT / "main.py"


def brute_force(items, capacity):
    """Independent Gray-code enumeration, including the empty subset."""
    best = weight = value = previous = 0
    for number in range(1, 1 << len(items)):
        gray = number ^ (number >> 1)
        changed = gray ^ previous
        index = changed.bit_length() - 1
        w, v = items[index]
        if gray & changed:
            weight += w
            value += v
        else:
            weight -= w
            value -= v
        if weight <= capacity and value > best:
            best = value
        previous = gray
    return best


def reference_dp(items, capacity):
    """Conventional descending-loop reference; independent of production DP."""
    dp = [0] * (capacity + 1)
    for w, v in items:
        for room in range(capacity, w - 1, -1):
            dp[room] = max(dp[room], dp[room - w] + v)
    return dp[capacity]


def reference_mitm(items, capacity):
    """Enumerate both halves without intermediate dominance pruning."""
    middle = len(items) // 2
    halves = []
    for half in (items[:middle], items[middle:]):
        states = [(0, 0)]
        for w, v in half:
            states += [(sw + w, sv + v) for sw, sv in states]
        halves.append([(w, v) for w, v in states if w <= capacity])
    right = sorted(halves[1])
    weights = [w for w, _ in right]
    best_values = list(itertools.accumulate((v for _, v in right), max))
    return max(v + best_values[bisect.bisect_right(weights, capacity - w) - 1]
               for w, v in halves[0])


def run_batch(cases, timeout=60, strategy=None):
    lines = [str(len(cases))]
    for items, capacity, _ in cases:
        lines.append(f"{len(items)} {capacity}")
        lines.extend(f"{w} {v}" for w, v in items)
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    started = time.perf_counter()
    command = [sys.executable, str(PROGRAM)]
    if strategy is not None:
        assert strategy in {"capacity_dp", "value_dp", "meet_in_middle", "branch_and_bound", "subset_sum_mitm"}
        arguments = "items, room, incumbent" if strategy == "branch_and_bound" else "items, room"
        code = ("import main; "
                "main.solve_positive = lambda items, room, incumbent=0: "
                f"max(incumbent, main.{strategy}({arguments})) if items and room > 0 else incumbent; "
                "main.main()")
        command = [sys.executable, "-c", code]
    result = subprocess.run(
        command,
        cwd=ROOT,
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        timeout=timeout,
        check=True,
    )
    elapsed = time.perf_counter() - started
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
    assert not result.stderr, result.stderr
    output = result.stdout.splitlines()
    assert len(output) == len(cases), (len(output), len(cases), result.stdout[:1000])
    for i, ((items, capacity, expected), actual) in enumerate(zip(cases, output)):
        assert actual == str(int(actual)), (i, actual)
        if expected is not None:
            assert int(actual) == expected, (i, capacity, items, expected, actual)
    return elapsed, cpu, [int(line) for line in output]


def correctness_cases():
    rng = random.Random(34664352)
    cases = []
    fixed = [
        ([], 0), ([], 10), ([(0, 0)], 0), ([(0, 7), (1, 20)], 0),
        ([(0, 7), (0, 11), (0, 0)], 1),
        ([(50, 99), (2, 3), (3, 7), (0, 4)], 5),
        ([(2, 3), (3, 4), (4, 5)], 5),
        ([(10**100, 10**100), (10**100 + 1, 10**100 + 2)], 10**100 + 1),
    ]
    for items, capacity in fixed:
        cases.append((items, capacity, brute_force(items, capacity)))

    for trial in range(1800):
        n = rng.randrange(0, 17)
        mode = trial % 9
        if mode == 0:
            items = [(rng.randrange(0, 30), rng.randrange(0, 30)) for _ in range(n)]
            capacity = rng.randrange(0, 100)
        elif mode == 1:
            items = [(rng.randrange(0, 30), rng.randrange(0, 30) * 10**15)
                     for _ in range(n)]
            capacity = rng.randrange(0, 100)
        elif mode == 2:
            items = [(rng.randrange(0, 30) * 10**15, rng.randrange(0, 30))
                     for _ in range(n)]
            capacity = rng.randrange(0, 100) * 10**15
        elif mode == 3:
            items = [(rng.randrange(10**10), rng.randrange(10**10)) for _ in range(n)]
            capacity = sum(w for w, _ in items) * rng.randrange(0, 101) // 100
        elif mode == 4:
            items = [(w, w) for w in (rng.randrange(0, 100) for _ in range(n))]
            capacity = rng.randrange(0, 300)
        elif mode == 5:
            items = [(rng.randrange(0, 30), 7) for _ in range(n)]
            capacity = rng.randrange(0, 100)
        elif mode == 6:
            items = [(7, rng.randrange(0, 30)) for _ in range(n)]
            capacity = rng.randrange(0, 100)
        elif mode == 7:
            # Density comparisons closer than double-precision resolution.
            huge = 10**70
            items = [(huge + rng.randrange(50), huge + rng.randrange(50))
                     for _ in range(n)]
            capacity = huge * rng.randrange(0, n + 1) + rng.randrange(100)
        else:
            items = [(rng.randrange(30) * 18, rng.randrange(30) * 42)
                     for _ in range(n)]
            capacity = rng.randrange(2000)
        cases.append((items, capacity, brute_force(items, capacity)))

    # Exercise the huge-integer MITM route with independent exhaustive MITM.
    for trial in range(14):
        n = 33 + trial % 4
        items = [(rng.randrange(10**8, 10**10), rng.randrange(10**8, 10**10))
                 for _ in range(n)]
        capacity = sum(w for w, _ in items) * (20 + trial * 4) // 100
        cases.append((items, capacity, reference_mitm(items, capacity)))

    # N>44 forces B&B. The +1 weight perturbation prevents GCD compression,
    # while scale>n makes feasibility identical to a small reference DP.
    for trial in range(24):
        n = 45 + trial * 2
        scale = 10**12
        small = [(rng.randrange(1, 80), rng.randrange(1, 10**12)) for _ in range(n)]
        room = sum(w for w, _ in small) * (20 + trial * 3) // 100
        expected = reference_dp(small, room)
        lifted = [(w * scale + 1, v) for w, v in small]
        cases.append((lifted, room * scale + n, expected))

    # Large DP cases, with reference answers computed by a separate algorithm.
    for trial in range(10):
        items = [(rng.randrange(1, 150), rng.randrange(1, 1000)) for _ in range(150)]
        capacity = 1500 + trial * 100
        cases.append((items, capacity, reference_dp(items, capacity)))
        # Huge, coprime weights force the value-DP strategy.
        value_items = [(rng.randrange(10**9, 10**10), rng.randrange(1, 25))
                       for _ in range(100)]
        room = sum(w for w, _ in value_items) // 3
        # Independent dictionary of minimum weight per exact value.
        states = {0: 0}
        for w, v in value_items:
            previous = list(states.items())
            for sv, sw in previous:
                states[sv + v] = min(states.get(sv + v, room + 1), sw + w)
        expected = max(v for v, w in states.items() if w <= room)
        cases.append((value_items, room, expected))

    all_fit = [(i + 1, i * i + 1) for i in range(3000)]
    cases.append((all_fit, sum(w for w, _ in all_fit), sum(v for _, v in all_fit)))
    cases.append(([(i, i) for i in range(1, 3001)], 1_000_000, 1_000_000))
    cases.append(([(17, 19)] * 5000, 17 * 1777 + 3, 19 * 1777))
    cases.append(([(w, 11) for w in range(1, 5001)], 1000 * 1001 // 2, 11000))
    # GCD scaling with capacity not divisible by the weight GCD.
    cases.append(([(6 * i, 10 * i) for i in range(1, 201)], 6001, 10000))
    # Every integer up to the sum is representable, even above bitset limits.
    cases.append(([(1 << i, 1 << i) for i in range(38)], (1 << 37) + 123, (1 << 37) + 123))
    return cases


def strategy_cases():
    rng = random.Random(91283)
    cases = []
    for _ in range(160):
        items = [(rng.randrange(26), rng.randrange(51)) for _ in range(rng.randrange(15))]
        room = rng.randrange(101)
        cases.append((items, room, brute_force(items, room)))
    return cases


def certify_large_answer(items, capacity, answer):
    """Independent exhaustive certificate using one rational Lagrange price.

    For price p/q, q*value <= p*capacity + sum(max(q*v-p*w, 0)).
    Deviating from a positive/negative reduced-cost choice spends |q*v-p*w|.
    Fix choices whose cost exceeds the budget for any solution >= answer,
    then exhaustively enumerate ALL remaining choices. This proves feasibility
    of answer as well as absence of any better solution; it does not trust the
    solver's own bounds, core, or search.
    """
    ordered = sorted(items, key=lambda item: Fraction(item[1], item[0]), reverse=True)
    used = 0
    for w, v in ordered:
        if used + w > capacity:
            p, q = v, w
            break
        used += w
    else:
        assert answer == sum(v for _, v in items)
        return 0
    costs = [(w, v, v * q - w * p) for w, v in items]
    upper = p * capacity + sum(max(cost, 0) for _, _, cost in costs)
    budget = upper - q * (answer - 1)
    assert budget > 0
    fixed_w = fixed_v = 0
    core = []
    for w, v, cost in costs:
        if cost >= budget:
            fixed_w += w
            fixed_v += v
        elif -cost < budget:
            core.append((w, v))
    assert len(core) <= 24, f"Exhaustive certificate too large: {len(core)}"
    assert fixed_w <= capacity
    assert fixed_v + brute_force(core, capacity - fixed_w) == answer
    return len(core)


def benchmarks():
    rng = random.Random(20261209)
    medium = [(rng.randrange(1, 3001), rng.randrange(1, 10001)) for _ in range(200)]
    forty = [(rng.randrange(10**10, 10**12), rng.randrange(10**10, 10**12))
             for _ in range(40)]
    large = [(rng.randrange(10**8, 10**10), rng.randrange(10**8, 10**10))
             for _ in range(2000)]
    return [
        ("N=200 W=100000", medium, 100000, reference_dp(medium, 100000)),
        ("N=40 huge W", forty, sum(w for w, _ in forty) // 2, reference_mitm(forty, sum(w for w, _ in forty) // 2)),
        ("N=2000 huge W random", large, sum(w for w, _ in large) // 2, None),
    ]


def main():
    cases = correctness_cases()
    wall, cpu, _ = run_batch(cases)
    print(f"PASS: {len(cases)} exact-reference cases in batches; wall={wall:.4f}s CPU={cpu:.4f}s", flush=True)
    # Verify that empty input and T=0 produce no lines, and that no state leaks
    # between separately launched, differently ordered batches.
    for text in ("", " \t\r\n", "0\n"):
        result = subprocess.run([sys.executable, str(PROGRAM)], input=text,
                                text=True, capture_output=True, check=True)
        assert result.stdout == "" and result.stderr == ""
    run_batch(list(reversed(cases[:40])))
    print("PASS: empty/whitespace input, T=0, reversed multi-case batch", flush=True)
    # String-based regression avoids the test interpreter's own 4300-digit
    # conversion limit while testing both huge input integers and huge answers.
    huge = "1" + "0" * 5000
    huge_plus_one = "1" + "0" * 4999 + "1"
    giant_input = "\n".join([
        "5", "1 0", f"0 {huge}",
        "2 2", f"1 {huge}", f"1 {huge}",
        "2 3", f"2 {huge}", f"3 {huge_plus_one}",
        f"2 {huge}", f"{huge} 7", f"{huge_plus_one} 999",
        "0 0", "",
    ])
    result = subprocess.run([sys.executable, str(PROGRAM)], input=giant_input,
                            text=True, capture_output=True, check=True, timeout=10)
    assert not result.stderr, result.stderr
    assert result.stdout.splitlines() == [huge, "2" + "0" * 5000, huge_plus_one, "7", "0"]
    print("PASS: 5 cases with 5001-digit values, weights, capacity, and answers", flush=True)
    forced = strategy_cases()
    for strategy in ("capacity_dp", "value_dp", "meet_in_middle", "branch_and_bound"):
        run_batch(forced, strategy=strategy)
        print(f"PASS: {strategy}: {len(forced)} forced-path brute-force cases", flush=True)
    forced_branch = [case for case in cases if len(case[0]) <= 16
                     and case[1] > 500_000 and sum(v for _, v in case[0]) > 500_000][:160]
    run_batch(forced_branch, strategy="branch_and_bound")
    print(f"PASS: branch_and_bound: {len(forced_branch)} huge-integer forced DFS cases", flush=True)
    subset_cases = [([(w, w) for w, _ in items], room,
                     brute_force([(w, w) for w, _ in items], room))
                    for items, room, _ in forced]
    run_batch(subset_cases, strategy="subset_sum_mitm")
    print(f"PASS: subset_sum_mitm: {len(subset_cases)} forced-path brute-force cases", flush=True)
    for label, items, capacity, expected in benchmarks():
        wall, cpu, answers = run_batch([(items, capacity, expected)], timeout=60)
        verification = "reference checked"
        if expected is None:
            core_size = certify_large_answer(items, capacity, answers[0])
            verification = f"exact certificate checked; {core_size}-item exhaustive core"
        print(f"TIME: {label}: wall={wall:.4f}s CPU={cpu:.4f}s answer={answers[0]}"
              f" ({verification})", flush=True)


if __name__ == "__main__":
    main()
