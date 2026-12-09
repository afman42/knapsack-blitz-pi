# 0/1 Knapsack Blitz

Competition: `u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313`

`main.py` is the entry: Python 3.13, standard library only, no network, no
runtime dependencies, and no reads except standard input. It outputs the exact
optimum for each case, one decimal integer per line.

```sh
python3.13 main.py < input.txt
python3.13 test_solver.py
```

In this workspace Python 3.13 is available at
`/home/hatch/.local/bin/python3.13` (version 3.13.18).

Example input:

```text
3
3 5
2 3
3 4
4 5
2 0
0 7
1 20
0 10
```

Output:

```text
7
7
0
```

## Solver

- Parse all integers from buffered stdin; write joined output once. Disable
  Python's decimal-conversion digit cap so very large inputs and answers work.
- Always take positive-value zero-weight items. Discard nonpositive values and
  items exceeding capacity. Return immediately when everything fits.
- Divide weights and values by their respective GCDs; floor scaled capacity.
- Handle identical weights or identical values by sorting. For proportional
  weights/values, use a capped integer subset-sum bitset, or integer-only
  meet in the middle when the bitset would be too large and N <= 44.
- Select capacity DP or minimum-weight-per-value DP using estimated transition
  counts and table sizes. Both use list comprehensions, with a growing active
  range and one candidate addition per transition; a secondary DP threshold
  covers correlated branch-and-bound cores.
- Use meet in the middle for N <= 44 when dense tables are too expensive.
  Prune dominated half-subsets after each item, then join frontiers in linear
  time.
- Otherwise sort by exact density using integer cross products, establish a
  greedy incumbent, and fix variables using a rational fractional-knapsack
  bound and reduced costs. Redispatch the remaining core to the best strategy.
- When fixing cannot shrink the problem, perform iterative include-first
  branch and bound. Prefix sums and binary search compute fractional upper
  bounds with integer division. Every prune is exact, including for integers
  larger than floating-point precision. GCD and core reductions also run in a
  loop, so item counts do not grow the Python recursion stack.

A core only needs to preserve solutions *strictly better* than the incumbent.
The solver therefore keeps the incumbent separately through fixing, value
scaling, and redispatch; it never assumes that bound is feasible in a reduced
core. There are no approximate answers, time cutoffs, or external solvers.
Knapsack is NP-hard: arbitrary adversarial large instances can still require
exponential work; selection rules bound dense-table allocations, not the
worst-case running time of every possible input.

## Verification

`test_solver.py` drives the entry through subprocesses and batches:

- 1,872 reference cases: 1,800 seeded small random instances, fixed edge cases,
  independent exhaustive subset enumeration, independently implemented MITM,
  descending-loop DP, and larger structured cases with known optima.
- 800 forced-strategy cases compare capacity DP, value DP, MITM,
  branch and bound, and equal-density MITM with brute force.
- 160 further huge-integer cases exercise branch-and-bound search directly.
- Empty or whitespace-only stdin, T=0, N=0, W=0, zero weights/values, overweight
  items, GCD rounding, multiple cases, reversed batches, and almost-equal
  huge-integer densities.
- Five additional regressions cover 5,001-digit values, weights, capacity, and
  answers, including zero-weight bonuses, sums, capacity DP, and filtering.
- Seeded timings for N=200/W=100000, N=40 with huge capacity, and N=2000 with
  huge capacity. Wall and child-process CPU time include interpreter startup
  and input/output; reference construction and certificate checking are outside
  the timed intervals.

The two smaller benchmarks have independently computed reference answers.
The N=2000 result is also proved exact: an independent rational Lagrangian
certificate fixes choices that cannot participate in any solution at least
as good as the reported answer, then exhaustively enumerates the remaining
11-item core. This checks feasibility and excludes any better answer.

All random generators have fixed seeds. Timings vary with machine load; these
are local measurements, not competition scores.
