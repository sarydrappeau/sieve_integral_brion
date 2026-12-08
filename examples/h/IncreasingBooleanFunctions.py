"""
The increasing Boolean functions which index the sets Δ_F(α, β).

The order on {0, 1}^n is the dominance order: x ⪯ y when every prefix sum of x
is at most that of y. A function F is increasing for it when F^(-1)(1) is an
order filter, and an order filter is determined by the antichain of its minimal
elements. For each n from 1 to ``k_max``, this computes

- ``increasing_boolean_functions[n]``, the truth tables of these functions,
  sorted as binary numbers whose leading digit is the value at (0, ..., 0);
- ``increasing_boolean_functions_reduced[n]``, those which are not identically
  0 and vanish at (1, 0, ..., 0);
- ``minimal_points[n][F_index]``, the minimal elements of F^(-1)(1);
- ``maximal_points[n][F_index]``, the maximal elements of F^(-1)(0);

the last two indexed by the position of F in the reduced list. Points
and truth tables are tuples of 0 and 1, the value at x being at
position sum_i x_i 2^(n-1-i).

Copied from ``Computation of h/IncreasingBooleanFunctions.py`` of the
``sieve_integral`` library (commit 3811724).
"""
import itertools
import os.path

from sage.all import Poset

k_max = 7


def dominance_poset(n):
    """
    The set {0, 1}^n, with x ⪯ y when every prefix sum of x is at most that of y.
    """
    prefix_sums = {x: tuple(itertools.accumulate(x))
                   for x in itertools.product((0, 1), repeat=n)}
    return Poset((list(prefix_sums),
                  lambda x, y: all(a <= b for a, b in zip(prefix_sums[x], prefix_sums[y]))))


def increasing_functions(n):
    """
    The functions on {0, 1}^n increasing for the dominance order, as triples
    (truth table, maximal points of F^(-1)(0), minimal points of F^(-1)(1)),
    sorted by truth table.
    """
    D = dominance_poset(n)
    points = list(itertools.product((0, 1), repeat=n))
    principal_filter = {x: set(D.principal_order_filter(x)) for x in points}
    upper_covers = {x: D.upper_covers(x) for x in points}
    functions = []
    for minimal in D.antichains_iterator():
        ones = set().union(*(principal_filter[x] for x in minimal))
        maximal = [x for x in points
                   if x not in ones and all(y in ones for y in upper_covers[x])]
        functions.append((tuple(int(x in ones) for x in points),
                          tuple(maximal), tuple(sorted(minimal))))
    return sorted(functions)


increasing_boolean_functions = {}
increasing_boolean_functions_reduced = {}
minimal_points = {}
maximal_points = {}


def _compute(n):
    functions = increasing_functions(n)
    increasing_boolean_functions[n] = [F for F, _, _ in functions]
    # (1, 0, ..., 0) is at position 2^(n-1)
    reduced = [f for f in functions if any(f[0]) and not f[0][2**(n - 1)]]
    increasing_boolean_functions_reduced[n] = [F for F, _, _ in reduced]
    maximal_points[n] = [L0 for _, L0, _ in reduced]
    minimal_points[n] = [L1 for _, _, L1 in reduced]


for _n in range(1, k_max + 1):
    _compute(_n)


# For each n, the number of increasing functions, and of reduced ones.
EXPECTED_COUNTS = {1: (3, 0), 2: (5, 1), 3: (10, 4), 4: (27, 16),
                   5: (119, 91), 6: (1173, 1053), 7: (44315, 43141)}


def self_check(directory="data"):
    """
    Check the number of functions against ``EXPECTED_COUNTS``, and, for each n
    whose files ``Fk-k=n``, ``maxi-k=n`` and ``mini-k=n`` are in ``directory``,
    the functions and their extremal points against them, line by line: one
    truth table, or one comma-separated list of points, per line. Return the
    list of those n; raise ``AssertionError`` on a difference.

    The files are in the directory ``Computation of h/data`` of the commit
    e1c7c3e of the ``sieve_integral`` library.
    """
    for n, expected in EXPECTED_COUNTS.items():
        found = (len(increasing_boolean_functions[n]),
                 len(increasing_boolean_functions_reduced[n]))
        assert found == expected, (
            f"n = {n}: {found[0]} increasing functions, {found[1]} reduced, "
            f"where {expected[0]} and {expected[1]} are expected")

    def spell(points):
        return ",".join("".join(str(i) for i in x) for x in points)

    checked = []
    for n in increasing_boolean_functions:
        files = {name: os.path.join(directory, f"{name}-k={n}")
                 for name in ("Fk", "maxi", "mini")}
        if not all(os.path.exists(path) for path in files.values()):
            continue
        for name, computed in (("Fk", [spell([F]) for F in increasing_boolean_functions[n]]),
                               ("maxi", [spell(L) for L in maximal_points[n]]),
                               ("mini", [spell(L) for L in minimal_points[n]])):
            with open(files[name]) as f:
                stored = f.read().splitlines()
            assert computed == stored, f"n = {n}: differs from {files[name]}"
        checked.append(n)
    return checked
