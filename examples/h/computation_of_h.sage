r"""
Computation of h(α, β), as a script.

Copied from ``Computation of h/computation_of_h.sage`` of the
``sieve_integral`` library (commit 3811724), with the files it reads, also
in this directory: ``IncreasingBooleanFunctions.py``, ``list_infos_ab.npz``
and the sample ``hbar-echantillon.json``. The polytopes are integrated by
the package (``h_bar2``); the rest is the library's. Run from this
directory, since the Boolean function script and the two data files are all
loaded by relative path::

    cd examples/h && sage computation_of_h.sage

or, from a Sage session started here::

    sage: load("computation_of_h.sage")
    sage: h_bar(0.4, 0.6, 1, precision=(50, 14), verbose=True)

Loading this file defines the functions, imports the package from the
repository root ``../..`` (and with it ``DickmanRho`` and ``BuchstabB`` of
``number_theoretic_dde_solutions``, see ``sieve_integral_brion/dde.py``),
loads ``IncreasingBooleanFunctions.py`` (which computes the increasing
Boolean functions at load time, as it does in the notebook), and reads
``list_infos_ab.npz``, which is what ``whichF`` needs. Nothing else runs.

The three example values of the notebook are registered in ``H_EXAMPLES``,
which ``tests/test_h.sage`` collects; running the file directly computes
them.

The library's script is extracted from its notebook ``Computation of
h(alpha, beta).ipynb``, cell for cell. It diverges from the notebook in
these places, and nowhere else:

- the notebook's bare statement cells are gathered into the functions of
  the section "Notebook statement cells" below, each naming the cells it
  comes from, so that loading the file neither launches the multi-hour
  sample computation (cells 47-52) nor opens a plot window (cells 53-58,
  64-65, 68-70); cell 60, which drops the first four entries of the sample,
  is left out: every entry of the sample is a computed point;
- the three example values (cells 35-37) become the callables of
  ``H_EXAMPLES``, computed when the file is run directly;
- empty cells are left out, and a ``# --- cell N ---`` marker names the
  cell each block comes from;
- the integration over the polytopes (cells 17 to 27) is the package's:
  ``h_bar2`` hands every slice of Δ_F to one call of ``integrate_many``,
  which cuts the slices into pieces and integrates them over one pool, a
  slice whose trivial bound fits in 2^-precision being bounded by it
  (``slice_negligible``); ρ and B are computed in the Chebyshev basis, and
  the sum in balls, with 20 more bits than ``h_bar2`` is asked for, its
  precision setting the error of each piece;
- ``proj_Pi`` (cell 4) takes its inequalities from ``pi_inequalities``;
- ``infos_ab`` (cell 8) maps the pairs (F_index, prime) over a pool, through
  ``work_infos_ab``, which projects with PPL directly (``proj_Pi_ieqs``)
  rather than with ``proj_Pi``;
- ``h_bar2`` (cell 32) slices Δ_F only along the intervals of ρ and B that
  the argument reaches on it, using the vertices given by PPL
  (``argument_ranges``, ``meets``);
- ``pi_inequalities`` (cell 4) now allows β ≥ 1/2.

On a slice of Δ_F, the integrand of h is ρ, and B if not prime, each
composed with an affine form which stays in one interval of its
approximant, divided by the product of the coordinates (``h_factors``).
"""

# --- cell 0 ---------------------------------------------------------------

import json
import itertools
import os
import sys
import time
from multiprocessing import Pool as pool
from tqdm import tqdm
from sage.rings.real_arb import RealBall
import numpy as np
import ppl

# --- cell 1 ---------------------------------------------------------------

# The package, from the repository root.
if os.path.abspath("../..") not in sys.path:
    sys.path.insert(0, os.path.abspath("../.."))
from sieve_integral_brion.api import integrate_many
from sieve_integral_brion.dde import BuchstabB, DickmanRho
from sieve_integral_brion.evaluate import NUM_PROCESSORS
from sieve_integral_brion.integrand import ChebyshevAffineFactor, Integrand

# --- cell 2 ---------------------------------------------------------------

load("IncreasingBooleanFunctions.py")

# --- cell 4 ---------------------------------------------------------------

def pi_inequalities(k, F_index, prime=False):
    """
    The inequalities of the polytope Pi_F, describing those tuples
    (α, β, t, s) for which (t, s) is in Δ_F(α, β) (or (α, β, t) with t
    in Δ_F'(α, β) if prime is set to True), as rows [c, a_1, ..., a_n]
    for c + a_1 x_1 + ... + a_n x_n >= 0.  The coordinates are α, β,
    t_1, ..., t_k, then s if not prime, taking care to put (α, β) at
    the beginning (this convention is reused when we later project
    Pi_F).
    """
    ifp = (lambda l: []) if prime else (lambda l: l)

    ieqs = []

    # t_k > b - a
    if k >= 1:
        l=[0, 1, -1] + [0]*(k-1) + [1] + ifp([0])
        ieqs.append(l)
        
    # t_{i+1} < t_i for all 1 <= i <= k-1
    if k >= 2:
        for i in range(1,k):
            l=[0]*(i+2)+[1, -1]+[0]*(k-1-i) + ifp([0])
            ieqs.append(l)

    # b > t_1
    l = [0, 0, 1] + [-1] + [0]*(k-1) + ifp([0])
    ieqs.append(l)

    # s + \sum_j t_j < 1
    # (\sum_j t_j < 1  if prime)
    l = [1, 0, 0] + [-1] * k + ifp([-1])
    ieqs.append(l)

    # if not prime, then s > b
    if not prime:
        l = [0, 0, -1] + [0]*k + [1]
        ieqs.append(l)
    
    Delta_plus = maximal_points[k][F_index]
    for J in Delta_plus:
        l = [-1, 1, 0] + [1-int(i) for i in J] + ifp([1])
        ieqs.append(l)

    Delta_moins = minimal_points[k][F_index]
    for J in Delta_moins:
        l = [0, 0, -1] + [int(i) for i in J] + ifp([0])
        ieqs.append(l)

    # 0 < a
    l = [0, 1, 0] + [0]*k + ifp([0])
    ieqs.append(l)
    # a < b
    l = [0, -1, 1]  + [0]*k + ifp([0])
    ieqs.append(l)
    # a + b < 1 (you can always assume this by symmetry (a, b) -> (1-b, 1-a))
    l = [1, -1, -1] + [0]*k + ifp([0])
    ieqs.append(l)
    return ieqs


def proj_Pi(k, F_index, prime=False):
    """
    Computes the projection on the first two coordinates of the
    polytopes Pi_F defined by those (α, β, t) for which t is in Δ_F(α,
    β) (or Δ_F'(α, β) if prime is set to True).

    Computed using a slow way -- it is kept for historical reasons and
    self-check only. For practical use, call proj_Pi_ieqs instead.
    """
    def prab(x):
        return (x[0], x[1])

    P = Polyhedron(ieqs = pi_inequalities(k, F_index, prime), base_ring = QQ)
    return Polyhedron([prab(v) for v in P.vertices()])


def ppl_polyhedron(ieqs):
    """The PPL polyhedron of the rows ``ieqs`` [c, a_1, ..., a_n], c + a·x >= 0."""
    constraints = ppl.Constraint_System()
    for c, *a in ieqs:
        constraints.insert(ppl.Linear_Expression([int(x) for x in a], int(c)) >= 0)
    return ppl.C_Polyhedron(constraints)

# where (α, β) lies: 0 <= α <= β, α + β <= 1
TRIANGLE_AB = ppl_polyhedron([[0, 1, 0], [0, -1, 1], [1, -1, -1]])

def proj_Pi_ieqs(k, F_index, prime=False):
    """
    The inequalities of ``proj_Pi(k, F_index, prime)``, as rows [c,
    a_α, a_β], or None if it is not full-dimensional; computed with
    PPL directly.
    """
    P = ppl_polyhedron(pi_inequalities(k, F_index, prime))
    P.remove_higher_space_dimensions(2)
    # space_dimension() is now 2, whatever the dimension of P
    if P.affine_dimension() < 2:
        return None
    assert TRIANGLE_AB.contains(P), "Pi_F is not laid out as (α, β, t, [s])"
    constraints = P.minimized_constraints()
    assert all(c.is_inequality() for c in constraints)
    return [[int(c.inhomogeneous_term()), *map(int, c.coefficients())]
            for c in constraints]


def work_testall(l):
    k, F_index, prime = l
    if proj_Pi(k, F_index, prime=prime).is_full_dimensional():
        return F_index
    return None

def all_Pi(k):
    """ Computes the same projection as above, for all F. """
    cp = []
    c = []
    if k not in increasing_boolean_functions_reduced:
        return [[], []]
    worklist = [(k, F_index, False) for F_index in range(len(increasing_boolean_functions_reduced[k]))]
    print(f" k = {k}, c...")
    with pool(7) as p:
        res = p.map(work, worklist)
    c = [P for P in res if P is not None]
    print("   done")

    worklist = [(k, F_index, True) for F_index in range(len(increasing_boolean_functions_reduced[k]))]
    print(f" k = {k}, c...")
    with pool(7) as p:
        res = p.map(work_testall, worklist)
    cp = [P for P in res if P is not None]
    print("   done")
    return [c, cp]

# This should be run once, it takes about 15 minutes.

#Bk_nontriv = {}
#for j in range(8):
#    Bk_nontriv[j] = testall(j)

def affiche(k):
    """
    Plots all polytopes in the (α, β) plane relative to a given k.
    In particular this gives the set of all (α, β) which involves at least one such F.
    """
    G = []
    for F_index in calcul_fonctions_booleennes.Bk_indices_red[k]:
        for p in [True, False]:
            Q = proj_Pi(k, F_index, prime=p)
            if Q.is_full_dimensional():
                G.append(Q.plot(xmin=0, xmax=1, ymin=0, ymax=1))
    return add(G) + plot(x, (x, 0, 1), color="red") + plot(x+1/k, (x, 0, 1.0000000001-1/k), color="red") + plot(2*x, (x, 0, 0.5), color="red")

# --- cell 7 (markdown) ----------------------------------------------------

# What follows will help define a fast function which, given (α, β), returns the list of all F for which Δ_F(α, β) is non-empty.
# In practice this set is quite a bit smaller than the full set of F, so this makes the computation quite faster.
# It requires a precomputation of about half a minute.

# --- cell 8 ---------------------------------------------------------------

def work_infos_ab(task):
    """
    The inequalities of the projection of Pi_F for ``task = (k, F_index, prime)``,
    or None if it is not full-dimensional.
    """
    k, F_index, prime = task
    return proj_Pi_ieqs(k, F_index, prime=prime)

def infos_ab(k, processes=None):
    """
    The inequalities of the full-dimensional projections of the Pi_F, for the
    reduced increasing monotone F of dimension k, prime or not, as
    three arrays: the rows [c, a_α, a_β], and the F_index and the
    prime of each row. The computation is carried out by sending the pairs
    (F_index, prime) to a pool of ``processes`` workers
    (or ``NUM_PROCESSORS`` if ``processes`` is None).
    """
    tasks = [(k, F_index, prime)
             for F_index in range(len(increasing_boolean_functions_reduced[k]))
             for prime in [True, False]]
    with pool(NUM_PROCESSORS if processes is None else processes) as p:
        projections = list(tqdm(p.imap(work_infos_ab, tasks, chunksize=32), total=len(tasks)))
    rows = [(ieq, F_index, prime)
            for (_, F_index, prime), ieqs in zip(tasks, projections) if ieqs is not None
            for ieq in ieqs]
    return [np.array([ieq for ieq, _, _ in rows], dtype=np.int64).reshape((-1, 3)),
            np.array([F_index for _, F_index, _ in rows], dtype=np.int64),
            np.array([prime for _, _, prime in rows], dtype=bool)]

# This should be run once if you haven't done it already. Run the subsequent "ecrit_liste_ab()" to store the result on the disk.
# Takes about half a minute, on seven processes

#list_infos_ab = {}
#for k in increasing_boolean_functions_reduced:
#    list_infos_ab[k] = infos_ab(k)

# --- cell 9 ---------------------------------------------------------------

def ecrit_liste_ab():
    """
    Stores list_infos_ab in list_infos_ab.npz: for each k, the arrays
    coeffs_k (int64, shape (n, 3)), index_k (int64, length n) and
    prime_k (bool, length n).
    """
    global list_infos_ab
    if "list_infos_ab" not in globals():
        return
    arrays = {}
    for k, (coeffs, index, prime) in list_infos_ab.items():
        arrays[f"coeffs_{k}"] = np.asarray(coeffs, dtype=np.int64)
        arrays[f"index_{k}"] = np.asarray(index, dtype=np.int64)
        arrays[f"prime_{k}"] = np.asarray(prime, dtype=bool)
    np.savez_compressed("list_infos_ab.npz", **arrays)

def lit_liste_ab():
    global list_infos_ab
    with np.load("list_infos_ab.npz") as archive:
        ks = sorted({int(name.split("_")[1]) for name in archive.files})
        list_infos_ab = {k: [archive[f"coeffs_{k}"], archive[f"index_{k}"], archive[f"prime_{k}"]]
                         for k in ks}

# --- cell 10 --------------------------------------------------------------

# ecrit_liste_ab()

# --- cell 11 --------------------------------------------------------------

# Having done the computation, we get it back from the disk
lit_liste_ab()

# --- cell 12 --------------------------------------------------------------

def whichF(a, b, k):
    d = ZZ(lcm(a.denominator(), b.denominator()))
    na = ZZ(a * d)
    nb = ZZ(b * d)
    vectest = np.array([d, na, nb], dtype = np.int64).transpose()
    vec_lincomb = np.matmul(list_infos_ab[k][0], vectest)
    vec_indice = np.array(list_infos_ab[k][1], dtype = np.int64)
    vec_prime = np.array(list_infos_ab[k][2], dtype = np.bool)
    vec_excl_indice = vec_indice[vec_lincomb < 0]
    vec_excl_prime = vec_prime[vec_lincomb < 0]
    vec_excl_indice_p0 = np.unique(vec_excl_indice[vec_excl_prime == False])
    vec_excl_indice_p1 = np.unique(vec_excl_indice[vec_excl_prime == True])
    vec_all_p0 = np.unique(vec_indice[vec_prime == False])
    vec_all_p1 = np.unique(vec_indice[vec_prime == True])
    vec_incl_p0 = vec_all_p0[np.logical_not(np.isin(vec_all_p0, vec_excl_indice_p0))]
    vec_incl_p1 = vec_all_p1[np.logical_not(np.isin(vec_all_p1, vec_excl_indice_p1))]
    vec_incl = np.union1d(vec_incl_p0, vec_incl_p1)
    return [vec_incl, np.isin(vec_incl, vec_incl_p0), np.isin(vec_incl, vec_incl_p1)]

# --- cell 15 --------------------------------------------------------------

def domaine(a, b, w, k, F_index, rh=None, om=None, prime=False):

    ifp = (lambda l: []) if prime else (lambda l: l)

    ieqs = []

    eta = b - a

    # t_k > b - a
    if k >= 1:
        l=[-eta] + [0]*(k-1) + [1] + ifp([0])
        ieqs.append(l)
        
    # t_{i+1} < t_i pour tout 1 <= i <= k-1
    if k >= 2:
        for i in range(1,k):
            l=[0]*i+[1, -1]+[0]*(k-1-i) + ifp([0])
            ieqs.append(l)

    # b > t_1
    # si w < b ceci devient w > t_k (c'est la seule inégalité qui change si w < b)
    l = [min(b, w)] + [-1] + [0]*(k-1) + ifp([0])
    ieqs.append(l)

    # s + \sum_j t_j < 1
    # (\sum_j t_j < 1  is prime)
    l = [1] + [-1] * k + ifp([-1])
    ieqs.append(l)

    # si non prime, alors s > b
    if not prime:
        l = [-b] + [0]*k + [1]
        ieqs.append(l)

    if rh is not None:
        # 1 - (t1 + ... + tk) - s < n_majo eta
        # et 1 - (t1 + ... + tk) < n_majo eta si prime
        l=[-1 + rh[1]*eta]+[1]*k + ifp([1])
        ieqs.append(l)
    
        # 1 - (t1 + ... + tk) - s > n_mino a
        # et 1 - (t1 + ... + tk) > n_mino a si prime
        l=[1 - rh[0]*eta] + [-1]*k + ifp([-1])
        ieqs.append(l)

    if om is not None and not prime:
        # s > m_mino b
        l = [-om[0] * b] + [0]*k + [1]
        ieqs.append(l)
        
        # s < m_majo b
        l = [om[1] * b] + [0]*k + [-1]
        ieqs.append(l)
    
    Delta_plus = maximal_points[k][F_index]
    for J in Delta_plus:
        l = [a-1] + [1-int(i) for i in J] + ifp([1])
        ieqs.append(l)

    Delta_moins = minimal_points[k][F_index]
    for J in Delta_moins:
        l = [-b] + [int(i) for i in J] + ifp([0])
        ieqs.append(l)
    
    return(ieqs)


def integer_rows(ieqs):
    """The rows of ``ieqs``, each multiplied by the lcm of its denominators."""
    rows = []
    for row in ieqs:
        row = [QQ(x) for x in row]
        scale = lcm([x.denominator() for x in row])
        rows.append([x * scale for x in row])
    return rows


def argument_ranges(a, b, w, k, F_index, prime=False):
    """
    The ranges, over Δ_F(α, β) (Δ'_F(α, β) if prime is set to True), of
    the argument (1 - t_1 - ... - t_k - s)/(b - a) of ρ, and, if not
    prime, of the argument s/b of B, as pairs (least, largest); or None
    if the polytope is not full-dimensional. The arguments are affine,
    so their extreme values are taken at vertices, which PPL computes
    directly.
    """
    dim = k if prime else k + 1
    P = ppl_polyhedron(integer_rows(domaine(a, b, w, k, F_index, prime=prime)))
    if P.affine_dimension() < dim:
        return None
    vertices = [[QQ(c) / QQ(g.divisor()) for c in g.coefficients()]
                for g in P.minimized_generators() if g.is_point()]
    u = [(1 - sum(v)) / (b - a) for v in vertices]
    if prime:
        return ((min(u), max(u)),)
    s = [v[-1] / b for v in vertices]
    return ((min(u), max(u)), (min(s), max(s)))


def meets(interval, ranges, i):
    """
    Whether the open interval (interval[0], interval[1]) meets the open
    range ranges[i] of argument_ranges. A slice of a full-dimensional
    polytope by an interval of an affine function is full-dimensional if
    and only if they meet.
    """
    if ranges is None:
        return False
    least, largest = ranges[i]
    return interval[0] < largest and least < interval[1]


def reduced_ab(a, b):
    """
    (a, b) over QQ, with a + b <= 1: h_bar(a, b) = h_bar(1 - b, 1 - a), by
    the symmetry d -> n/d on the divisors of n.
    """
    a, b = QQ(a), QQ(b)
    if 1 - a < b:
        a, b = 1 - b, 1 - a
    return a, b

# --- cell 30 --------------------------------------------------------------

def h_bar1(a, b, w, verbose=False, precision=20):
    printifdbg = print if verbose else (lambda *x:None)
    a, b = reduced_ab(a, b)
    w = QQ(w)
    eta = b-a

    K = RealBallField(precision)
    if w <= eta or w < b:
        return K(0)

    # TEST qui ne fonctionne QUE avec w = 1
    Om = BuchstabB(precision = precision)
    Om(max(6, 1/b))

    res = Om(1 + 1/b) - Om(1 + (1 - a)/b)
    printifdbg(f"  première intégrale : {res.endpoints()}")
    return res

# --- cell 32 --------------------------------------------------------------

def h_factors(a, b, rh, om, dim):
    """
    The factors of the integrand on a slice, in the format of
    ``sieve_integral_factors``: ρ((1 - t_1 - ... - t_k
    - s)/(b - a)) on the interval of ``rh``, and, if ``om`` is not None,
    B(s/b) on the interval of ``om``, s being the last of the ``dim``
    coordinates. ``rh`` and ``om`` are entries [start, end, coefficients] of
    ``chebyshev_approximants_list()``; each argument is mapped onto [-1, 1].
    """
    start, end, coefficients = rh
    width = (end - start) * (b - a)
    factors = [(coefficients,
                ((2 - (start + end) * (b - a)) / width,) + (-2 / width,) * dim)]
    if om is not None:
        start, end, coefficients = om
        factors.append((coefficients,
                        (-(start + end) / (end - start),) + (0,) * (dim - 1)
                        + (2 / ((end - start) * b),)))
    return factors


def h_bar2(a, b, w, verbose=False, precision=20, kborne=8, processes=None):
    printifdbg = print if verbose else (lambda *x:None)
    a, b = reduced_ab(a, b)
    w = QQ(w)
    eta = b - a

    K = RealBallField(precision)
    if a == 0:
        return K(0)
    if w <= eta:
        return K(0)

    # rho, B and the sum of the pieces are computed with 20 more bits than
    # the truncations: roughly log_2 of the number of polytopes (of the order
    # of 1e5), plus a few for the intervals of rho and B, and the degree
    working_precision = precision + 20
    Rh = DickmanRho(precision=working_precision, expansion="chebyshev")
    Rh(1/eta)
    Rh_list = [el for el in Rh.chebyshev_approximants_list()
               if el[0] <= floor(1/eta)]
    Om_list = []
    if w >= b:
        Om = BuchstabB(precision=working_precision, expansion="chebyshev")
        Om(max(6, 1/b))
        Om_list = [el for el in Om.chebyshev_approximants_list()
                   if 1 <= el[0] <= 1/b]

    # A slice whose trivial bound fits in 2^-precision is bounded by it, the
    # integrand being non-negative; the others are cut into pieces, all
    # integrated at the end.
    tasks = []
    for k in range(2, kborne):
        F_index_ab = whichF(a, b, k)
        printifdbg(f"k = {k}, {len(F_index_ab[0])} F")
        for F_index, F_p0, F_p1 in zip(*F_index_ab):
            for prime, present in ((True, F_p1), (False, F_p0)):
                if not present:
                    continue
                dim = k if prime else k + 1
                ranges = argument_ranges(a, b, w, k, F_index, prime=prime)
                for rh in Rh_list:
                    if not meets(rh, ranges, 0):
                        continue
                    for om in [None] if prime else Om_list:
                        if om is not None and not meets(om, ranges, 1):
                            continue
                        # integrate_many leaves out the slices of lower
                        # dimension
                        factors = tuple(ChebyshevAffineFactor(tuple(c), form)
                                        for c, form in h_factors(a, b, rh, om, dim))
                        tasks.append((domaine(a, b, w, k, F_index, rh=rh, om=om,
                                              prime=prime),
                                      [], Integrand(factors=factors, nonnegative=True),
                                      {"precision": precision, "slice_negligible": 1}))
    printifdbg(f" {len(tasks)} slices")
    return K(integrate_many(tasks, processes, RealBallField(working_precision), verbose))


# --- cell 33 --------------------------------------------------------------

def tronque_k(a, b, w, kborne=8, precision=20, verbose=False):
    printifdbg = print if verbose else (lambda *x:None)
    a, b = reduced_ab(a, b)
    k_max = 1
    eta = b - a
    K = RealBallField(precision)
    # E2 is a difference that cancels as k0 grows: 20 more bits for it
    KE = RealBallField(precision + 20)
    def jauge_k(k0):
        # an upper bound on the terms k >= k0, as a rational
        if eta > 1/k0:
            return 0
        if b > 2*a:
            return 0
        E1 = max(0, 1/eta-k0)^k0/factorial(k0)^2
        u = (1-a)*(b-a)/a
        E2 = KE.euler_constant().exp() * (1 - u * sum([KE(1/u).log()^m / factorial(m) for m in range(k0)]))
        E3 = 1
        return min(E1, E2.upper().exact_rational(), E3)
    while k_max<kborne and jauge_k(k_max) > 2**(-precision):
        k_max += 1
    erreur_k = jauge_k(k_max)
    printifdbg(f"k<{k_max}")
    printifdbg(f" [la troncation de k induit une erreur {RR(erreur_k)}]")
    # the terms left out are non-negative
    return [k_max, K(erreur_k/2).add_error(erreur_k/2)]


# --- cell 34 --------------------------------------------------------------

def h_bar(a, b, w, verbose=False, precision=(20, 20), kborne=8, processes=None):
    t1 = time.time()
    k_max, erreur_k = tronque_k(a, b, w, kborne, precision[1], verbose)
    hv1 = h_bar1(a, b, w, verbose, precision[0])
    hv2 = h_bar2(a, b, w, verbose, precision[1], k_max, processes)
    val = hv1 + hv2 + erreur_k
    t2 = time.time()
    # (val 1ère intégrale, val 2ème intégrale, erreur de troncation sur k, valeur totale, temps mis)
    return (hv1, hv2, erreur_k, val, round(t2-t1, 3))

# --- cell 38 --------------------------------------------------------------

def abliste(k, num_points=100):
    ablist = []
    while len(ablist) < num_points:
        b = 0.5*sqrt(random())
        a = b*random()
        if b>a and k-1 <= 1/(b-a) < k:
            a = QQ(round(a, 3))
            b = QQ(round(b, 3))
            ablist.append([a, b])
    return ablist

# --- cell 39 --------------------------------------------------------------

def work(p):
    #print(f"calcul de h_bar({p[0]}, {p[1]})")
    # one process: the worker already runs in the pool of ajoute_liste_ab
    r = (p[0], p[1], h_bar(p[0], p[1], 1, precision=(50, 14), processes=1))
    #print(f"  valeur {r[2]}")
    return r

# --- cell 40 --------------------------------------------------------------

def init_liste():
    global M
    M = []
    return
    """
    M = [(0., 0.0001, (RBF(0.), RBF(0.), RBF(0.), RBF(0.), 0)),
         (0., 0.5, (RBF(0.), RBF(0.), RBF(0.), RBF(0.), 0)),
         (0.0001, 0.0001, (RBF(1.), RBF(0.), RBF(0.), RBF(1.), 0)),
         (0.5, 0.5, (RBF(1.), RBF(0.), RBF(0.), RBF(1.), 0))]
    """

# --- cell 41 --------------------------------------------------------------

def ajoute_liste_ab(ablist, journal="hbar-echantillon.journal", processes=None):
    """
    Adds to M the values of h_bar at the points of ablist, computed over a
    pool of ``processes`` workers (NUM_PROCESSORS if None), one point at a
    time. Each value is appended to ``journal`` as soon as it is computed,
    one line per point, flushed to disk; the points already in the journal
    are read back instead, so that an interrupted run resumes where it
    stopped.
    """
    global M
    if "M" not in globals():
        init_liste()
    done = {}
    text = ""
    if os.path.exists(journal):
        with open(journal) as f:
            text = f.read()
        for line in text.splitlines():
            try:
                entry = entry_from_json(json.loads(line))
            except (ValueError, KeyError, TypeError, IndexError):
                continue  # the last line of an interrupted run
            done[entry[0], entry[1]] = entry
    todo = [p for p in ablist if (QQ(p[0]), QQ(p[1])) not in done]
    if todo:
        with open(journal, "a") as f, \
                pool(NUM_PROCESSORS if processes is None else processes) as pp:
            if text and not text.endswith("\n"):
                f.write("\n")
            for entry in pp.imap_unordered(work, todo):
                f.write(json.dumps(entry_to_json(*entry)) + "\n")
                f.flush()
                os.fsync(f.fileno())
                done[QQ(entry[0]), QQ(entry[1])] = entry
    M = M + [done[QQ(a), QQ(b)] for a, b in ablist]

# --- cell 42 --------------------------------------------------------------

def ajoute_liste(k, num_points = 100):
    global M
    if k <= 2:
        return
    if "M" not in globals():
        init_liste()
    ablist = abliste(k, num_points)
    print(ablist)
    ajoute_liste_ab(ablist)

# --- cell 43 --------------------------------------------------------------

def ball_to_json(x):
    """
    The real ball x as a dict, with its midpoint and radius as exact rationals.
    """
    return {"mid": str(x.mid().exact_rational()),
            "rad": str(x.rad().exact_rational()),
            "prec": int(x.parent().precision())}

def ball_from_json(entry):
    """
    Inverse of ball_to_json. add_error rounds the radius outward, so the ball
    returned contains the one that was stored, but may be slightly wider.
    """
    return RealBallField(entry["prec"])(QQ(entry["mid"])).add_error(QQ(entry["rad"]))

def entry_to_json(a, b, values):
    """
    The entry of the sample for h_bar(a, b, 1) = values, as a list for json.
    """
    hv1, hv2, erreur_k, val, seconds = values
    return [str(a), str(b), [ball_to_json(hv1), ball_to_json(hv2), ball_to_json(erreur_k),
                             ball_to_json(val), float(seconds)]]

def entry_from_json(entry):
    """
    Inverse of entry_to_json.
    """
    a, b, (hv1, hv2, erreur_k, val, seconds) = entry
    return (QQ(a), QQ(b), (ball_from_json(hv1), ball_from_json(hv2), ball_from_json(erreur_k),
                           ball_from_json(val), RDF(seconds)))

def ecrit_liste(journal="hbar-echantillon.journal"):
    """
    Stores the sample M in hbar-echantillon.json, one entry per line,
    through a temporary file which replaces it once complete, then removes
    the journal of ajoute_liste_ab.
    """
    global M
    if "M" not in globals():
        return
    description = ("Sample of h_bar(a, b, 1). Each entry is [a, b, [hv1, hv2, erreur_k, val, seconds]], "
                   "as returned by h_bar: a and b are exact rationals, seconds is the computation time, "
                   "and the four other values are real balls {mid, rad, prec}, where mid and rad are "
                   "exact rationals and prec is the precision in bits. "
                   "RealBallField(prec)(QQ(mid)).add_error(QQ(rad)) contains the ball that was stored.")
    entries = [json.dumps(entry_to_json(a, b, values)) for a, b, values in M]
    with open("hbar-echantillon.json.tmp", "w") as f:
        f.write('{"description": ' + json.dumps(description) + ',\n "entries": [\n')
        f.write(",\n".join(entries))
        f.write("\n]}\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace("hbar-echantillon.json.tmp", "hbar-echantillon.json")
    if os.path.exists(journal):
        os.remove(journal)

# --- cell 44 --------------------------------------------------------------

def lit_liste():
    global M
    with open("hbar-echantillon.json") as f:
        entries = json.load(f)["entries"]
    M = [entry_from_json(entry) for entry in entries]

# --- cell 45 --------------------------------------------------------------

def affiche_M():
    global M
    if "M" not in globals():
        raise ValueError("La liste est vide.")
    M_inf = [(u[0], u[1], u[2][3].lower()) for u in M]
    M_sup = [(u[0], u[1], min(1, u[2][3].upper())) for u in M]
    return list_plot3d(M_inf, point_list = True, interpolation_type='linear', color="blue") \
    + list_plot3d(M_sup, point_list = True, interpolation_type='linear', color="red")

# --- cell 46 --------------------------------------------------------------

def abliste_globale(n_grid = 100):
    points = {}
    for i in range(n_grid):
        for j in range(i+1, n_grid+1):
            a, b = QQ(i/n_grid), QQ(j/n_grid)
            if b <= 1/2:
                k = ceil(1/(b-a))
                if k not in points:
                    points[k] = []
                points[k].append((a, b))
    return points

# --- cell 63 --------------------------------------------------------------

def surface_M(e, c, grid=True, opacity=1):
    """
    The surface of e over the sampled (α, β), as triangles coloured by c of
    their mean height, with the opacity given, and with black edges if grid.
    """
    G = []
    for v in Mdic:
        v1 = (v[0], v[1]-1/100) 
        v2 = (v[0]+1/100, v[1])
        if v1 in Mdic and v2 in Mdic:
            ev, ev1, ev2 = [e(Mdic[u]) for u in [v, v1, v2]]
            p1 = (v[0], v[1], ev)
            p2 = (v1[0], v1[1], ev1)
            p3 = (v2[0], v2[1], ev2)
            val = (ev+ev1+ev2)/3
            G.append(polygon3d([p1, p2, p3], color=c(val), opacity=opacity))

            v3 = (v[0]+1/100, v[1]-1/100)
            if v3 in Mdic:
                ev3 = e(Mdic[v3])
                p4 = (v3[0], v3[1], ev3)
                val = (ev1+ev2+ev3)/3
                G.append(polygon3d([p2, p3, p4], color=c(val), opacity=opacity))
                edges = [[p1, p2], [p2, p4], [p4, p3], [p3, p1]]
            else:
                edges = [[p1, p2], [p2, p3], [p3, p1]]
            if grid:
                for l in edges:
                    G.append(line3d(l, color="black"))
    return add(G)


# ==========================================================================
# Notebook statement cells
# ==========================================================================
#
# The notebook's remaining cells are bare statements, run by hand and in
# order. They are collected here as functions, one per group, with the cell
# bodies unchanged; nothing below runs on load.


def echantillon_global():
    """
    Cells 47-52: fill in the sample M over the grid of (α, β), starting
    from the values already stored on disk, and write it back. This is the
    multi-hour computation that produced ``hbar-echantillon.json``.
    """
    global M, pts_glob
    # --- cell 47 ---
    pts_glob = abliste_globale()
    # --- cell 48 ---
    init_liste()
    # --- cell 49 ---
    lit_liste()
    # --- cell 50 ---
    liste_ab_existants = [(u[0], u[1]) for u in M]
    for k in sorted(pts_glob.keys()):
        if k>100:
            break
        print(k)
        pts_new = [ab for ab in pts_glob[k] if ab not in liste_ab_existants]
        ajoute_liste_ab(pts_new)
    # --- cell 52 ---
    ecrit_liste()


def prepare_Mdic():
    """
    Cells 59 and 61: the state the plotting cells below run against.
    """
    global K, M, Mdic
    # --- cell 59 ---
    K = RealBallField(14)
    # --- cell 61 ---
    Mdic = {(u[0], u[1]): u[2] for u in M}


def plot_coupe_beta_demi():
    """Cell 53: the section β = 1/2 of the lower bound."""
    return list_plot([(u[0], u[2][3].lower()) for u in M if u[1] == 1/2])


def plot_nuage_M():
    """
    Cells 54-58: the sample as an interpolated surface, then as point
    clouds of the upper bound, of the lower bound, and of the (α, β)
    themselves.
    """
    from sage.plot.plot3d.shapes2 import Point as Point3d          # cell 55
    return [affiche_M(),                                           # cell 54
            add([Point3d((u[0], u[1], min(1, u[2][3].upper())), color="red")
                 for u in M]),                                     # cell 56
            add([Point3d((u[0], u[1], u[2][3].lower()), color="blue")
                 for u in M]),                                     # cell 57
            list_plot([(u[0], u[1]) for u in M])]                  # cell 58


def compte_fonctions_booleennes():
    """Cell 62: how many reduced increasing Boolean functions there are, per k."""
    return [(k, len(increasing_boolean_functions_reduced[k]))
            for k in increasing_boolean_functions_reduced]


def plot_surface_h(filename=None):
    """
    Cells 64-65, as on the page ``Plot of h(alpha, beta).html``: the
    surface h = 1 - h_bar of the midpoints, shaded by height, with a grid;
    the lower and upper bounds of h, in translucent red and blue; and the
    plane α = β, in translucent grey. With ``filename``, it is saved there
    instead of shown.
    """
    # --- cell 64 ---
    AG = surface_M(lambda v: max(0, 1-v[3].mid()),
                   lambda val: Color(val, 0.5, 0.5))
    AG += surface_M(lambda v: min(1, max(0, 1 - v[3].upper())),
                    lambda val: "red", grid=False, opacity=0.3)
    AG += surface_M(lambda v: min(1, max(0, 1 - v[3].lower())),
                    lambda val: "blue", grid=False, opacity=0.3)
    AG += polygon3d([(0, 0, 0), (1/2, 1/2, 0), (1/2, 1/2, 1), (0, 0, 1)],
                    color="#808080", opacity=0.3)
    # the corners of the frame
    AG += point3d([(0, 0, 0), (1/2, 1/2, 1)], color="white", size=1)
    # --- cell 65 ---
    options = dict(figsize=12, aspect_ratio=[1, 1, 1],
                   axes_labels=["α", "β", "h(α, β)"])
    if filename is None:
        AG.show(viewer="threejs", **options)
    else:
        # online: the page loads three.js from the web, as a standalone file must
        AG.save(filename, **options, online=True,
                page_title="Approximation of the density of integers having a localized divisor")
    return AG


def plots_diagnostiques():
    """
    Cells 68-70: the computation time per (α, β), the radius of the
    returned ball, and the k-truncation error.
    """
    from sage.plot.plot3d.shapes2 import Point as Point3d
    # --- cell 68 ---
    g_temps = add([Point3d((u[0], u[1], (u[2][4]).log()), size=3, marker=",",
                           color=(lambda x: Color(x,x,x))(1-((u[2][4]).log()+5.9)/14.5))
                   for u in M if u[2][4]>0.00001])
    g_temps.show(axes_labels = ["α", "β", "log(t)"], aspect_ratio = [1, 1, 1/25])
    # --- cell 69 ---
    g_rayon = add([Point3d((u[0], u[1], u[2][3].rad())) for u in M])
    # --- cell 70 ---
    g_erreur_k = add([Point3d((u[0], u[1], u[2][2])) for u in M])
    return [g_temps, g_rayon, g_erreur_k]


def compte_F_en_un_point():
    """
    Cell 72: how many pairs (F, prime) have a non-empty Δ at the single
    point (α, β) = (0.4, 0.46).
    """
    c = 0
    for k in increasing_boolean_functions_reduced:
        for F_index in tqdm(range(len(increasing_boolean_functions_reduced[k]))):
            for p in [True, False]:
                Q = proj_Pi(k, F_index, prime=p)
                if Q.is_full_dimensional() and (4/10, 46/100) in Q:
                    c += 1
    return c


def compte_F_par_point():
    """Cell 73: the same count, at every sampled (α, β) of ``Mdic``."""
    nb_int = {}
    for k in increasing_boolean_functions_reduced:
        for F_index in tqdm(increasing_boolean_functions_reduced[k]):
            for p in [True, False]:
                L = proj_Pi(k, F_index, prime=p).render_points_2d()
                if len(L)>0:
                    P = Polyhedron(list(L)[0])
                    for v in Mdic:
                        if v not in P:
                            continue
                        if v not in nb_int:
                            nb_int[v] = 1
                        else:
                            nb_int[v] = nb_int[v] + 1
    return nb_int


# ==========================================================================
# The notebook's three example values (cells 35-37)
# ==========================================================================

def test_h_04_06(precision=(50, 14), verbose=True):
    return h_bar(0.4, 0.6, 1, precision=precision, verbose=verbose)


def test_h_1over6_1over2(precision=(50, 20), verbose=True):
    return h_bar(1/6, 1/2, 1, precision=precision, verbose=verbose)


def test_h_045_05(precision=(50, 14), verbose=False, kborne=8):
    return h_bar(0.45, 0.5, 1, precision=precision, verbose=verbose,
                 kborne=kborne)


H_EXAMPLES = {
    "h/0.4-0.6": test_h_04_06,
    "h/1over6-1over2": test_h_1over6_1over2,
    "h/0.45-0.5": test_h_045_05,
}


# Running this file directly computes every example above. ``__name__`` is
# "__main__" both when a .sage file is run as a script and when it is
# ``load``ed into a session, so it cannot tell the two apart; ``sys.argv[0]``
# names the preparsed script only in the first case.
import os as _os
import sys as _sys

if _os.path.basename(_sys.argv[0]).startswith("computation_of_h."):
    for _name, _test in H_EXAMPLES.items():
        print(_name, "=", _test())
