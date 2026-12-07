# distutils: libraries = flint
r"""
The vertex cones of a rescaled polytope and its volume, on integers of
FLINT and balls of Arb.

:func:`rescaled_cones` returns what
:func:`~sieve_integral_brion.geometry.vertex_cones` followed by
:func:`~sieve_integral_brion.geometry.generator_table` return, in the same
order, and :func:`volume_ball` a ball containing the value of
:func:`~sieve_integral_brion.geometry.brion_volume`.

Let `P` be a polytope and `c_j` the centres. For an edge of `P` along the
primitive integer vector `u`, the corresponding edge of the rescaled
polytope `P' = \{s : (c_1 s_1, \ldots, c_d s_d) \in P\}` is along `(W_1
u_1, \ldots, W_d u_d)`, where `W_j = w/c_j` and `w` is the least common
multiple of the numerators of the `c_j`. This vector is `\gamma_u` times a
primitive one, `g_u`. The entries of `g_u` are much larger than those of
`u`, so that the edges are compared on the vectors `u`, each `g_u` is
computed once, and the determinants of the cones come from

.. MATH::

    \det(g_u)_{u \in C} = \frac{W_1 \cdots W_k}{\prod_{u \in C} \gamma_u}
    \det(u)_{u \in C}.

EXAMPLES:

The rectangle `[1, 2] \times [1, 3]`, with centres `(3/2, 2)`::

    sage: from sieve_integral_brion._cones import rescaled_cones, volume_ball
    sage: box = Polyhedron(vertices=[(1, 1), (2, 1), (1, 3), (2, 3)])
    sage: vertices, generators, cones = rescaled_cones(
    ....:     box.vertices_list(), box.inequalities_list(), (3/2, 2), 2)
    sage: vertices
    [(2/3, 1/2), (2/3, 3/2), (4/3, 1/2), (4/3, 3/2)]
    sage: generators
    [(0, 1), (1, 0)]
    sage: cones
    [(0, ((0, 1), (1, 1)), 1),
     (1, ((0, -1), (1, 1)), 1),
     (2, ((1, -1), (0, 1)), 1),
     (3, ((1, -1), (0, -1)), 1)]
    sage: volume_ball(vertices, generators, cones, 2).overlaps(RBF(2/3))
    True

AUTHORS:

- Sary Drappeau

AI DISCLOSURE:

Claude Opus 5.5 wrote this module.
"""
import random

from sage.arith.misc import factorial
from sage.libs.flint.arb cimport *
from sage.libs.flint.fmpz cimport *
from sage.libs.flint.fmpz_mat cimport fmpz_mat_clear, fmpz_mat_det, fmpz_mat_init
from sage.libs.flint.fmpz_mat_macros cimport fmpz_mat_entry
from sage.libs.flint.fmpz_vec cimport *
from sage.libs.flint.types cimport fmpz, fmpz_mat_t, fmpz_t
from sage.libs.gmp.mpq cimport mpq_denref, mpq_numref
from sage.rings.integer cimport Integer
from sage.rings.rational cimport Rational
from sage.rings.rational_field import QQ
from sage.rings.real_arb cimport RealBall
from sage.rings.real_arb import RealBallField

from sieve_integral_brion.geometry import pulling

# the volume is computed at these precisions in turn, until its ball has
# VOLUME_BITS correct bits
VOLUME_PRECISIONS = (64, 128, 256, 512, 1024, 2048, 4096)
VOLUME_BITS = 32


cdef class Table:
    r"""
    A table of integers of FLINT, zero at first, freed with the object.
    """
    cdef fmpz * entries
    cdef Py_ssize_t rows, columns

    def __cinit__(self, Py_ssize_t rows, Py_ssize_t columns=1):
        self.rows, self.columns = rows, columns
        self.entries = _fmpz_vec_init(rows * columns)

    def __dealloc__(self):
        _fmpz_vec_clear(self.entries, self.rows * self.columns)

    cdef fmpz * row(self, Py_ssize_t i) noexcept:
        return self.entries + i * self.columns


cdef Rational rational(x):
    return <Rational> x if type(x) is Rational else <Rational> QQ(x)


cdef Integer integer(const fmpz * x):
    cdef Integer z = Integer.__new__(Integer)
    fmpz_get_mpz(z.value, x)
    return z


cdef tuple integers(const fmpz * row, Py_ssize_t size):
    return tuple([integer(row + t) for t in range(size)])


cdef tuple integer_rows(rows, Py_ssize_t columns):
    r"""
    Return the table of the rational vectors ``rows``, each multiplied by
    the least common multiple of its denominators, and these multiples.
    """
    cdef Table table = Table(len(rows), columns), scales = Table(len(rows)), x = Table(1)
    cdef fmpz * d = x.row(0)
    cdef Py_ssize_t i, t
    cdef list row
    for i in range(table.rows):
        row = [rational(c) for c in rows[i]]
        fmpz_one(scales.row(i))
        for t in range(columns):
            fmpz_set_mpz(d, mpq_denref((<Rational> row[t]).value))
            fmpz_lcm(scales.row(i), scales.row(i), d)
        for t in range(columns):
            fmpz_set_mpz(d, mpq_denref((<Rational> row[t]).value))
            fmpz_divexact(d, scales.row(i), d)
            fmpz_set_mpz(table.row(i) + t, mpq_numref((<Rational> row[t]).value))
            fmpz_mul(table.row(i) + t, table.row(i) + t, d)
    return table, scales


cdef list edge_list(Table facets, Table on, Py_ssize_t k):
    r"""
    Return the pairs `(i, j)`, `i < j`, of vertices joined by an edge: see
    :func:`~sieve_integral_brion.geometry.vertex_neighbours`, where
    ``facets`` and ``on`` have the same meaning.
    """
    cdef Table x = Table(3)
    cdef fmpz * common = x.row(0)
    cdef fmpz * face = x.row(1)
    cdef fmpz * everything = x.row(2)
    cdef Py_ssize_t i, j, h
    cdef list edges = []
    fmpz_one_2exp(everything, facets.rows)
    fmpz_sub_ui(everything, everything, 1)
    for i in range(facets.rows):
        for j in range(i + 1, facets.rows):
            fmpz_and(common, facets.row(i), facets.row(j))
            if <Py_ssize_t> fmpz_popcnt(common) < k - 1:
                continue
            fmpz_set(face, everything)
            for h in range(on.rows):
                if fmpz_tstbit(common, h):
                    fmpz_and(face, face, on.row(h))
            if fmpz_popcnt(face) == 2:      # the vertices i and j
                edges.append((i, j))
    return edges


cdef void determinant(fmpz_t det, Table U, list edges, Py_ssize_t k):
    # det = |det| of the first k entries of the rows ``edges`` of U
    cdef fmpz_mat_t a
    cdef Py_ssize_t s, t, e
    fmpz_mat_init(a, k, k)
    for s in range(k):
        e = edges[s]
        for t in range(k):
            fmpz_set(fmpz_mat_entry(a, s, t), U.row(e) + t)
    fmpz_mat_det(det, a)
    fmpz_abs(det, det)
    fmpz_mat_clear(a)


def rescaled_cones(vertices, inequalities, centres, Py_ssize_t k):
    r"""
    Return the vertices of the rescaled polytope `P'`, the rays up to sign of
    the simplicial cones which triangulate its vertex cones, and these cones.

    INPUT:

    - ``vertices``, ``inequalities`` -- those of a polytope `P`, as given by
      ``vertices_list`` and ``inequalities_list``.

    - ``centres`` -- the `d` positive rational numbers `c_j`.

    - ``k`` -- the dimension of `P`: `d`, or `d - 1` if `P` lies on `\sum_j
      t_j = 1`.

    OUTPUT: a triple ``(vertices, generators, cones)``, the first as returned
    by :func:`~sieve_integral_brion.geometry.vertex_cones`, the others by
    :func:`~sieve_integral_brion.geometry.generator_table`.

    EXAMPLES:

    The apex of a pyramid over a square has two cones::

        sage: from sieve_integral_brion._cones import rescaled_cones
        sage: from sieve_integral_brion.geometry import generator_table, vertex_cones
        sage: P = Polyhedron(vertices=[(1, 1, 1), (3, 1, 1), (1, 3, 1), (3, 3, 1), (2, 2, 4)])
        sage: centres = (2, 2, 5/2)
        sage: vertices, generators, cones = rescaled_cones(
        ....:     P.vertices_list(), P.inequalities_list(), centres, 3)
        sage: [cone[0] for cone in cones]
        [0, 1, 2, 2, 3, 4]
        sage: expected = vertex_cones(P, centres, False)
        sage: vertices == expected[0], (generators, cones) == generator_table(expected[1])
        (True, True)
    """
    cdef Py_ssize_t n = len(vertices), m = len(inequalities), d = len(centres)
    cdef Py_ssize_t i, j, h, e, p, t
    cdef int sign
    cdef Table M, D, A, W, facets = Table(n), on = Table(m), U, g = Table(d), contents
    cdef Table x = Table(3)
    cdef fmpz * a = x.row(0)
    cdef fmpz * b = x.row(1)
    cdef fmpz * scale = x.row(2)
    cdef fmpz * u
    centres = [rational(c) for c in centres]
    M, D = integer_rows(vertices, d)            # the vertex i is M_i / D_i
    A, _ = integer_rows(inequalities, d + 1)
    W, _ = integer_rows([[1 / c for c in centres]], d)
    fmpz_one(scale)                             # W_1 ... W_k
    for t in range(k):
        fmpz_mul(scale, scale, W.row(0) + t)

    # the facets through each vertex, and the vertices on each facet, as bits,
    # as facets and on in geometry.vertex_neighbours
    for i in range(n):
        for h in range(m):
            _fmpz_vec_dot(a, A.row(h) + 1, M.row(i), d)
            fmpz_addmul(a, A.row(h), D.row(i))
            if fmpz_is_zero(a):
                fmpz_setbit(facets.row(i), h)
                fmpz_setbit(on.row(h), i)

    # U_e is the primitive vector along the edge e whose first non-zero entry
    # is positive; rays[i] holds, for each edge e at the vertex i, (e, sign,
    # j), j being its other end and sign * U_e going from i to j
    # (geometry.vertex_cones takes the primitive vectors after the rescaling,
    # and geometry.generator_table chooses their sign in the same way)
    edges = edge_list(facets, on, k)
    U = Table(len(edges), d)
    rays = [[] for _ in range(n)]
    for e, (i, j) in enumerate(edges):
        u = U.row(e)
        _fmpz_vec_scalar_mul_fmpz(u, M.row(j), d, D.row(i))
        _fmpz_vec_scalar_submul_fmpz(u, M.row(i), d, D.row(j))
        t = 0
        while fmpz_is_zero(u + t):
            t += 1
        sign = fmpz_sgn(u + t)
        _fmpz_vec_content(a, u, d)
        if sign < 0:
            fmpz_neg(a, a)
        _fmpz_vec_scalar_divexact_fmpz(u, u, d, a)
        rays[i].append((e, sign, j))
        rays[j].append((e, -sign, i))

    # the rays of the simplicial cones
    simplices = []
    for i in range(n):
        if len(rays[i]) == k:
            simplices.append((i, rays[i]))
            continue
        # as in geometry.vertex_cones, on the rays before their rescaling, which
        # does not change the ranks
        cone_facets = {frozenset([r for r, (_, _, j) in enumerate(rays[i])
                                  if fmpz_tstbit(on.row(h), j)])
                       for h in range(m) if fmpz_tstbit(facets.row(i), h)}
        rows = [integers(U.row(e), k) for e, _, _ in rays[i]]
        for simplex in pulling(frozenset(range(len(rows))), k, cone_facets, rows, {}):
            simplices.append((i, [rays[i][r] for r in sorted(simplex)]))

    # the generators g_u and their gamma_u, in the order of the cones which
    # use them, and the cones: geometry.generator_table numbers the generators
    # in the same order, and geometry.vertex_cones computes the determinants
    # by int_det on the rescaled rays
    generators, cones = [], []
    contents = Table(len(edges))
    position = {}                               # u -> the position of g_u
    generator = [None] * len(edges)             # e -> the same for u = U_e
    for i, simplex in simplices:
        fmpz_one(b)                             # the product of the gamma_u
        for e, _, _ in simplex:
            if generator[e] is None:
                p = position.setdefault(integers(U.row(e), d), len(generators))
                generator[e] = p
                if p == len(generators):
                    for t in range(d):
                        fmpz_mul(g.row(t), U.row(e) + t, W.row(0) + t)
                    _fmpz_vec_content(contents.row(p), g.row(0), d)
                    _fmpz_vec_scalar_divexact_fmpz(g.row(0), g.row(0), d, contents.row(p))
                    generators.append(integers(g.row(0), d))
            fmpz_mul(b, b, contents.row(generator[e]))
        determinant(a, U, [e for e, _, _ in simplex], k)
        fmpz_mul(a, a, scale)
        fmpz_divexact(a, a, b)
        cones.append((i, tuple([(generator[e], sign) for e, sign, _ in simplex]), integer(a)))
    vertices = [tuple([rational(c) / s for c, s in zip(v, centres)]) for v in vertices]
    return vertices, generators, cones


def volume_ball(vertices, generators, cones, Py_ssize_t k, seed=1):
    r"""
    Return a ball containing the volume of the rescaled polytope `P'`, of
    relative radius at most `2^{-32}`.

    The formula is that of
    :func:`~sieve_integral_brion.geometry.brion_volume` for the
    translate `P' - (1, \ldots, 1)`: there is less cancellation, since
    `P'` is centered around `(1, \ldots, 1)` (the terms in the Brion
    formula tend to be smaller). The precision is doubled until the
    radius is small enough. If the ball of a term of negative degree
    does not contain `0`, the cones are wrong, and ``ArithmeticError``
    is raised.

    INPUT:

    - ``vertices``, ``generators``, ``cones`` -- as returned by
      :func:`rescaled_cones`.

    - ``k`` -- the dimension of the polytope.

    - ``seed`` (default: 1) -- the seed of the draw of `\lambda`.

    EXAMPLES::

        sage: from sieve_integral_brion._cones import rescaled_cones, volume_ball
        sage: P = polytopes.cross_polytope(3) + vector((2, 3, 5))
        sage: data = rescaled_cones(P.vertices_list(), P.inequalities_list(), (2, 3, 5), 3)
        sage: volume = volume_ball(*data, 3)
        sage: volume.contains_exact(P.volume() / 30), volume.rad() < 2^-31 * P.volume() / 30
        (True, True)

    The cones of a single vertex fail the test::

        sage: vertices, generators, cones = data
        sage: volume_ball(vertices, generators, cones[:2], 3)
        Traceback (most recent call last):
        ...
        ArithmeticError: the cones fail Brion's formula
    """
    cdef Py_ssize_t t, p, prec
    cdef Table G = Table(len(generators), k), lam = Table(k), slopes = Table(len(generators))
    cdef Table x = Table(2)
    cdef Rational c
    cdef RealBall ell, y, term
    for p in range(G.rows):
        for t in range(k):
            fmpz_set_mpz(G.row(p) + t, (<Integer?> generators[p][t]).value)
    rng = random.Random(seed)
    while True:
        for t in range(k):
            fmpz_set_si(lam.row(t), rng.randint(-1000, 1000))
        for p in range(G.rows):
            _fmpz_vec_dot(slopes.row(p), lam.row(0), G.row(p), k)
        if not any([fmpz_is_zero(slopes.row(p)) for p in range(G.rows)]):
            break
    for prec in VOLUME_PRECISIONS:
        field = RealBallField(prec)
        inverses = [1 / field(integer(slopes.row(p))) for p in range(G.rows)]
        ells = []
        for vertex in vertices:
            # - <lambda, v - (1, ..., 1)>
            ell, y = RealBall(field), RealBall(field)
            for t in range(k):
                c = vertex[t]
                fmpz_set_mpz(x.row(0), mpq_numref(c.value))
                fmpz_set_mpz(x.row(1), mpq_denref(c.value))
                fmpz_sub(x.row(0), x.row(1), x.row(0))
                arb_fmpz_div_fmpz(y.value, x.row(0), x.row(1), prec)
                arb_addmul_fmpz(ell.value, y.value, lam.row(t), prec)
            ells.append(ell)
        # the terms of degree -k, ..., 0 in z
        sums = [RealBall(field) for _ in range(k + 1)]
        for i, rays, det in cones:
            term, ell = RealBall(field, det), ells[i]
            for p, sign in rays:
                arb_mul(term.value, term.value, (<RealBall> inverses[p]).value, prec)
                if sign < 0:
                    arb_neg(term.value, term.value)
            for y in sums:
                arb_add(y.value, y.value, term.value, prec)
                arb_mul(term.value, term.value, ell.value, prec)
        if not all([y.contains_zero() for y in sums[:k]]):
            raise ArithmeticError("the cones fail Brion's formula")
        y = sums[k] / factorial(k)
        if arb_rel_accuracy_bits(y.value) >= VOLUME_BITS:
            return y
    raise ArithmeticError(f"the volume is not known to {VOLUME_BITS} bits: {y}")
