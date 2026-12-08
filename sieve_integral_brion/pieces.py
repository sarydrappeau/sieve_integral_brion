r"""
Preparation of a piece of a polytope for the radial Brion sum: rescaling
of its coordinates, data of its weight, degree of the rule and bound on its
error (or its trivial bound).

The coordinates of the piece `P` are divided by the centres `c_j =
(t_j^- + t_j^+)/2` of their ranges `[t_j^-, t_j^+]` on `P`, so that
`t_j \in [1 - \rho_j, 1 + \rho_j]` on the rescaled piece `P'`, with
`\rho_j = (t_j^+ - t_j^-)/(t_j^+ + t_j^-)`. During the treatment of
singular nodes, it may also be rescaled around other centres `c_j \in
(t_j^-, t_j^+)`, in which case `\rho_j = \max(t_j^+ - c_j, c_j -
t_j^-)/c_j`. The integral of `W(t) dt_1 \cdots dt_k/(t_1 \cdots t_d)`
over `P` is then `\kappa \int_\Delta G`, where `\kappa = 1` if `P` is
full-dimensional and `\kappa = 1/c_d` if it lies on `\sum_j t_j = 1`
(Section 3.2 of ``mathematics/radial-brion.pdf``).

Let `\tau` be the rate of
:func:`~sieve_integral_brion.chebyshev.chebyshev_inverse_rate` for `\rho =
\max_j \rho_j`, and `E^{(e)}_M` the `\ell^1` tail beyond the degree `M` of
the Chebyshev series of `(1 + \eta u)^{-e}`, `\eta = 2\tau/(1 + \tau^2)`
(Section 2.5 ibid.). For the weight `\Phi(L(t)) Q(\psi(t)/t_s)` of
:mod:`~sieve_integral_brion.integrand`, `Q(y) = \sum_{n=0}^D q_n y^n`, our
algorithm uses a positive cubature rule exact in degree `N \geq D` to
compute `\int_\Delta G`. This induces an absolute error at most

.. MATH::

    2 \operatorname{vol}(P') \sup_{P'} |\Phi(L)| \sum_{n=0}^D w_n E^{(d+n)}_{N-n},
    \qquad w_n = |q_n| \binom{d + n - 1}{n} \sup_{P'} |\psi|^n

(Theorem 3.4 there; when `Q` is absent, take `w = (1)` and `D = 0`).

Each piece aims at an error at most `b = 2^{-p}` (Section 4.5 there):
``SHARE_TRUNCATION`` `\cdot b` for this bound, which determines `N`;
``SHARE_COEFFICIENTS`` `\cdot b` for the coefficients left out of the series
of the weight, their radii being accounted for on top; and a target of
``SHARE_EVALUATION`` `\cdot b` for the radii of the rescaled values at the
nodes. If the trivial bound `\kappa \operatorname{vol}(P') \sup_{P'} |W| /
\prod_j (1 - \rho_j)` is below ``NEGLIGIBLE`` `\cdot b`, we replace the
piece by an instance of :class:`Trivial` recording the trivial bound.
In these bounds, `\operatorname{vol}(P')` is replaced by the upper end of a
ball which contains it (:func:`~sieve_integral_brion._cones.volume_ball`).

The work load is estimated (``PreparedPiece.work``) so as to optimize the
choice of ratios driving the splitting of the polytope's pieces before
integration.

EXAMPLES:

An integral from Chen's second example (Section 2.5.1 of
arXiv:2606.30428), on `P = \{1 < t_3 < t_2 - 1 < 3 - 10 t_1 < 2\}`, at 30
bits. The coordinates range over `[1/10, 1/5]`, `[2, 3]` and `[1, 2]`, so
that `\rho = (1/3, 1/5, 1/3)`, and the rate is `\tau = 3 - 2\sqrt 2`
rounded up to `8` bits. The volume of `P'`, that of `P` divided by the
product of the centres, is bounded from above::

    sage: from sieve_integral_brion.pieces import prepare_piece
    sage: P = Polyhedron(ieqs=[(-1, 0, 0, 1), (-1, 0, 1, -1), (4, -10, -1, 0), (-1, 10, 0, 0)])
    sage: piece = prepare_piece(P, False, 30)
    sage: piece.centres, piece.rate
    ((3/20, 5/2, 3/2), 11/64)
    sage: 1 <= piece.volume * prod(piece.centres) / P.volume() <= 1 + 2^-30
    True
    sage: piece.degree == 2 * min(piece.config.ms) - 1, piece.error <= 59/64 * 2^-30
    (True, True)

A thin box is negligible: its trivial bound is `2^{-40}`, up to the bound on
the volume, and the plain integrand is non-negative::

    sage: thin = Polyhedron(vertices=[(1, 1), (1 + 2^-40, 1), (1, 2), (1 + 2^-40, 2)])
    sage: piece = prepare_piece(thin, False, 20)
    sage: piece.centre == piece.radius, 1 <= 2 * piece.radius / 2^-40 <= 1 + 2^-30
    (True, True)

With the weight `t_1 - 3/2`, of either sign, the trivial bound is `2^{-40}`
times `\sup |t_1 - 3/2| = 1/2`::

    sage: from sieve_integral_brion.integrand import Integrand
    sage: t1, t2 = QQ["t1, t2"].gens()
    sage: piece = prepare_piece(thin, False, 20, Integrand(t1 - 3/2))
    sage: piece.centre, 1 <= 2 * piece.radius / 2^-40 <= 1 + 2^-30
    (0, True)

AUTHORS:

- Sary Drappeau

AI DISCLOSURE:

Claude Opus 5.5 wrote this module, from a prototype it had written for the
``sieve_integral`` library.
"""
from dataclasses import dataclass
from functools import lru_cache

from sage.arith.misc import factorial
from sage.misc.misc_c import prod
from sage.rings.rational_field import QQ

from ._loader import load_compiled
from .chebyshev import chebyshev_inverse_powers, chebyshev_inverse_rate
from .geometry import bad_pairs
from .integrand import Integrand, recentred_weight, weight_structure
from .rules import choose_config

_cones = load_compiled("_cones")

# the shares of the requested precision b of a piece: the Chebyshev
# coefficients truncated off from the weight, and the target for the
# radii of the values G(x) at the nodes; the truncation bound takes
# the rest
SHARE_COEFFICIENTS = QQ(1) / 16
SHARE_EVALUATION = QQ(1) / 64
SHARE_TRUNCATION = 1 - SHARE_COEFFICIENTS - SHARE_EVALUATION

# a piece whose trivial bound is below this fraction of b is replaced by it
NEGLIGIBLE = QQ(2)**-10

# the binary digits of the rate tau
RATE_BITS = 8

# the highest degree of the rule
MAX_DEGREE = 2047

# the integrand 1/(t_1 ... t_d)
PLAIN = Integrand(nonnegative=True)


class DegreeTooHigh(ArithmeticError):
    r"""
    No degree of the rule up to ``MAX_DEGREE`` meets the target.
    """


@dataclass(frozen=True)
class Trivial:
    r"""
    A piece replaced by its trivial bound: its integral lies within
    ``radius`` of ``centre``, two rational numbers.
    """
    centre: object
    radius: object


@dataclass(frozen=True)
class PreparedPiece:
    r"""
    A piece prepared for the radial Brion sum.

    - ``centres`` -- the `c_j`.

    - ``shift`` -- `\sigma`, `0` if the piece is full-dimensional, `1` if it
      lies on `\sum_j t_j = 1`.

    - ``prefactor`` -- `\kappa`.

    - ``volume`` -- an upper bound on `\operatorname{vol}(P')`, at most `1 +
      2^{-30}` times as large.

    - ``rate`` -- `\tau`.

    - ``vertices``, ``generators``, ``cones`` -- the data of
      :class:`~sieve_integral_brion._brion_sum.BrionSum` for `P'`
      (:func:`~sieve_integral_brion._cones.rescaled_cones`).

    - ``degree`` -- the degree `N` of the rule.

    - ``config`` -- the :class:`~sieve_integral_brion.rules.RuleConfig` of
      the rule (:func:`~sieve_integral_brion.rules.choose_config`): its
      order and numbers of nodes. Another configuration with at least as
      many nodes in each direction keeps the bound ``error``.

    - ``error`` -- the bound on the error of `\kappa` times the rule, a
      rational number which is the sum of: the bound coming from
      truncation of the Chebyshev series for inverse powers using
      exactness of the rule in degree `N`, and a bound on the error
      coming from an additional truncation of high-degree coefficients
      (having small values) and the radii of all coefficients.

    - ``tolerance_exponent`` -- the integer `e`: the values at the nodes
      are to have radii at most `2^e`.

    - ``precision`` -- the integer `p` of the budget `2^{-p}`.

    - ``weights`` -- the `w_n` of the truncation bound, times `2 \kappa
      \operatorname{vol}(P') \sup_{P'} |\Phi(L)|`.

    - ``exponents``, ``slopes``, ``derivatives``, ``ratio`` -- the data of
      the weight for :class:`~sieve_integral_brion._brion_sum.BrionSum`
      (:func:`~sieve_integral_brion.integrand.weight_structure`).
    """
    centres: tuple
    shift: int
    prefactor: object
    volume: object
    rate: object
    vertices: tuple
    generators: tuple
    cones: tuple
    degree: int
    config: object
    error: object
    tolerance_exponent: int
    precision: int
    weights: tuple
    exponents: tuple
    slopes: object
    derivatives: tuple
    ratio: object

    @property
    def node_work(self):
        r"""
        The estimated work of the radial Brion sum at one node, in
        operations on balls.
        """
        d, V, rank = len(self.centres), len(self.vertices), len(self.cones[0][1])
        forms = len(self.exponents[0])
        terms = 1 if self.ratio is None else len(self.ratio[0])
        M = len(self.exponents) * terms
        return (len(self.generators) * (d + 2 + forms) + V * (d + 30)
                + len(self.cones) * (rank + 1 + M * (1 + rank * (forms + 1)))
                + V * M * (2 + terms))

    @property
    def work(self):
        r"""
        The estimated work of the radial Brion sum over the rule.

        EXAMPLES::

            sage: from sieve_integral_brion.pieces import prepare_piece
            sage: box = Polyhedron(vertices=[(1, 1), (2, 1), (1, 3), (2, 3)])
            sage: piece = prepare_piece(box, False, 40)
            sage: piece.config.ms, piece.node_work, piece.work
            ((13,), 172, 2236)
        """
        return prod(self.config.ms) * self.node_work


@lru_cache(maxsize=None)
def inverse_power_tails(rate, power, size):
    r"""
    Return the tails `E^{(e)}_M` for `e \leq` ``power`` and `-1 \leq M <`
    ``size``, see Section 2.5 of ``mathematics/radial-brion.pdf``. In
    the returned tuple of tails, the value `E^{(e)}_M` is located at
    the position `M + 1` of the row `e` (``tails[e][M + 1]``).

    `E^{(e)}_{-1}` is the whole mass `(1 - \eta)^{-e}`. The computation is
    exact (:func:`~sieve_integral_brion.chebyshev.chebyshev_inverse_powers`).

    EXAMPLES:

    For `\tau = 1/3`, `E^{(1)}_M = (5/4) \, 3^{-M}`::

        sage: from sieve_integral_brion.pieces import inverse_power_tails
        sage: inverse_power_tails(1/3, 1, 4)[1]
        (5/2, 5/4, 5/12, 5/36, 5/108)
    """
    coefficients = chebyshev_inverse_powers(rate, power, size)
    mass = (1 + rate**2) / (1 - rate)**2
    tails = []
    for e in range(power + 1):
        row = [mass**e]
        for c in coefficients[e]:
            row.append(row[-1] - abs(c))
        tails.append(tuple(row))
    return tuple(tails)


def truncation_bound(d, rate, N, weights):
    r"""
    Return `\sum_n w_n E^{(d+n)}_{N-n}`, for the weights `w_n` of
    ``weights``.

    See Theorem 3.4 of ``mathematics/radial-brion.pdf``.

    EXAMPLES::

        sage: from sieve_integral_brion.pieces import truncation_bound, inverse_power_tails
        sage: truncation_bound(1, 1/3, 2, [1]) == 5/4 * 3^-2
        True
        sage: tails = inverse_power_tails(1/3, 2, 32)
        sage: truncation_bound(1, 1/3, 2, [1, 3]) == tails[1][3] + 3 * tails[2][2]
        True
    """
    # a power of two of coefficients, for the cache
    size = 32
    while size <= N:
        size *= 2
    tails = inverse_power_tails(rate, d + len(weights) - 1, size)
    return sum((w * tails[d + n][max(N - n, -1) + 1] for n, w in enumerate(weights) if w),
               QQ(0))


def least_degree(d, rate, weights, target):
    r"""
    Return the least degree `N \geq D`, `D + 1` the length of ``weights``,
    whose :func:`truncation_bound` is at most ``target``, or raise
    :class:`DegreeTooHigh` if it is above ``MAX_DEGREE``.

    EXAMPLES:

    The least `N` with `(5/4) \, 3^{-N} \leq 10^{-3}`::

        sage: from sieve_integral_brion.pieces import least_degree
        sage: least_degree(1, 1/3, [1], 10^-3)
        7
        sage: 5/4 * 3^-7 <= 10^-3 < 5/4 * 3^-6
        True
    """
    N = len(weights) - 1
    while truncation_bound(d, rate, N, weights) > target:
        N += 1
        if N > MAX_DEGREE:
            raise DegreeTooHigh(f"no degree up to {MAX_DEGREE} has a truncation "
                                f"bound below {target}")
    return N


def floor_log2(x):
    r"""
    Return the largest integer `e` with `2^e \leq x`, for a positive rational
    number `x`.

    EXAMPLES::

        sage: from sieve_integral_brion.pieces import floor_log2
        sage: floor_log2(1), floor_log2(3/4), floor_log2(2^-30), floor_log2(2^-30 * 3/2)
        (0, -1, -30, -30)
    """
    e = x.numerator().nbits() - x.denominator().nbits()
    return e if QQ(2)**e <= x else e - 1


def perturbed_centres(polytope, rng):
    r"""
    Return the centres of the ranges of the coordinates on ``polytope``,
    each moved by a random multiple of `1/64` of its half-width, at most
    `1/16` of it.

    EXAMPLES::

        sage: import random
        sage: from sieve_integral_brion.pieces import perturbed_centres
        sage: box = Polyhedron(vertices=[(1, 1), (2, 1), (1, 3), (2, 3)])
        sage: centres = perturbed_centres(box, random.Random(int(2)))
        sage: all(abs(c - m) <= h / 16 for c, m, h in zip(centres, (3/2, 2), (1/2, 1)))
        True
    """
    mini, maxi = polytope.bounding_box()
    return tuple((QQ(a) + QQ(b)) / 2 + (QQ(b) - QQ(a)) / 2 * QQ(rng.randint(-4, 4)) / 64
                 for a, b in zip(mini, maxi))


def prepare_piece(polytope, border, precision, integrand=PLAIN, centres=None,
                  negligible=NEGLIGIBLE):
    r"""
    Return the data of the radial Brion sum of ``integrand`` on
    ``polytope`` and the bound on its error, or its trivial bound if that
    is below ``negligible`` times `2^{-p}`.

    INPUT:

    - ``polytope`` -- a polytope of the open positive orthant, over ``QQ``,
      full-dimensional or on `\sum_j t_j = 1`.

    - ``border`` -- whether ``polytope`` lies on `\sum_j t_j = 1`.

    - ``precision`` -- the integer `p`: the error is to be at most `2^{-p}`.

    - ``integrand`` (default: the plain integrand) -- an
      :class:`~sieve_integral_brion.integrand.Integrand`.

    - ``centres`` (default: the midpoints of the ranges of the coordinates)
      -- the `c_j`, rational numbers inside these ranges.

    - ``negligible`` (default: ``NEGLIGIBLE``) -- a positive rational number.

    OUTPUT: a :class:`PreparedPiece`, or a :class:`Trivial` piece.

    EXAMPLES:

    The segment `t_1 + t_2 = 1`, `1/4 \leq t_1 \leq 1/2`, with `\kappa = 1/c_2`::

        sage: from sieve_integral_brion.pieces import prepare_piece
        sage: segment = Polyhedron(vertices=[(1/4, 3/4), (1/2, 1/2)])
        sage: piece = prepare_piece(segment, True, 20)
        sage: piece.shift, piece.prefactor, piece.generators, len(piece.config.ms)
        (1, 8/5, ((5, -3),), 1)

    With the weight given on `[1, 2]` by `B(u) = R(2u - 3)` (here `R = 1` constant)
    evaluated at `t_2/t_1 \in [1, 3]`: the argument `2t_2/t_1 - 3 = (-3t_1 + 2t_2)/t_1`
    leaves `[-1, 1]`::

        sage: from sieve_integral_brion.integrand import ChebyshevRatioFactor, Integrand
        sage: B = Integrand(ratio=ChebyshevRatioFactor((1,), (0, -3, 2), 0))
        sage: prepare_piece(segment, True, 20, B)
        Traceback (most recent call last):
        ...
        ValueError: the argument of a Chebyshev series leaves [-1, 1] on the polytope
    """
    d = polytope.ambient_dimension()
    k = d - 1 if border else d
    mini, maxi = polytope.bounding_box()
    if centres is None:
        centres = tuple((QQ(a) + QQ(b)) / 2 for a, b in zip(mini, maxi))
    rhos = [max(QQ(b) - c, c - QQ(a)) / c for a, b, c in zip(mini, maxi, centres)]
    prefactor = 1 / centres[-1] if border else QQ(1)
    vertices, generators, cones = _cones.rescaled_cones(
        polytope.vertices_list(), polytope.inequalities_list(), centres, k)
    volume = _cones.volume_ball(vertices, generators, cones, k).upper().exact_rational()
    budget = QQ(2)**-precision
    weight = recentred_weight(integrand, centres, vertices, border)
    # the trivial bound of the plain integrand, then with the weight
    size = prefactor * volume / prod(1 - r for r in rhos)
    trivial = size * weight.mass
    if trivial < negligible * budget:
        if weight.nonnegative:
            return Trivial(trivial / 2, trivial / 2)
        return Trivial(QQ(0), trivial)
    rate = chebyshev_inverse_rate(max(rhos), RATE_BITS)
    # each series may leave out its share of the error allowance
    allowance = SHARE_COEFFICIENTS * budget / (trivial * max(len(weight.series), 1))
    structure = weight_structure(weight, allowance, vertices, generators)
    weights = tuple(2 * prefactor * volume * structure.bound * w for w in structure.weights)
    N = least_degree(d, rate, weights, SHARE_TRUNCATION * budget)
    # the rule with at least m points in each direction is exact in degree 2m - 1
    m = max(2, (N + 2) // 2)
    config = choose_config(m, d, bad_pairs(generators))
    # the rule's weights add up to 1/(d - 1)!
    tolerance = SHARE_EVALUATION * budget * factorial(d - 1) / prefactor
    return PreparedPiece(
        centres=centres, shift=d - k, prefactor=prefactor, volume=volume, rate=rate,
        vertices=tuple(vertices), generators=tuple(generators), cones=tuple(cones),
        degree=2 * m - 1, config=config,
        error=truncation_bound(d, rate, 2 * m - 1, weights) + size * structure.loss,
        tolerance_exponent=floor_log2(tolerance), precision=precision, weights=weights,
        exponents=structure.exponents, slopes=structure.slopes,
        derivatives=structure.derivatives, ratio=structure.ratio)
