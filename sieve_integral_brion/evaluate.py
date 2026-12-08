r"""
Evaluation of prepared pieces of polytopes: cubature by the
conical product rule (Stroud), using
:class:`~sieve_integral_brion._brion_sum.BrionSum` and taking into
acccount the prefactor, and error bound management.

The sum is computed at ``EXTRA_BITS`` bits above the precision of the
piece or of the result, whichever is larger, rounded up to a multiple
of `64`. Nodes whose values are not finite, or have too large radii
for the target precision, are computed again at twice the precision,
repeatedly and up to ``ESCALATIONS`` times, after which a node which
still fails raises ``ArithmeticError``.

A node which still fails at ``SINGULAR_FACTOR`` times the first precision,
while some `\langle x, g\rangle` contains `0`, is *singular*: it lies on a
hyperplane where the terms of the radial Brion formula have poles, and
raises :class:`SingularNode`. :func:`integrate_piece` then computes the
whole piece again with another configuration of the rule
(:func:`~sieve_integral_brion.rules.next_config`), and if that fails, it
tries perturbed centres (:func:`~sieve_integral_brion.pieces.perturbed_centres`),
up to ``ATTEMPTS`` attempts in all. The random choices are seeded by the
vertices of the piece (:func:`piece_rng`).

A polytope is cut into pieces by :func:`integrate_pieces`, which runs
:class:`Refine` tasks (prepare a polytope, and cut it or integrate it) and
:class:`Chunk` tasks (sum the rule of a large piece over a range of its
first index) on a pool of worker processes.

The dictionary ``counts`` holds the numbers of pieces, of nodes summed, of
those computed again, of singular nodes, of reconfigurations, and the times
of preparation and evaluation.

EXAMPLES:

An integral from Chen's second example (Section 2.5.1 of
arXiv:2606.30428), on `P = \{1 < t_3 < t_2 - 1 < t_1 - 2 < 2\}`,
against PARI's numerical integration of `\int_3^4 \int_2^{t_1 - 1}
\log(t_2 - 1) \, \frac{dt_2}{t_2} \frac{dt_1}{t_1}`, in which the
integral over `t_3` is done::

    sage: from sieve_integral_brion.pieces import prepare_piece
    sage: from sieve_integral_brion.evaluate import evaluate_piece
    sage: P = Polyhedron(ieqs=[(-1, 0, 0, 1), (-1, 0, 1, -1), (-1, 1, -1, 0), (4, -1, 0, 0)])
    sage: value = evaluate_piece(prepare_piece(P, False, 40), RealBallField(40))
    sage: numerical = pari("intnum(t1 = 3, 4, intnum(t2 = 2, t1 - 1, log(t2 - 1)/t2)/t1)")
    sage: numerical
    0.0148863467273708
    sage: abs(value - RealBallField(53)(numerical)) < 2^-39, value.rad() < 2^-39
    (True, True)

AUTHORS:

- Sary Drappeau

AI DISCLOSURE:

Claude Opus 5.5 wrote this module.

"""
import dataclasses
import heapq
import itertools
import os
import random
import time
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
from multiprocessing import get_context

from sage.misc.misc_c import prod
from sage.rings.rational_field import QQ

from ._loader import load_compiled
from .geometry import bad_pairs, grid_lines, grid_parts, polytope_from_inequalities, primitive
from .inputs import eqn_sum_one
from .pieces import NEGLIGIBLE, DegreeTooHigh, Trivial, perturbed_centres, prepare_piece
from .rules import conical_factors, next_config

BrionSum = load_compiled("_brion_sum").BrionSum

# EXTRA_BITS is added to the precision during the computation
# of the Brion sum, on top of the requested precision. This is due to
# the presence of a notable amount of cancellation between terms.
# The value 80 is based on the examples (a smaller value triggers
# recomputations of many note values that are too imprecise on the first pass;
# a larger value slows down the first pass).
EXTRA_BITS = 80

# the number of times we double the precision for the recomputation of
# nodes for which an earlier computation didn't give a precise
# enough value
ESCALATIONS = 4

# a node failing at this many times the first precision, on a hyperplane
# <x, g> = 0, is singular
SINGULAR_FACTOR = 4

# reconfigurations of the rule tried on a piece with a singular node
ATTEMPTS = 4

# the ratios of the grids tried in turn on a piece, with facteur="auto"
AUTO_FACTEURS = (4, 2.5, 1.6, 1.3, 1.15)

# the seconds of one unit of work (an operation on balls): the cost of a
# piece is its work plus the CPU time of its preparation, in these units.
# The evaluation takes about 1.4e-8 s per unit (on the examples, h_bar and
# the synth fixtures); the lower value offsets the grids which "auto"
# prepares and then rejects, which the cost leaves out
SECONDS_PER_WORK = 1.1e-8

# a piece whose work is below this many times the CPU time of its
# preparation is not cut
SMALL_PIECE = 3

# the finer grids are not tried on a piece once a grid costs this many
# times the piece
GIVE_UP = 3 / 2

# a piece of larger work is summed in chunks of about this work
CHUNK_WORK = 2 * 10**7

# the default number of worker processes
NUM_PROCESSORS = max(1, (os.cpu_count() or 2) - 1)

# since the module was loaded: the numbers of pieces integrated by the
# rule and by their trivial bound, of nodes summed by rule_sum, of those
# computed again, of singular nodes, of reconfigurations, and the seconds
# spent preparing and evaluating pieces, added up over the processes
counts = {"pieces": 0, "trivial": 0, "nodes": 0, "retried": 0, "singular": 0,
          "reconfigured": 0, "prepare": 0.0, "evaluate": 0.0}


class SingularNode(ArithmeticError):
    r"""
    Nodes of the rule lie on hyperplanes `\langle x, g\rangle = 0`.

    INPUT:

    - ``piece`` -- the :class:`~sieve_integral_brion.pieces.PreparedPiece`.

    - ``config`` -- the :class:`~sieve_integral_brion.rules.RuleConfig` of
      the rule.

    - ``nodes`` -- a dictionary: the multi-index of each singular node, and
      the positions of its generators `g` among those of the piece.
    """
    def __init__(self, piece, config, nodes):
        self.piece, self.config, self.nodes = piece, config, nodes
        node, positions = next(iter(nodes.items()))
        # the generators, as directions of edges of the polytope before rescaling
        edges = [primitive([c * x for c, x in zip(piece.centres, piece.generators[g])])
                 for g in positions]
        vertices = [tuple(c * x for c, x in zip(piece.centres, v)) for v in piece.vertices]
        message = (f"the node {node} of the rule {config} lies on hyperplanes "
                   f"<x, g> = 0, g along the edges {edges}")
        if len(nodes) > 1:
            message += f", and {len(nodes) - 1} other nodes on such hyperplanes"
        super().__init__(f"{message}, on the piece with vertices {vertices}")


def start_precision(piece, field):
    r"""
    Return the precision of the first evaluation of ``piece``, for a result
    in ``field``. The result is rounded up to the next multiple of 64, which
    costs almost nothing since mantissas of FLINT Arbs are stored on 64-bit limbs.

    EXAMPLES::

        sage: from sieve_integral_brion.pieces import prepare_piece
        sage: from sieve_integral_brion.evaluate import start_precision
        sage: box = Polyhedron(vertices=[(1, 1), (2, 1), (1, 3), (2, 3)])
        sage: piece = prepare_piece(box, False, 40)
        sage: start_precision(piece, RealBallField(40)), start_precision(piece, RealBallField(200))
        (128, 320)
    """
    bits = max(piece.precision, field.precision()) + EXTRA_BITS
    return 64 * ((bits + 63) // 64)


def brion_sum(piece, prec, config=None):
    r"""
    Return the :class:`~sieve_integral_brion._brion_sum.BrionSum` of
    ``piece`` at the precision ``prec``, with the rule of ``config`` (by
    default, that of the piece).
    """
    config = piece.config if config is None else config
    return BrionSum(prec, conical_factors(config.ms, prec),
                    piece.vertices, piece.generators, piece.cones, piece.shift,
                    order=config.order, exponents=piece.exponents, slopes=piece.slopes,
                    derivatives=piece.derivatives, ratio=piece.ratio,
                    tolerance_exponent=piece.tolerance_exponent)


def rule_sum(piece, prec, config=None, lo=0, hi=None):
    r"""
    Return the prefactor of ``piece`` times the sum of the rule of
    ``config`` (by default, that of the piece) over its nodes whose first
    index lies in ``[lo, hi)`` (by default, all of them), starting at the
    precision ``prec``.

    EXAMPLES:

    With a tolerance below the radii at the first precision, all the nodes
    are computed again::

        sage: import dataclasses
        sage: from sieve_integral_brion.pieces import prepare_piece
        sage: from sieve_integral_brion.evaluate import brion_sum, counts, rule_sum
        sage: box = Polyhedron(vertices=[(1, 1), (2, 1), (1, 3), (2, 3)])
        sage: piece = prepare_piece(box, False, 30)
        sage: tight = dataclasses.replace(piece, tolerance_exponent=-150)
        sage: len(brion_sum(tight, 128).run()[1]) == prod(piece.config.ms)
        True
        sage: retried = counts["retried"]
        sage: rule_sum(tight, 128).overlaps(rule_sum(piece, 128))
        True
        sage: counts["retried"] - retried == prod(piece.config.ms)
        True

    A node on a hyperplane `\langle x, g\rangle = 0` fails at every
    precision: here the middle node of three, on the segment `t_1 + t_2 =
    1` along `e_1 - e_2` with equal centres::

        sage: from sieve_integral_brion.rules import RuleConfig
        sage: segment = Polyhedron(vertices=[(1/4, 3/4), (3/4, 1/4)])
        sage: piece = prepare_piece(segment, True, 30)
        sage: rule_sum(piece, 128, RuleConfig((0, 1), (3,)))
        Traceback (most recent call last):
        ...
        SingularNode: the node (1,) of the rule RuleConfig(order=(0, 1), ms=(3,))
        lies on hyperplanes <x, g> = 0, g along the edges [(1, -1)], on the
        piece with vertices [(1/4, 3/4), (3/4, 1/4)]
    """
    config = piece.config if config is None else config
    hi = config.ms[0] if hi is None else hi
    total, failed = brion_sum(piece, prec, config).run(lo, hi)
    counts["nodes"] += prod(config.ms[1:]) * (hi - lo)
    singular_prec = SINGULAR_FACTOR * prec
    for _ in range(ESCALATIONS):
        if not failed:
            break
        counts["retried"] += len(failed)
        prec *= 2
        summer = brion_sum(piece, prec, config)
        value, failed = summer.run(explicit=failed)
        total += value
        if prec == singular_prec:
            singular = {node: summer.zero_generators(node) for node in failed}
            singular = {node: g for node, g in singular.items() if g}
            if singular:
                counts["singular"] += len(singular)
                raise SingularNode(piece, config, singular)
    if failed:
        vertices = [tuple(c * x for c, x in zip(piece.centres, v)) for v in piece.vertices]
        raise ArithmeticError(f"the integrand is not finite, or has a radius above "
                              f"2^{piece.tolerance_exponent}, at the nodes {failed} of "
                              f"the rule {config}, on the piece with vertices "
                              f"{vertices}, even at {prec} bits")
    return total * piece.prefactor


def evaluate_piece(piece, field, config=None):
    r"""
    Return a ball of ``field`` containing the integral over ``piece``, a
    :class:`~sieve_integral_brion.pieces.PreparedPiece` or a
    :class:`~sieve_integral_brion.pieces.Trivial` piece, with the rule of
    ``config`` (by default, that of the piece).

    EXAMPLES::

        sage: from sieve_integral_brion.pieces import Trivial
        sage: from sieve_integral_brion.evaluate import evaluate_piece
        sage: value = evaluate_piece(Trivial(1/2, 1/2), RealBallField(20))
        sage: value.contains_exact(0), value.contains_exact(1)
        (True, True)
    """
    if isinstance(piece, Trivial):
        return field(piece.centre).add_error(piece.radius)
    value = rule_sum(piece, start_precision(piece, field), config)
    return field(value).add_error(piece.error)


def piece_rng(polytope):
    r"""
    Return the random generator of the reconfigurations of the rule on
    ``polytope``, seeded by its vertices.

    EXAMPLES::

        sage: from sieve_integral_brion.evaluate import piece_rng
        sage: box = Polyhedron(vertices=[(1, 1), (2, 1), (1, 3), (2, 3)])
        sage: same = Polyhedron(ieqs=[(-1, 1, 0), (2, -1, 0), (-1, 0, 1), (3, 0, -1)])
        sage: other = Polyhedron(vertices=[(1, 1), (2, 1), (1, 2), (2, 2)])
        sage: piece_rng(box).random() == piece_rng(same).random() != piece_rng(other).random()
        True
    """
    return random.Random(str(sorted(tuple(v) for v in polytope.vertices_list())))


def integrate_piece(piece, field, polytope, border, integrand):
    r"""
    Return a ball of ``field`` containing the integral over ``piece``,
    prepared from ``polytope``, ``border`` and ``integrand`` by
    :func:`~sieve_integral_brion.pieces.prepare_piece`.

    It calls :func:`~sieve_integral_brion.evaluate.evaluate_piece`.
    If the rule has singular nodes, the computation is redone with one
    more node in the last direction; failing that, it's redone with
    a random order of the coordinates; failing that, it's prepared again
    around perturbed centres. The random choices are drawn by
    :func:`piece_rng`. After ``ATTEMPTS`` attempts, it raises
    ``ArithmeticError``, naming the last singular node.

    EXAMPLES:

    On the segment of `t_1 + t_2 = 1` from `(1/4, 3/4)` to `(3/4, 1/4)`, a
    rule with an odd number of nodes has a singular node; with one more,
    the integral is `2 \log 3`::

        sage: import dataclasses
        sage: from sieve_integral_brion.evaluate import counts, integrate_piece
        sage: from sieve_integral_brion.pieces import PLAIN, prepare_piece
        sage: from sieve_integral_brion.rules import RuleConfig
        sage: segment = Polyhedron(vertices=[(1/4, 3/4), (3/4, 1/4)])
        sage: piece = prepare_piece(segment, True, 30)
        sage: m = (piece.degree + 1) // 2
        sage: odd = dataclasses.replace(piece, config=RuleConfig((0, 1), (2 * (m // 2) + 1,)))
        sage: reconfigured = counts["reconfigured"]
        sage: value = integrate_piece(odd, RealBallField(30), segment, True, PLAIN)
        sage: value.overlaps(2 * RealBallField(100)(3).log()), counts["reconfigured"] - reconfigured
        (True, 1)
    """
    rng = piece_rng(polytope)
    config = piece.config
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return evaluate_piece(piece, field, config)
        except SingularNode as exc:
            singular = exc
        if attempt == ATTEMPTS:
            break
        piece, config = reconfigure(piece, config, attempt, polytope, border, integrand, rng)
    raise ArithmeticError(f"singular nodes under {ATTEMPTS} configurations of the rule; "
                          f"the last attempt: {singular}")


def reconfigure(piece, config, attempt, polytope, border, integrand, rng):
    r"""
    Return the piece and the configuration of the rule of the attempt
    following ``attempt``, whose configuration ``config`` of the rule on
    ``piece`` has singular nodes: see :func:`integrate_piece`.
    """
    counts["reconfigured"] += 1
    if attempt in (1, 2):
        return piece, next_config(config, attempt, bad_pairs(piece.generators), rng)
    piece = prepare_piece(polytope, border, piece.precision, integrand,
                          perturbed_centres(polytope, rng))
    return piece, getattr(piece, "config", None)


@dataclass(frozen=True)
class Problem:
    r"""
    An integral cut into pieces by :func:`integrate_pieces`:

    - its :class:`~sieve_integral_brion.integrand.Integrand`,
    - whether its polytope lies on `\sum_j t_j = 1`,
    - the integer `p` of the budget `2^{-p}` of each piece,
    - and the field of the values.
    """
    integrand: object
    border: bool
    precision: int
    field: object


@dataclass(frozen=True)
class Refine:
    r"""
    The task of integrating the polytope of inequalities ``ieqs`` of
    ``problem``, or of cutting it into parts.

    The polytope is prepared, then cut by the first of the grids of ratios
    ``grids`` which lowers its cost; if there is none, it is integrated
    whole. If it is already prepared, it is given as ``piece``, with the CPU
    time ``seconds`` its preparation took. If it is not, and there is a
    single grid (a fixed ``facteur``), it is cut by that grid without
    comparing costs. If ``negligible`` is given, the polytope is first
    prepared with this threshold for its trivial bound, in place of
    ``NEGLIGIBLE`` (:func:`~sieve_integral_brion.pieces.prepare_piece`), and
    integrated by that bound if it is below.
    """
    problem: Problem
    ieqs: tuple
    grids: tuple = ()
    piece: object = None
    seconds: float = 0.0
    negligible: object = None

    def polytope(self):
        r"""
        Return the polytope of the task.
        """
        d = len(self.ieqs[0]) - 1
        return polytope_from_inequalities(self.ieqs,
                                          [eqn_sum_one(d)] if self.problem.border else [])


@dataclass(frozen=True)
class Chunk:
    r"""
    The task of summing the rule of ``config`` on ``piece`` of ``problem``
    over its nodes of first index in ``[lo, hi)``; ``key`` names the piece.
    """
    problem: Problem
    piece: object
    config: object
    lo: int
    hi: int
    key: int


@dataclass(frozen=True)
class Big:
    r"""
    The result of a :class:`Refine` task whose piece, prepared as
    ``piece``, is to be summed in chunks.
    """
    piece: object


@dataclass(frozen=True)
class Singular:
    r"""
    The result of a :class:`Chunk` task with singular nodes, described by
    ``message``.
    """
    message: str


def inequalities(polytope):
    r"""
    Return the inequalities of ``polytope``, as a tuple of tuples.
    """
    return tuple(tuple(row) for row in polytope.inequalities_list())


def prepared(polytope, problem, negligible=None):
    r"""
    Return ``polytope`` of ``problem``, prepared (with the threshold
    ``negligible`` for its trivial bound, if given), and the seconds of CPU
    time of its preparation.
    """
    start = time.process_time()
    piece = prepare_piece(polytope, problem.border, problem.precision, problem.integrand,
                          negligible=NEGLIGIBLE if negligible is None else negligible)
    return piece, time.process_time() - start


def cost(piece, seconds):
    r"""
    Return the cost of ``piece``, prepared in ``seconds`` of CPU time: its
    work plus the seconds, in units of work (``SECONDS_PER_WORK``).
    """
    return seconds / SECONDS_PER_WORK + (0 if isinstance(piece, Trivial) else piece.work)


def prepared_parts(polytope, ratio, problem, limit):
    r"""
    Return the parts of ``polytope`` of ``problem`` cut by the grid of
    ratio ``ratio``, prepared: their inequalities, pieces and seconds of
    preparation; and their cost in all, their work plus the CPU time of
    cutting and preparing them in units of work (``SECONDS_PER_WORK``).
    The parts are cut one at a time
    (:func:`~sieve_integral_brion.geometry.grid_parts`): as soon as the
    cost exceeds ``limit``, return ``None`` and the cost so far.
    """
    start = time.process_time()
    parts, work = [], 0
    for part in grid_parts(polytope, ratio):
        try:
            piece, seconds = prepared(part, problem)
        except DegreeTooHigh:
            return None, float("inf")
        parts.append((inequalities(part), piece, seconds))
        work += 0 if isinstance(piece, Trivial) else piece.work
        if work + (time.process_time() - start) / SECONDS_PER_WORK > limit:
            return None, work + (time.process_time() - start) / SECONDS_PER_WORK
    return parts, work + (time.process_time() - start) / SECONDS_PER_WORK


def refine(task):
    r"""
    Run the :class:`Refine` task ``task``: return the list of the tasks of
    the parts of its polytope, or the :class:`Big` piece, or the integral.

    The polytope is cut by a grid when its parts cost less to compute
    in all than the polytope as one piece (:func:`cost`,
    :func:`prepared_parts`); the tasks of the parts carry them
    prepared. Otherwise the next grid is tried, unless this one costs
    more than ``GIVE_UP`` times the piece, or more than the previous
    grid. A piece whose work is below ``SMALL_PIECE`` times the CPU
    time of its preparation is not cut. As the costs are measured on
    the spot, the returned pieces may change from one run to the
    next. A polytope which needs a rule of degree above ``MAX_DEGREE``
    is cut by the first grid without comparing costs.

    EXAMPLES::

        sage: from sieve_integral_brion.evaluate import Problem, Refine, inequalities, refine
        sage: from sieve_integral_brion.pieces import PLAIN
        sage: box = Polyhedron(vertices=[(1, 1), (2, 1), (1, 3), (2, 3)])
        sage: problem = Problem(PLAIN, False, 30, RealBallField(30))
        sage: refine(Refine(problem, inequalities(box))).overlaps(log(RBF(2)) * log(RBF(3)))
        True

    Cut by the grid of ratio `2.5`::

        sage: tasks = refine(Refine(problem, inequalities(box), (2.5,)))
        sage: [task.polytope().bounding_box() for task in tasks]
        [((1, 1), (2, 5/2)), ((1, 5/2), (2, 3))]

    The grid of ratio `1.3` cuts the thin box `[1, 1 + 2^{-35}] \times [1,
    2]` in three, unless it is integrated by its trivial bound, `2^{-35}`,
    which is below `2^{-30}`::

        sage: thin = Polyhedron(vertices=[(1, 1), (1 + 2^-35, 1), (1, 2), (1 + 2^-35, 2)])
        sage: len(refine(Refine(problem, inequalities(thin), (1.3,))))
        3
        sage: refine(Refine(problem, inequalities(thin), (1.3,), negligible=1))
        [+/- 2.92e-11]
    """
    problem = task.problem
    polytope = task.polytope()
    start = time.perf_counter()
    grids, piece, seconds = task.grids, task.piece, task.seconds
    if piece is None and (len(grids) != 1 or task.negligible is not None):
        try:
            piece, seconds = prepared(polytope, problem, task.negligible)
        except DegreeTooHigh:
            if not grids:
                raise
        if len(grids) == 1 and not isinstance(piece, Trivial):
            piece = None    # not negligible: the fixed grid cuts it
    if piece is None:
        # a fixed grid, or a polytope too wide for one rule
        tasks = [Refine(problem, inequalities(part), grids[1:])
                 for part in grid_parts(polytope, grids[0])]
        counts["prepare"] += time.perf_counter() - start
        return tasks
    whole = cost(piece, seconds)
    limit = GIVE_UP * whole
    mini, maxi = polytope.bounding_box()
    while (grids and not isinstance(piece, Trivial)
           and piece.work >= SMALL_PIECE * seconds / SECONDS_PER_WORK):
        ratio, grids = grids[0], grids[1:]
        if not any(grid_lines(QQ(a), QQ(b), ratio) for a, b in zip(mini, maxi)):
            continue    # the grid leaves the polytope whole
        parts, total = prepared_parts(polytope, ratio, problem, limit)
        if total < whole:
            counts["prepare"] += time.perf_counter() - start
            return [Refine(problem, ieqs, grids, piece=part, seconds=part_seconds)
                    for ieqs, part, part_seconds in parts]
        if parts is None:
            break
        limit = total
    counts["prepare"] += time.perf_counter() - start
    if isinstance(piece, Trivial):
        counts["trivial"] += 1
        return evaluate_piece(piece, problem.field)
    if piece.work > CHUNK_WORK:
        return Big(piece)
    counts["pieces"] += 1
    start = time.perf_counter()
    value = integrate_piece(piece, problem.field, polytope, problem.border, problem.integrand)
    counts["evaluate"] += time.perf_counter() - start
    return value


def sum_chunk(task):
    r"""
    Run the :class:`Chunk` task ``task``: return its sum (a real
    ball), or :class:`Singular`.
    """
    piece = task.piece
    start = time.perf_counter()
    try:
        value = rule_sum(piece, start_precision(piece, task.problem.field), task.config,
                         task.lo, task.hi)
    except SingularNode as exc:
        return Singular(str(exc))
    finally:
        counts["evaluate"] += time.perf_counter() - start
    return task.problem.field(value)


def run_task(task):
    r"""
    Run ``task``, a :class:`Refine` or :class:`Chunk` task, and return its
    result and the changes of ``counts`` it made.
    """
    before = dict(counts)
    try:
        result = refine(task) if isinstance(task, Refine) else sum_chunk(task)
    finally:
        changes = {key: counts[key] - before[key] for key in counts}
        # we revert counts before handing back the result, to ensure the
        # counting is done only once, in the original process.
        counts.update(before)
    return result, changes


def chunks(problem, piece, config, key):
    r"""
    Return the :class:`Chunk` tasks of ``piece`` under ``config``: ranges of
    the first index of work about ``CHUNK_WORK`` each.
    """
    m = config.ms[0]
    count = max(1, min(m, -(-piece.work // CHUNK_WORK)))
    bounds = [i * m // count for i in range(count + 1)]
    return [Chunk(problem, piece, config, lo, hi, key) for lo, hi in zip(bounds, bounds[1:])]


@dataclass
class BigPiece:
    r"""
    The state, in the parent process, of a :class:`Big` piece summed in
    chunks: the :class:`Refine` task it comes from, the piece and the
    configuration of the rule of the current attempt, the chunks left, their
    values, and the message of a singular chunk.
    """
    task: Refine
    piece: object
    config: object
    attempt: int = 1
    left: int = 0
    values: list = dataclasses.field(default_factory=list)
    singular: str = None
    polytope: object = None
    rng: object = None


def integrate_pieces(roots, processes=None):
    r"""
    Return the values of the pieces into which the :class:`Refine` tasks
    ``roots`` cut their polytopes, and their errors, as a list of balls.

    The tasks run on a pool of ``processes`` worker processes (by
    default ``NUM_PROCESSORS``), forked as soon as there are two
    tasks, with at most ``2*processes`` tasks in flight; when
    ``processes=1`` the computation is done this process. A
    :class:`Refine` task returns the tasks of the parts of its
    polytope, or integrates it, or returns it as a :class:`Big` piece,
    whose rule is summed by :class:`Chunk` tasks; these run first. A
    big piece with singular nodes is summed again with the next
    configuration of the rule (:func:`reconfigure`), after all its
    chunks are done.

    EXAMPLES::

        sage: from sieve_integral_brion.evaluate import (Problem, Refine, inequalities,
        ....:                                            integrate_pieces)
        sage: from sieve_integral_brion.pieces import PLAIN
        sage: box = Polyhedron(vertices=[(1, 1), (2, 1), (1, 3), (2, 3)])
        sage: problem = Problem(PLAIN, False, 30, RealBallField(30))
        sage: root = Refine(problem, inequalities(box), (1.3,))
        sage: values = integrate_pieces([root])
        sage: len(values), sum(values).overlaps(log(RBF(2)) * log(RBF(3)))
        (15, True)
    """
    workers = NUM_PROCESSORS if processes is None else processes
    queue, pending, values, bigs = [], {}, [], {}
    sequence, keys = itertools.count(), itertools.count()

    def push(task):
        # the chunks first, then the other tasks in their order
        heapq.heappush(queue, (isinstance(task, Refine), next(sequence), task))

    def pop():
        # the next task from the queue (third element of the triple)
        return heapq.heappop(queue)[2]

    def start(key, big):
        # the chunks of the current attempt of a big piece
        if isinstance(big.piece, Trivial):
            counts["trivial"] += 1
            values.append(evaluate_piece(big.piece, big.task.problem.field))
            del bigs[key]
            return
        tasks = chunks(big.task.problem, big.piece, big.config, key)
        big.left, big.values, big.singular = len(tasks), [], None
        for chunk in tasks:
            push(chunk)

    def finish(key, big):
        # all the chunks of the current attempt are done
        problem = big.task.problem
        if big.singular is None:
            values.extend(big.values)
            values.append(problem.field.zero().add_error(big.piece.error))
            del bigs[key]
            return
        if big.attempt == ATTEMPTS:
            raise ArithmeticError(f"singular nodes under {ATTEMPTS} configurations of the "
                                  f"rule; the last attempt: {big.singular}")
        if big.rng is None:
            big.polytope = big.task.polytope()
            big.rng = piece_rng(big.polytope)
        big.piece, big.config = reconfigure(big.piece, big.config, big.attempt, big.polytope,
                                            problem.border, problem.integrand, big.rng)
        big.attempt += 1
        start(key, big)

    for task in roots:
        push(task)
    pool = None
    try:
        while queue or pending:
            while queue and len(pending) < 2 * workers:
                if pool is None and workers > 1 and len(queue) + len(pending) > 1:
                    pool = ProcessPoolExecutor(workers, mp_context=get_context("fork"))
                task = pop()
                if pool is None:
                    future = Future()
                    future.set_result(run_task(task))
                else:
                    future = pool.submit(run_task, task)
                pending[future] = task
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                task = pending.pop(future)
                result, changes = future.result()
                for name, change in changes.items():
                    counts[name] += change
                if isinstance(task, Chunk):
                    big = bigs[task.key]
                    big.left -= 1
                    if isinstance(result, Singular):
                        big.singular = result.message
                    else:
                        big.values.append(result)
                    if not big.left:
                        finish(task.key, big)
                elif isinstance(result, list):
                    for child in result:
                        push(child)
                elif isinstance(result, Big):
                    counts["pieces"] += 1
                    key = next(keys)
                    bigs[key] = BigPiece(task, result.piece, result.piece.config)
                    start(key, bigs[key])
                else:
                    values.append(result)
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
    return values
