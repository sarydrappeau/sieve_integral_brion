r"""
Check the cutting of polytopes into pieces and the scheduler: the fixed and
automatic grids on polytopes whose integral has a closed form, the same
value with one process and with the pool, a polytope bounded as a whole by
its trivial bound (``slice_negligible``), big pieces summed in chunks and
summed again when singular, and a polytope of dimension 6 with a cap at
4 GB of memory.
"""
import multiprocessing
import subprocess
from contextlib import contextmanager

from sieve_integral_brion import (api as cutting_api, evaluate as cutting_evaluate,
                                  geometry as cutting_geometry, pieces as cutting_pieces,
                                  rules as cutting_rules)

CUTTING_FIELD = RealBallField(200)


@contextmanager
def patched(module, **values):
    r"""
    Run the body with the attributes ``values`` of ``module`` replaced.
    """
    saved = {name: getattr(module, name) for name in values}
    try:
        for name, value in values.items():
            setattr(module, name, value)
        yield
    finally:
        for name, value in saved.items():
            setattr(module, name, value)


def cutting_cases():
    R = CUTTING_FIELD
    C = ComplexBallField(R.precision())
    simplex = Polyhedron(eqns=[(-1, 1, 1, 1)],
                         ieqs=[(-1/7, 1, 0, 0), (0, -1, 1, 0), (0, 0, -1, 1)])
    cube = vector((2, 2, 2)) + polytopes.hypercube(3, intervals=[(0, 4)] * 3)
    return [("[1, 2] x [1, 3]", Polyhedron(vertices=[(1, 1), (2, 1), (1, 3), (2, 3)]),
             R(2).log() * R(3).log()),
            ("t_1 + t_2 + t_3 = 1", simplex,
             C.integral(lambda x, a: (6 - x).log(analytic=a) / x, 1, 5).real() / 2),
            ("[2, 6]^3", cube, R(3).log()^3)]


def counted(function, *arguments, **options):
    r"""
    Return the value of ``function`` and the changes of the counts.
    """
    before = dict(cutting_evaluate.counts)
    value = function(*arguments, **options)
    return value, {name: cutting_evaluate.counts[name] - before[name] for name in before}


def test_cutting_grids():
    precision = 30
    for name, polytope, expected in cutting_cases():
        # a polytope of t_1 + t_2 + t_3 = 1 is cut on its section
        cut = polytope
        if polytope.dimension() < polytope.ambient_dimension():
            cut = cutting_api.section(polytope, cutting_pieces.PLAIN)[0]
        for facteur in (None, 2.5, 1.3):
            value, change = counted(cutting_api.sieve_integral, polytope, precision=precision,
                                    facteur=facteur, processes=1)
            pieces = change["pieces"] + change["trivial"]
            check_overlap(value, expected, f"{name}, facteur {facteur}")
            assert value.rad() < (pieces + 1) * 2^-precision, (name, facteur, value, pieces)
            if facteur is not None:
                assert pieces == len(cutting_geometry.grid_pieces(cut, facteur)), (
                    name, facteur, pieces)
    # the automatic grids, at 20 bits: [1, 1000]^2 is cut when a second of
    # preparation costs one unit of work, and [1, 10^5]^2 needs a rule of
    # degree above MAX_DEGREE
    R = CUTTING_FIELD
    precision = 20
    for side, seconds in ((1000, 1), (10^5, cutting_evaluate.SECONDS_PER_WORK)):
        square = Polyhedron(vertices=[(1, 1), (side, 1), (1, side), (side, side)])
        with patched(cutting_evaluate, SECONDS_PER_WORK=seconds):
            value, change = counted(cutting_api.sieve_integral, square, precision=precision,
                                    processes=1)
        pieces = change["pieces"] + change["trivial"]
        check_overlap(value, R(side).log()^2, f"[1, {side}]^2, auto")
        assert pieces > 1 and value.rad() < (pieces + 1) * 2^-precision, (side, value, pieces)


def test_cutting_processes():
    # the pool and one process give the same ball, also with chunks
    for name, polytope, expected in cutting_cases():
        with patched(cutting_evaluate, CHUNK_WORK=1000):
            values = [cutting_api.sieve_integral(polytope, precision=30, facteur=1.3,
                                                 processes=processes)
                      for processes in (1, 3, None)]
        check_overlap(values[0], expected, name)
        assert all(value.identical(values[0]) for value in values), (name, values)
        # the workers are gone once the pool is shut down
        assert not multiprocessing.active_children(), multiprocessing.active_children()


def test_cutting_singular_chunks():
    # the edge along e_2 - e_3 of test_config.sage, the identity order and
    # odd numbers of nodes: the chunks of the big piece have singular nodes,
    # and it is summed again with one more node in the last direction
    def identity(m, d, bad=()):
        return cutting_rules.RuleConfig(tuple(range(d)), (m | 1,) * (d - 1))
    expected = (CUTTING_FIELD(2).log() * ComplexBallField(200).integral(
        lambda t, a: (4 - t).log(analytic=a) / t, 1, 3).real())
    for processes in (1, 3):
        with patched(cutting_pieces, choose_config=identity), \
             patched(cutting_evaluate, CHUNK_WORK=1000):
            value, change = counted(cutting_api.sieve_integral, CONFIG_EDGE,  # test_config.sage
                                    precision=16, facteur=None, processes=processes)
        check_overlap(value, expected, f"edge, {processes} processes")
        assert change["singular"] > 0 and change["reconfigured"] == 1, (processes, change)
        assert change["pieces"] == 1, (processes, change)


def test_cutting_memory():
    # the polytope synth/full/iso/d6/R32 of the generated benchmarks, whose
    # prepared pieces exhausted the memory of the prototype, in 4 GB
    entry = next(e for e in synth_fixtures() if e["seed"] == 6032)  # test_config.sage
    script = (f"import sys; sys.path.insert(0, {REPOSITORY!r})\n"
              "import resource\n"
              "resource.setrlimit(resource.RLIMIT_AS, (4 * 2^30, 4 * 2^30))\n"
              "from sieve_integral_brion.api import sieve_integral\n"
              "from sieve_integral_brion.evaluate import counts\n"
              f"P = Polyhedron(ieqs={entry['ieqs']!r}, base_ring=QQ)\n"
              f"value = sieve_integral(P, precision={entry['precision']})\n"
              "print(value.mid().exact_rational(), value.rad().exact_rational(),\n"
              "      counts['pieces'] + counts['trivial'], counts['singular'])\n")
    result = subprocess.run(["sage", "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
    mid, rad, pieces, singular = result.stdout.split()[-4:]
    value = RealBallField(entry["precision"])(QQ(mid)).add_error(QQ(rad))
    assert int(singular) == 0, singular
    assert value.rad() < (int(pieces) + 1) * 2^-entry["precision"], (value, pieces)


def test_cutting_slice_negligible():
    # the trivial bound of [1, 1 + 2^-35] x [1, 2] is 2^-35: above 2^-6 times
    # the budget 2^-30, below the budget
    thin = Polyhedron(vertices=[(1, 1), (1 + 2^-35, 1), (1, 2), (1 + 2^-35, 2)])
    expected = CUTTING_FIELD(1 + 2^-35).log() * CUTTING_FIELD(2).log()
    for facteur in (None, "auto", 1.3):
        for negligible, trivial in ((None, 0), (2^-6, 0), (1, 1)):
            task = cutting_api.polytope_task(thin, False, cutting_pieces.PLAIN, 30, facteur)
            task[3]["slice_negligible"] = negligible
            value, change = counted(cutting_api.integrate_many, [task], 1)
            assert value.overlaps(expected), (facteur, negligible, value)
            assert change["trivial"] == trivial, (facteur, negligible, change)
            assert trivial or change["pieces"] >= 1, (facteur, negligible, change)


TESTS = {
    "cutting/grids": (test_cutting_grids, ("quick",)),
    "cutting/slice-negligible": (test_cutting_slice_negligible, ("quick",)),
    "cutting/processes": (test_cutting_processes, ("quick",)),
    "cutting/singular-chunks": (test_cutting_singular_chunks, ("quick",)),
    "cutting/memory": (test_cutting_memory, ("long",)),
}
