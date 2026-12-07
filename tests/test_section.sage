r"""
Check the section `t_s = 1` of the cone over a polytope of `\sum_j t_j = 1`
(``api.section``): on random polytopes, its integral against that of the
polytope itself, with the plain integrand and with a factor `Q(\psi(t)/t_r)`
and a constant `F`, the section being at the divisor `t_r` and at other
coordinates; that ``integrate_many`` integrates on the section the weights
homogeneous of degree `0`, and on the hyperplane the others.
"""
import random

from sieve_integral_brion import (api as section_api, evaluate as section_evaluate,
                                  integrand as section_integrand, pieces as section_pieces)

SECTION_PRECISION = 30

# a Chebyshev series with terms of both signs, for Q
SECTION_SERIES = (QQ(1), QQ(1/2), QQ(-1/4), QQ(1/8))


def section_whole(polytope, border, integrand):
    r"""
    The integral of ``integrand`` over ``polytope``, as one piece.
    """
    field = RealBallField(SECTION_PRECISION)
    problem = section_evaluate.Problem(
        section_integrand.with_essential_forms(integrand, border), border,
        SECTION_PRECISION, field)
    root = section_evaluate.Refine(problem, section_evaluate.inequalities(polytope))
    return sum(section_evaluate.integrate_pieces([root], processes=1))


def section_polytopes(seed):
    r"""
    Random polytopes of `\sum_j t_j = 1`, of dimension 2 and 3.
    """
    rng = random.Random(int(seed))
    for d in (3, 3, 4, 4):
        polytope = random_polytope(rng, d, True)    # from test_geometry.sage
        if polytope.dimension() == d - 1:
            yield rng, polytope


def section_check(polytope, integrand, sections, what):
    r"""
    Check that the integrals over the sections `t_s = 1`, `s` in
    ``sections`` (``None`` for that chosen by ``section``), overlap that
    over ``polytope``; return their number.
    """
    expected = section_whole(polytope, True, integrand)
    for s in sections:
        S, sectioned = section_api.section(polytope, integrand, s)
        assert S.dimension() == S.ambient_dimension() == polytope.ambient_dimension() - 1
        value = section_whole(S, False, sectioned)
        check_overlap(value, expected, f"{what}, s = {s}, {polytope.vertices_list()}")
        assert value.rad() < 2^(1 - SECTION_PRECISION), (what, s, value)
    return len(sections)


def test_section_plain():
    checked = 0
    for rng, polytope in section_polytopes(11):
        sections = (None, rng.randrange(polytope.ambient_dimension()))
        checked += section_check(polytope, section_pieces.PLAIN, sections, "plain")
    assert checked >= 6, checked


def test_section_ratio():
    # Q(psi(t)/t_r), psi(t) = (2 t_i - (a + b) t_r)/(b - a), where t_i/t_r
    # ranges over [a, b], and F constant: 1, 2, and t_1 + ... + t_d, which
    # is 1 on the hyperplane
    checked = 0
    for rng, polytope in section_polytopes(12):
        d = polytope.ambient_dimension()
        i, r = rng.sample(range(d), 2)
        values = [v[i] / v[r] for v in polytope.vertices_list()]
        a, b = min(values), max(values)
        form = [0] * (d + 1)
        form[1 + i], form[1 + r] = 2 / (b - a), -(a + b) / (b - a)
        ratio = section_integrand.ChebyshevRatioFactor(SECTION_SERIES, tuple(form), r)
        t = PolynomialRing(QQ, "t", d).gens()
        for F in (None, 2 * t[0]^0, sum(t)):
            integrand = section_integrand.Integrand(F, ratio=ratio)
            other = rng.choice([j for j in range(d) if j != r])
            checked += section_check(polytope, integrand, (None, other), f"ratio, F = {F}")
    assert checked >= 18, checked


def test_section_integrate_many():
    # the weights homogeneous of degree 0 on the section, the others on the
    # hyperplane
    simplex = Polyhedron(eqns=[(-1, 1, 1, 1)],
                         ieqs=[(-1/7, 1, 0, 0), (0, -1, 1, 0), (0, 0, -1, 1)])
    t1 = PolynomialRing(QQ, "t", 3).gen(0)
    sectioned = []
    section = section_api.section

    def recording(*arguments):
        sectioned.append(section(*arguments) is not None)
        return section(*arguments)
    C = ComplexBallField(200)
    log = lambda t, a: ((1 - 2 * t) / t).log(analytic=a)
    cases = [
        ("plain", lambda: section_api.sieve_integral(simplex, precision=40, processes=1),
         C.integral(lambda t, a: log(t, a) / (t * (1 - t)), 1/7, 1/3).real(), True),
        ("F = t_1", lambda: section_api.sieve_integral_harman(
            simplex, None, t1, precision=40, facteur=1.3, processes=1),
         C.integral(lambda t, a: log(t, a) / (1 - t), 1/7, 1/3).real(), False),
        ("T_0(4 t_1 - 1)", lambda: section_api.sieve_integral_factors(
            simplex, [([1], (-1, 4, 0, 0))], precision=40, processes=1),
         C.integral(lambda t, a: log(t, a) / (t * (1 - t)), 1/7, 1/3).real(), False),
    ]
    section_api.section = recording
    try:
        for name, integral, expected, on_section in cases:
            sectioned.clear()
            check_overlap(integral(), expected, name)
            assert sectioned == [on_section], (name, sectioned)
    finally:
        section_api.section = section


TESTS = {
    "section/plain": (test_section_plain, ("quick",)),
    "section/ratio": (test_section_ratio, ("quick",)),
    "section/integrate-many": (test_section_integrate_many, ("quick",)),
}
