r"""
Check the cones and the volumes of the compiled module ``_cones`` against
the exact functions of ``geometry``, on simple and non-simple polytopes, on
some with many vertices and facets, and on pieces of the generated polytopes
``tests/fixtures/synth_failures.json``. Check that wrong cones are detected,
and that the volume is computed again when it cancels too much.
"""
import random

from sieve_integral_brion import _cones as cones_module, geometry as cones_geometry


def check_cones(name, polytope, centres):
    r"""
    Compare the two computations of the cones and of the volume of
    ``polytope`` rescaled by ``centres``, and return the ball of the volume.
    """
    border = bool(polytope.equations_list())
    k = polytope.dimension()
    vertices, cones = cones_geometry.vertex_cones(polytope, centres, border)
    generators, indexed = cones_geometry.generator_table(cones)
    data = cones_module.rescaled_cones(polytope.vertices_list(), polytope.inequalities_list(),
                                       centres, k)
    assert data == (vertices, generators, indexed), (name, centres)
    volume = cones_geometry.brion_volume(vertices, cones, k)
    ball = cones_module.volume_ball(*data, k)
    assert ball.contains_exact(volume) and ball.rad() <= 2^-31 * volume, (name, centres, ball)
    return ball


def midpoints(polytope):
    return tuple((QQ(a) + QQ(b)) / 2 for a, b in zip(*polytope.bounding_box()))


def test_cones_polytopes():
    rng = random.Random(int(9))
    cases = geometry_polytopes()    # from test_geometry.sage
    # more than 64 facets, and more than 64 vertices
    cases["polygon"] = Polyhedron(vertices=[(1 + i, 1 + i^2) for i in range(70)])
    cases["cube"] = polytopes.hypercube(7) + vector((3,) * 7)
    for name, polytope in cases.items():
        d = polytope.ambient_dimension()
        drawn = tuple(QQ(rng.randint(1, 30)) / rng.randint(1, 30) for _ in range(d))
        for centres in ((1,) * d, midpoints(polytope), drawn):
            check_cones(name, polytope, centres)


def test_cones_pieces():
    checked = 0
    for entry in synth_fixtures():    # from test_config.sage
        for n, part in enumerate(cones_geometry.grid_parts(entry["polytope"], 5/2)):
            if n == 20:
                break
            check_cones((entry["id"], n), part, midpoints(part))
            checked += 1
    assert checked > 50, checked


def test_cones_wrong():
    polytope = polytopes.cross_polytope(3) + vector((2, 3, 5))
    vertices, generators, cones = cones_module.rescaled_cones(
        polytope.vertices_list(), polytope.inequalities_list(), (2, 3, 5), 3)
    i, rays, det = cones[4]
    for wrong in (cones[:-1],                                           # a cone left out
                  cones[:4] + [(i, rays, 2 * det)] + cones[5:],         # its determinant
                  cones[:4] + [(i, rays[:2] + ((rays[2][0], -rays[2][1]),), det)]
                  + cones[5:]):                                         # the sign of a ray
        try:
            cones_module.volume_ball(vertices, generators, wrong, 3)
        except ArithmeticError as exc:
            assert "Brion's formula" in str(exc), exc
        else:
            raise AssertionError(f"accepted: {wrong}")


def test_cones_precision():
    # a unit cube far from (1, 1, 1): the terms are about 10^18 times the volume
    cube = polytopes.hypercube(3, intervals="zero_one") + vector((10^6,) * 3)
    ball = check_cones("far cube", cube, (1, 1, 1))
    assert ball.parent().precision() > 64, ball


TESTS = {
    "cones/polytopes": (test_cones_polytopes, ("quick",)),
    "cones/pieces": (test_cones_pieces, ("quick",)),
    "cones/wrong": (test_cones_wrong, ("quick",)),
    "cones/precision": (test_cones_precision, ("quick",)),
}
