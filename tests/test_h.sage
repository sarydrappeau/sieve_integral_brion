r"""
The computation of `\bar h(\alpha, \beta)` of ``examples/h/computation_of_h.sage``,
copied from the ``sieve_integral`` library, whose ``h_bar2`` integrates by the
package: its three example values against the library's references and the
values printed by its notebook (``tests/fixtures/h_references.json``),
`\bar h(0.4, 0.6)` against `\bar h(0.4, 0.5)`, the same density, and, in the
long tests, `\bar h_2` and `\bar h` against the library's sample
``examples/h/hbar-echantillon.json``: every tenth of its points which took
the library less than ``H_CHEAP_SECONDS``, and its ``H_HEAVY`` slowest ones.
No rule meets a singular node.

The script is loaded once, from its directory, into a namespace of its own.
"""
import sage.repl.load

from sieve_integral_brion import evaluate as h_evaluate

H_DIRECTORY = os.path.join(REPOSITORY, "examples", "h")

with open(os.path.join(REPOSITORY, "tests", "fixtures", "h_references.json")) as _f:
    H_REFERENCES = json.load(_f)

with open(os.path.join(H_DIRECTORY, "hbar-echantillon.json")) as _f:
    H_SAMPLE = json.load(_f)["entries"]

# the precision of the sample
H_SAMPLE_PRECISION = (50, 14)

# the points of the sample computed by the long tests: every tenth of those
# which took the library less than this many seconds, on one process, and
# the slowest ones
H_CHEAP_SECONDS = 10
H_HEAVY = 3

_h_values = {}


def h_namespace():
    r"""
    The namespace of ``examples/h/computation_of_h.sage``, loaded once.
    """
    if "namespace" not in _h_values:
        namespace = {}
        exec("from sage.all import *", namespace)
        here = os.getcwd()
        os.chdir(H_DIRECTORY)
        try:
            sage.repl.load.load("computation_of_h.sage", namespace)
        finally:
            os.chdir(here)
        _h_values["namespace"] = namespace
    return _h_values["namespace"]


def h_computed(key, function):
    r"""
    The value of ``function()``, computed once for ``key``; raise
    ``AssertionError`` if a singular node was met.
    """
    if key not in _h_values:
        singular = h_evaluate.counts["singular"]
        value = function()
        singular = h_evaluate.counts["singular"] - singular
        assert singular == 0, f"{key}: {singular} singular nodes"
        _h_values[key] = value
    return _h_values[key]


def h_example(name):
    r"""
    The five components of ``h_bar`` for the example value ``name``.
    """
    return h_computed(name, lambda: h_namespace()["H_EXAMPLES"][name](verbose=False))


def h_bar_value(a, b, precision, processes=None):
    r"""
    The five components of ``h_bar(a, b, 1, precision)``.
    """
    return h_computed((a, b, precision), lambda: h_namespace()["h_bar"](
        a, b, 1, precision=precision, processes=processes))


def h_registry():
    names = set(h_namespace()["H_EXAMPLES"])
    assert names == set(H_REFERENCES["references"]), (
        names.symmetric_difference(H_REFERENCES["references"]))


def h_reference_test(name, kind):
    def test():
        check_overlap(h_example(name)[3], reference_ball(H_REFERENCES[kind][name]),
                      f"{name} against the library's {kind}")
    return test


def h_beta_above_half():
    # for beta >= 1/2 and alpha + beta <= 1, h_bar(alpha, beta) = h_bar(alpha,
    # 1/2); the slices differ, eta being 0.2 and 0.1
    half = h_bar_value(QQ(2/5), QQ(1/2), (50, 14))[3]
    check_overlap(h_example("h/0.4-0.6")[3], half, "h_bar(0.4, 0.6) against h_bar(0.4, 0.5)")


def h_sample_points():
    r"""
    The entries of the sample computed by the long tests, by name.
    """
    cheap = [entry for entry in H_SAMPLE if entry[2][4] < H_CHEAP_SECONDS]
    heavy = sorted(H_SAMPLE, key=lambda entry: -entry[2][4])[:H_HEAVY]
    return {f"{float(QQ(entry[0]))}-{float(QQ(entry[1]))}": entry
            for entry in cheap[::10] + heavy}


def h_sample_test(entry):
    def test():
        a, b, (_, h2, _, total, seconds) = entry
        # the library computed the sample on one process
        value = h_bar_value(QQ(a), QQ(b), H_SAMPLE_PRECISION,
                            1 if seconds < H_CHEAP_SECONDS else None)
        check_overlap(value[1], reference_ball(h2), f"h_bar2({a}, {b}) against the sample")
        check_overlap(value[3], reference_ball(total), f"h_bar({a}, {b}) against the sample")
    return test


TESTS = {"h/registry": (h_registry, ("quick",)),
         "h/beta-above-half": (h_beta_above_half, ("quick",))}
for _kind, _label in (("references", "reference"), ("notebook", "notebook")):
    for _name in H_REFERENCES[_kind]:
        TESTS[f"h/{_label}/{_name[2:]}"] = (h_reference_test(_name, _kind), ("quick",))
for _name, _entry in h_sample_points().items():
    TESTS[f"h/sample/{_name}"] = (h_sample_test(_entry), ("long",))
