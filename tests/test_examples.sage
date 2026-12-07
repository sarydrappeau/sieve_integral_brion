r"""
The examples of ``examples/``, copied from the ``sieve_integral`` library: each
value overlaps the library's reference (``tests/fixtures/example_references.json``)
and its own value at ten more bits, and no rule meets a singular node. All these
tests are long.

Each example file is loaded into a namespace of its own, so that the runner's
globals and the files' symbolic variables are left alone.
"""
import sage.repl.load

from sieve_integral_brion import evaluate as examples_evaluate

EXAMPLE_FILES = {"chen": "CHEN_EXAMPLES", "ford_maynard": "FORD_MAYNARD_EXAMPLES",
                 "maynard": "MAYNARD_EXAMPLES", "merikoski": "MERIKOSKI_EXAMPLES",
                 "stadlmann": "STADLMANN_EXAMPLES"}

with open(os.path.join(REPOSITORY, "tests", "fixtures", "example_references.json")) as _f:
    EXAMPLE_REFERENCES = json.load(_f)["examples"]

_example_values = {}


def examples_registry():
    r"""
    The examples of ``examples/``, by name, loaded once.
    """
    if "registry" not in _example_values:
        registry = {}
        for name, examples in EXAMPLE_FILES.items():
            namespace = {}
            exec("from sage.all import *", namespace)
            sage.repl.load.load(os.path.join(REPOSITORY, "examples", f"{name}.sage"),
                                namespace)
            registry.update(namespace[examples])
        _example_values["registry"] = registry
    return _example_values["registry"]


def example_value(name, extra_bits=0):
    r"""
    The value of the example ``name`` at ``extra_bits`` more than the precision
    of its reference, computed once; raise ``AssertionError`` if a singular node
    was met.
    """
    key = (name, extra_bits)
    if key not in _example_values:
        singular = examples_evaluate.counts["singular"]
        precision = int(EXAMPLE_REFERENCES[name]["precision"]) + extra_bits
        value = examples_registry()[name](precision=precision)
        singular = examples_evaluate.counts["singular"] - singular
        assert singular == 0, f"{name} at +{extra_bits} bits: {singular} singular nodes"
        _example_values[key] = value
    return _example_values[key]


def test_examples_registry():
    names = set(examples_registry())
    assert names == set(EXAMPLE_REFERENCES), names.symmetric_difference(EXAMPLE_REFERENCES)


def examples_reference_test(name):
    def test():
        check_overlap(example_value(name), reference_ball(EXAMPLE_REFERENCES[name]),
                      f"{name} against the library's reference")
    return test


def examples_plus10_test(name):
    def test():
        check_overlap(example_value(name), example_value(name, 10),
                      f"{name} against its value at ten more bits")
    return test


TESTS = {"examples/registry": (test_examples_registry, ("long",))}
for _name in EXAMPLE_REFERENCES:
    TESTS[f"examples/reference/{_name}"] = (examples_reference_test(_name), ("long",))
    TESTS[f"examples/plus10/{_name}"] = (examples_plus10_test(_name), ("long",))
