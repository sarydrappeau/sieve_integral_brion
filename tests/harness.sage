r"""
Shared helpers of the test suite, loaded by ``tests/run_tests.sage`` from the
repository root.
"""
import json
import os
import sys
from contextlib import contextmanager
from unittest import SkipTest

REPOSITORY = os.getcwd()
if not os.path.isdir(os.path.join(REPOSITORY, "sieve_integral_brion")):
    raise RuntimeError("run the test suite from the repository root: "
                       f"{REPOSITORY} has no sieve_integral_brion/")
if REPOSITORY not in sys.path:
    sys.path.insert(0, REPOSITORY)


@contextmanager
def environment(**values):
    r"""
    Run the body with the environment variables ``values`` set, ``None``
    meaning unset.
    """
    saved = {name: os.environ.get(name) for name in values}
    try:
        for name, value in values.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def reference_ball(entry):
    r"""
    The ball of an entry ``{"mid", "rad", "prec"}`` of a JSON reference file.
    """
    return RealBallField(int(entry["prec"]))(QQ(entry["mid"])).add_error(QQ(entry["rad"]))


def check_overlap(value, expected, what):
    r"""
    Raise ``AssertionError`` unless ``value`` overlaps ``expected``.
    """
    if not value.overlaps(expected):
        raise AssertionError(f"{what}: {value} does not overlap {expected}")
