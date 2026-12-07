r"""
Tests from Section 2.5.1 of the preprint -- Chen's work.

Copied from ``Examples/tests_chen.sage`` of the ``sieve_integral``
library, extracted from its notebook ``Tests-Chen.ipynb``; the
functions are the package's. From the repository root::

    PYTHONPATH=$PWD sage examples/chen.sage

or, from a Sage session started there::

    sage: load("examples/chen.sage")
    sage: test_chen_C1(precision=40)

The examples are also registered in ``CHEN_EXAMPLES``, which
``tests/test_examples.sage`` collects. The
default precisions are the ones the notebook uses.
"""

from sieve_integral_brion import sieve_integral

var("t1, t2, t3")


# Integral C1 = I^*(P), where P = {1/10 < t1 < 1/3 < t2 < t3}.

chen_P0 = {t1 > 1/10,
           t1 < 1/3,
           t2 > 1/3,
           t3 > t2,
           t1 + t2 + t3 == 1}


def test_chen_C1(precision=40, verbose=0):
    return sieve_integral(chen_P0, precision=precision, verbose=verbose)


# Integral C2 = I(P1) - I(P2)/2 - I(P3)/2, where
#   P1 = {1 < t3 < t2 - 1 < t1 - 2 < 2},
#   P2 = {1 < t3 < t2 - 1 < 3 - 10 t1 < 2},
#   P3 = {1 < t3 < t2 - 1 < 10 t1 - 2 < 2}.

chen_P1 = {1 < t3,
           t3 < t2 - 1,
           t2 - 1 < t1 - 2,
           t1 - 2 < 2}
chen_P2 = {1 < t3,
           t3 < t2 - 1,
           t2 - 1 < 3 - 10*t1,
           3 - 10*t1 < 2}
chen_P3 = {1 < t3,
           t3 < t2 - 1,
           t2 - 1 < 10*t1 - 2,
           10*t1 - 2 < 2}


def test_chen_C2(precision=40, verbose=0):
    v = [sieve_integral(Q, precision=precision, verbose=verbose)
         for Q in [chen_P1, chen_P2, chen_P3]]
    return v[0] - 1/2 * (v[1] + v[2])


CHEN_EXAMPLES = {
    "chen/C1": test_chen_C1,
    "chen/C2": test_chen_C2,
}


# Running this file directly computes every example above. ``__name__`` is
# "__main__" both when a .sage file is run as a script and when it is
# ``load``ed into a session, so it cannot tell the two apart; ``sys.argv[0]``
# names the preparsed script only in the first case.
import os as _os
import sys as _sys

if _os.path.basename(_sys.argv[0]).startswith("chen."):
    for _name, _test in CHEN_EXAMPLES.items():
        print(_name, "=", _test())
