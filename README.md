# Sieve integrals by a Brion formula integrated along the radius

Computes rigorous approximations, as `RealBall` elements, of integrals
of the shape

$$ \int_P W(t) \frac{dt_1 \dotsb dt_d}{t_1 \dotsb t_d} $$

over rational polytopes $P$ in the open positive orthant,
full-dimensional or on the hyperplane $\sum_j t_j = 1$. The underlying
method is to write the integral as one over the standard simplex of a
function given in closed form by Brion's formula on the vertex cones
of $P$, and integrates it by a cubature rule having positive weights,
with a rigorous bound on the error.

The user-end functions follow the same pattern (parameters, return
values) as those of the
[`sieve_integral`](https://github.com/sarydrappeau/sieve_integral)
library, which computes the same type of integrals with another
argument, relying on LattE.

## Requirements

- SageMath (11.0.beta0 was used in the development process), with its Cython and FLINT.
- The module `number_theoretic_dde_solutions.py` of the `sieve_integral`
  library _op.cit._, for the Dickman and Buchstab functions. It is looked for in the
  directory named by the environment variable `SIEVE_INTEGRAL_CODE`, and
  otherwise in `../sieve_integral/code`; failing that, it is downloaded from
  the library's GitHub repository into `~/.cache/sieve_integral_brion`.

## Building

```
sage -python setup.py build_ext --inplace
```

Without this step, importing the package builds its compiled modules the first time
(set `SIEVE_BRION_AUTOBUILD=0` to prevent it).

## Usage

Make sure that the repository's root is on the Python path (that's the case when Sage is started there).
Then:

```
sage: from sieve_integral_brion import sieve_integral, sieve_integral_harman
sage: t1, t2, t3 = var("t1, t2, t3")
sage: sieve_integral([t1 + t2 + t3 == 1, 1/7 < t1, t1 < t2, t2 < t3])
[0.95691 +/- 4.40e-6]
sage: x, y = var("x, y")
sage: sieve_integral_harman([x + y == 1, 1/4 < x, x < y], (y, x), 1 + x)
[1.69212 +/- 1.45e-6]
```

The polytope is a `Polyhedron`, or an iterable of symbolic linear equalities
and inequalities. It is either full-dimensional, or on the hyperplane
$\sum_j t_j = 1$, in which case the measure is $dt_1 \dotsb dt_{d-1}$.

- `sieve_integral(polytope_data, precision=20, facteur="auto", processes=None, verbose=0)`
  integrates $W = 1$.
- `sieve_integral_harman(polytope_data, buchstab_variables, integrand_polynomial_data=None, ...)`
  integrates $W(t) = B(t_r/t_s) F(t)$, where $B(u) = u\omega(u)$, $\omega$ being
  Buchstab's function, $(t_r, t_s)$ is `buchstab_variables`, and $F$ is a polynomial.
- `sieve_integral_factors(polytope_data, factors, polynomial=None, ...)` integrates
  $W(t) = F(t) \prod_f P_f(L_f(t))$, where the $P_f$ are Chebyshev series and
  the $L_f$ affine forms with values in $[-1, 1]$ on $P$.

The error bound is at most $2^{-p}$ on each piece, $p$ being `precision`,
plus the radii of the coefficients of $B$ or of the $P_f$. When setting
`facteur="auto"`, the polytope is cut by a grid of ratio 4, 2.5, 1.6, 1.3
or 1.15, chosen by its estimated cost; a number $f > 1$ is the ratio of the
grid, as in the library, and `None` leaves the polytope whole. `processes` is the number of worker
processes (by default, the number of cores minus one).

The parameters are those of the library's functions, except for `engine` and
`expansion`, which have no equivalent here.

`examples/` holds the 80 examples of the library (Chen, Ford–Maynard,
Maynard, Merikoski, Stadlmann), copied with these functions in place of its
own. From the repository root, `PYTHONPATH=$PWD sage examples/chen.sage`
computes those of one file, and `load("examples/chen.sage")` in a Sage session
started there defines them, as `test_chen_C1(precision=...)` and so on.

`examples/h/` holds the library's computation of $h(\alpha, \beta)$, from the
preprint *Computing sieve integrals using LattE, and the density of integers
with a localized divisor* (`computation_of_h.sage`), with the data it reads and
its sample of values of $\bar h$. The integrals over the slices of the
polytopes $\Delta_F$ go to `sieve_integral_brion.api.integrate_many` in one
batch, with the option `"slice_negligible": 1`: a slice whose trivial bound is
below $2^{-p}$ is bounded by it, as in the library. From that directory,
`sage computation_of_h.sage` computes the three example values of the library's
notebook, and `load("computation_of_h.sage")` in a Sage session started there
defines `h_bar(alpha, beta, 1, precision=(p0, p1))`.

## Tests

From the repository root:

```
sage tests/run_tests.sage            # the quick tests
sage tests/run_tests.sage --long     # all of them
sage tests/run_tests.sage --long 'examples/*'    # the library's examples
sage tests/run_tests.sage --long 'h/*'           # the computation of h
PYTHONPATH=$PWD sage -t --long sieve_integral_brion/*.py sieve_integral_brion/*.pyx
```

The examples' tests compare with the library's values, kept in
`tests/fixtures/example_references.json`, and those of $h$ with
`tests/fixtures/h_references.json` and the sample `examples/h/hbar-echantillon.json`.

## Timings

Against the `sieve_integral` library (commit 3811724, with its default
Chebyshev expansion and its split engine on the modified LattE), on
2026-12-08, the package at 5fa5703, on an idle 8-core machine, both
programs on their pool of 7 worker processes (Sage 11.0.beta0). Each
computation was run once by each program, then three more times, the two
alternating; the times are the wall-clock medians of these three runs.
Every value overlaps its reference and the other program's value.

| examples | library | package | ratio |
| --- | --- | --- | --- |
| all 80 | 148.4 s | 11.1 s | 13.3 |
| Chen (2) | 1.20 s | 0.02 s | 68 |
| Ford–Maynard (5) | 2.04 s | 0.12 s | 16.5 |
| Maynard (9) | 9.40 s | 2.43 s | 3.9 |
| Merikoski (5) | 4.68 s | 0.72 s | 6.5 |
| Stadlmann 40 and 41 (dimension 6) | 82.6 s | 3.28 s | 25.2 |
| Stadlmann, the other 57 | 48.5 s | 4.55 s | 10.7 |

Per example, the ratio goes from 0.66 to 96 (median 5.5): the package is
slower on stadlmann/37 and stadlmann/57 only, which take less than 0.1 s
either way. Its radii are smaller on all 80 examples (by a factor 9 for the
median).

$\bar h(\alpha, \beta)$ of `examples/h/`, at the precision `(50, 14)` of the
sample, with the library's script and with the package's: the times of
`h_bar`, the median of three runs as above at (0.4, 0.6) and (0.45, 0.5),
and a single run elsewhere (after a warm-up, but for the last two points),
and the radii of $\bar h_2$.

| $(\alpha, \beta)$ | library | package | ratio |
| --- | --- | --- | --- |
| (0.4, 0.6) | 0.04 s, radius 6.9e-5 | 0.01 s, radius 2.3e-6 | 4.6 |
| (0.2, 0.31) | 0.09 s, radius 9.8e-5 | 0.09 s, radius 4.1e-5 | 1.0 |
| (0.3, 0.39) | 0.34 s, radius 6.1e-4 | 0.15 s, radius 1.2e-4 | 2.4 |
| (0.45, 0.5) | 0.63 s, radius 1.6e-3 | 0.23 s, radius 2.3e-4 | 2.8 |
| (0.4, 0.45) | 2.41 s, radius 3.1e-3 | 0.38 s, radius 5.1e-4 | 6.4 |
| (0.21, 0.24) | 23.0 s, radius 6.1e-3 | 3.02 s, radius 1.5e-3 | 7.6 |
| (0.34, 0.36) | 276 s, radius 3.5e-2 | 18.3 s, radius 9.2e-3 | 15.1 |
| (0.33, 0.35) | 338 s, radius 3.4e-2 | 20.9 s, radius 9.3e-3 | 16.2 |
