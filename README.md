# Sieve integrals by a Brion formula integrated along the radius

Computes rigorous approximations, as `RealBall` elements, of integrals of the
shape

$$ \int_P W(t) \frac{dt_1 \dotsb dt_d}{t_1 \dotsb t_d} $$

over rational polytopes $P$ in the open positive orthant, full-dimensional or on
the hyperplane $\sum_j t_j = 1$. The underlying method is to write the integral
as one over the standard simplex of a function given in closed form by Brion's
formula on the vertex cones of $P$, and integrates it by a cubature rule having
positive weights, with a rigorous bound on the error.

The user-end functions follow the same pattern (parameters, return values) as
those of the [`sieve_integral`](https://github.com/sarydrappeau/sieve_integral)
library, which computes the same type of integrals with another argument,
relying on LattE.

## Requirements

- SageMath (11.0.beta0 was used in the development process), with its Cython and FLINT.
- The module `number_theoretic_dde_solutions.py` of the `sieve_integral` library
  _op.cit._, for the Dickman and Buchstab functions. It is looked for in the
  directory named by the environment variable `SIEVE_INTEGRAL_CODE`, and
  otherwise in `../sieve_integral/code`; failing that, it is downloaded from the
  library's GitHub repository into `~/.cache/sieve_integral_brion`.

## Building

```
sage -python setup.py build_ext --inplace
```

Without this step, importing the package builds its compiled modules the first
time (set `SIEVE_BRION_AUTOBUILD=0` to prevent it).

## Usage

Make sure that the repository's root is on the Python path (that's the case when
Sage is started there). Then:

```
sage: from sieve_integral_brion import sieve_integral, sieve_integral_harman
sage: t1, t2, t3 = var("t1, t2, t3")
sage: sieve_integral([t1 + t2 + t3 == 1, 1/7 < t1, t1 < t2, t2 < t3])
[0.95691 +/- 4.40e-6]
sage: x, y = var("x, y")
sage: sieve_integral_harman([x + y == 1, 1/4 < x, x < y], (y, x), 1 + x)
[1.69212 +/- 1.45e-6]
```

The polytope is a `Polyhedron`, or an iterable of symbolic linear equalities and
inequalities. It is either full-dimensional, or on the hyperplane $\sum_j t_j =
1$, in which case the measure is $dt_1 \dotsb dt_{d-1}$.

- `sieve_integral(polytope_data, precision=20, facteur="auto", processes=None, verbose=0)`
  integrates $W = 1$.
- `sieve_integral_harman(polytope_data, buchstab_variables, integrand_polynomial_data=None, ...)`
  integrates $W(t) = B(t_r/t_s) F(t)$, where $B(u) = u\omega(u)$, $\omega$ being
  Buchstab's function, $(t_r, t_s)$ is `buchstab_variables`, and $F$ is a polynomial.
- `sieve_integral_factors(polytope_data, factors, polynomial=None, ...)` integrates
  $W(t) = F(t) \prod_f P_f(L_f(t))$, where the $P_f$ are Chebyshev series and
  the $L_f$ affine forms with values in $[-1, 1]$ on $P$.

The error bound is at most $2^{-p}$ on each piece, $p$ being `precision`, plus
the radii of the coefficients of $B$ or of the $P_f$. When setting
`facteur="auto"`, the polytope is cut by a grid of ratio 4, 2.5, 1.6, 1.3 or
1.15, chosen by its estimated cost; a number $f > 1$ is the ratio of the grid,
as in the library, and `None` leaves the polytope whole. `processes` is the
number of worker processes (by default, the number of cores minus one).

The parameters are those of the library's functions, except for `engine` and
`expansion`, which have no equivalent here.

`examples/` holds the 80 examples of the `sieve_integral` library (Chen,
Ford–Maynard, Maynard, Merikoski, Stadlmann). From the repository root,
`PYTHONPATH=$PWD sage examples/chen.sage` computes the examples of one file, and
`load("examples/chen.sage")` in a Sage session defines them so they can be run
individually (as `test_chen_C1(precision=...)` and so on).

`examples/h/` holds the library's computation of $h(\alpha, \beta)$, from the
preprint *Computing sieve integrals using LattE, and the density of integers
with a localized divisor* (`computation_of_h.sage`), with the associated
auxiliary files and its sample of values of $\bar h$. It calls
`sieve_integral_brion.api.integrate_many`, passing it the slices of the
polytopes $\Delta_F$ in one batch, with the option `"slice_negligible": 1` (we
replace a slice by its trivial bound if the latter is below $2^{-p}$) as in the
library. From that directory, `sage computation_of_h.sage` computes the three
example values of the library's notebook, and `load("computation_of_h.sage")` in
a Sage session defines `h_bar(alpha, beta, 1, precision=(p0, p1))`.

## Examples

Run `sage` from repository root. Then:

```
sage: from sieve_integral_brion import sieve_integral, sieve_integral_harman
```

Two integrals from $I_5$ of Ford and Maynard's work *On the theory of prime
producing sieves* (arXiv:2407.14368):

```
sage: nu = QQ(0.16623)
sage: var("x1, x2, x3, x4, x5")
(x1, x2, x3, x4, x5)
sage: P = [nu < x1, x1 < x2, x2 < x3, x3 < x4, x4 < x5, x1 + x2 + x3 + x4 + x5 == 1]
sage: sieve_integral(P, precision=40) # should be immediate
[0.000922248276 +/- 4.38e-13]
sage: sieve_integral(P, precision=200) # takes a second or two
[0.000922248276178148416005034535308788304614638585921421452968 +/- 7.78e-61]
sage: sieve_integral(P + [x3 + x4 < (1 - nu)/2], precision=200)
[0.000779581038785130900486971399665380941687819929102790008768 +/- 4.78e-61]
```

The integrals $I_5$ and of $I_6$ of Maynard's work *Primes with
restricted digits* (doi:10.1007/s00222-019-00865-6), with the weight
$B(z/t)$; and one six-dimensional integral from Stadlmann's work *On
the mean square gap between primes* (arXiv:2212.10867), with the
weight $B(a_7/a_6)$:

```
sage: var("u, v, w, t, z")
(u, v, w, t, z)
sage: th1, th2 = 9/25, 17/40
sage: P = [th2 - th1 < t, t < w, w < v, v < u, u < th1, u + 2*v < 1 - th1,
....:      u + v + 2*w < 1, u + v + w + 2*t < 1, th2 < u + v, u + v < 1 - th2,
....:      u + w > th2, u + t > th2, v + w < th1, v + t < th1, w + t < th1,
....:      u + v + w + t + z == 1]
sage: sieve_integral_harman(P, (z, t), precision=100) # takes a few seconds
[0.02830663963447893687040571981 +/- 5.16e-30]
sage: P = [th2 - th1 < t, t < w, w < v, v < u, u < th1, u + v < th1,
....:      u + v + w + t < th1, u + v + w + t + z == 1]
sage: sieve_integral_harman(P, (z, t), precision=100)
[0.02928285320419141881078837902 +/- 5.83e-30]
sage: var("a1, a2, a3, a4, a5, a6, a7")
(a1, a2, a3, a4, a5, a6, a7)
sage: P = [0.07 < a6, a6 < a5, a5 < a4, a4 < a3, a3 < a2, a2 < a1, a1 < 0.29,
....:      a2 < 0.145, a1 + 2*a2 < 0.71, a1 + a2 + a3 + 2*a4 < 0.71,
....:      a1 + a2 + a3 + a4 + a5 + a6 + a7 == 1]
sage: sieve_integral_harman(P, (a7, a6), precision=26)
[0.008274 +/- 9.21e-7]
```

The radius obtained might vary slightly: some parameters are adjusted
on the spot and may depend on the current CPU load.

$h(0.35, 0.37) = 1 - \bar h(0.35, 0.37, 1)$, at the precision `(50,
14)`. The script is loaded from its directory; `h_bar` returns $\bar
h_1$, $\bar h_2$, the error of the truncation in $k$, $\bar h$, and
the time in seconds:

```
sage: cd examples/h
...
sage: load("computation_of_h.sage")
sage: h_bar(0.35, 0.37, 1, precision=(50, 14))
([0.5139849433259 +/- 5.00e-14],
 [0.1 +/- 0.0151],
 [+/- 0.0349],
 [0.6 +/- 0.0639],
 17.71)
sage: 1 - _[3]
[0.4 +/- 0.0639]
```

## Method

The method and its proofs are in the mathematical document
[`mathematics/radial-brion.pdf`](mathematics/radial-brion.pdf); the path of a
computation through the code is in [`FLOWCHART.md`](FLOWCHART.md).

Let $P \subset \mathbb{R}_{>0}^d$ be a full-dimensional convex compact
polytope. Dividing each coordinate by the center of its range on $P$ leaves the
integral unchanged, and puts $t_j$ in an interval $[1 - \delta_j, 1 +
\delta_j]$, $\delta_j < 1$. The integral of $1/(t_1 \dotsb t_d)$ can be
rewritten as another integral over the standard simplex $\Delta$ of
$\mathbb{R}^d$ of an analytic function:

$$ \int_P \frac{dt_1 \dotsb dt_d}{t_1 \dotsb t_d} = \int_\Delta G(x) \, dx,
\qquad G(x) = (d-1)! \int_P \frac{dt_1 \dotsb dt_d}{\langle x, t\rangle^d}, $$

and Brion's formula gives $G$ in closed form (Theorem 2.3 of the mathematical
document):

$$ G(x) = -\sum_v c_v(x) \log \langle x, v\rangle, \qquad c_v(x) = \sum_{C \ni
v} \frac{|\det C|}{\prod_{g \in C} \langle x, g\rangle}, $$

where $v$ runs over the vertices of $P$, $C$ over the simplicial cones of a
triangulation of the tangent cone of $P$ at $v$, and $g$ over the rays of $C$,
primitive integer vectors along edges of $P$. To account for all examples, we
allow a weight inside the integral, of the shape $W(t) = \Phi(L(t))
Q(\psi(t)/t_s)$, where $\Phi$ and $Q = \sum_{n \le D} q_n y^n$ are polynomials
and $L$, $\psi$ affine form.

When $P$ lies inside the hyperplane $\sum_j t_j = 1$, we get a similar
expression with $G$ replaced by a finite sum of the same kind, with powers and
logarithms of the $\langle x, v\rangle$ (Theorem 3.3). If, additionnally, $W$ is
homogeneous of degree 0, then by a change of variables, we may reduce the
problem to a full $d-1$-dimensional integration (Section 3.8).

Either way, the integral of $G(x)$ over $\Delta$ is computed by Stroud's conical
product of Gauss–Jacobi rules, which has positive weights and is exact in a
certain degree $N$ (roughly twice the number of nodes in each coordinate). $G$
is evaluated at the nodes in the ball arithmetic of Arb. If $N\ge D$, the error
is bounded rigorously by

$$ 2 \operatorname{vol}(P) \sup_P |\Phi(L)| \sum_{n=0}^{D} |q_n| \binom{d+n-1}{n}
\sup_P |\psi|^n E^{(d+n)}_{N-n} $$

(Theorem 3.4; $2 \operatorname{vol}(P) E^{(d)}_N$ for $W = 1$), where $E^{(e)}_M$
is the sum of the absolute values of the coefficients beyond the degree $M$ of the
Chebyshev series of $(1 + \eta u)^{-e}$ on $[-1, 1]$, and
$\eta = 2\tau/(1 + \tau^2) \ge \max_j \delta_j$ for a rational $\tau$. These tails are rational,
computed exactly, and decay like $\tau^M$.

The polytope is cut into pieces on which the $\delta_j$ are smaller (see `facteur`
above). Each piece is given an error of at most $b = 2^{-p}$:
$(1 - 1/16 - 1/64) b$ for the bound above, which sets $N$; $b/16$ for the
coefficients of $B$ or of the $P_f$ left out of their series, whose radii are added
on top; and a target of $b/64$ for the radii of the values at the nodes, a node
whose value is wider being computed again at a higher precision. A piece whose
trivial bound, its volume times the maximum of the integrand, is below $2^{-10} b$
is replaced by that bound.

## Tests

The package contains 335 tests (53 quick, and 282 long), added as the
implementation went. They can be run from the repository root:

```
sage tests/run_tests.sage            # the quick tests
sage tests/run_tests.sage --long     # all of them
sage tests/run_tests.sage --long 'examples/*'    # the library's examples
sage tests/run_tests.sage --long 'h/*'           # the computation of h
```

In addition, there are 461 doctests. They can be run with:
```
sage -python -m sage.doctest sieve_integral_brion/*.py sieve_integral_brion/*.pyx
```
or
```
PYTHONPATH=$PWD sage -t sieve_integral_brion/*.py sieve_integral_brion/*.pyx
```

The examples' tests compare with the `sieve_integral` library's
values, kept in `tests/fixtures/example_references.json`, and those of
$h$ with `tests/fixtures/h_references.json` and the sample
`examples/h/hbar-echantillon.json`.

## Timings

A comparison timing against the `sieve_integral` library (commit 3811724, with
its default Chebyshev expansion and its split engine on the modified LattE) was
run on 2026-12-08. The package was at commit 9b24db1. Both programs ran in
parallel using 7 worker processes (Sage 11.0.beta0) on an 8-core machine. Each
computation was run once by each program, then three more times, alternating
between each method. The times given below are the wall-clock medians of these
three runs. Every value overlaps its reference and the other program's value.

| examples | library | package | speedup |
| --- | --- | --- | --- |
| all 80 | 153.8 s | 10.8 s | 14.3 |
| Chen (2 integrals) | 1.21 s | 0.02 s | 70 |
| Ford–Maynard (5) | 2.02 s | 0.13 s | 16.1 |
| Maynard (9) | 9.29 s | 2.46 s | 3.8 |
| Merikoski (5) | 4.86 s | 0.74 s | 6.6 |
| Stadlmann 40 and 41 (dimension 6) | 86.2 s | 2.92 s | 29.5 |
| Stadlmann, the other 57 | 50.3 s | 4.51 s | 11.1 |

Per example, the ratio goes from 0.71 to 102 (median 5.6): the package is
slower on stadlmann/37 and stadlmann/57 only, which take less than 0.1 s
either way. Its radii are smaller on all 80 examples (by a factor 9 for the
median).

$\bar h(\alpha, \beta)$ of `examples/h/`, with precision `(50, 14)`, comparing
the library's script and with the package's: times are the median of three runs
as above at (0.4, 0.6) and (0.45, 0.5), and a single run elsewhere (after a
warm-up, except for the last two points). We display the radii of $\bar h_2$.

| $(\alpha, \beta)$ | library | package | speedup |
| --- | --- | --- | --- |
| (0.4, 0.6) | 0.04 s, radius 6.9e-5 | 0.01 s, radius 2.3e-6 | 4.3 |
| (0.2, 0.31) | 0.09 s, radius 9.8e-5 | 0.09 s, radius 4.1e-5 | 1.0 |
| (0.3, 0.39) | 0.37 s, radius 6.1e-4 | 0.15 s, radius 1.2e-4 | 2.5 |
| (0.45, 0.5) | 0.68 s, radius 1.6e-3 | 0.24 s, radius 2.3e-4 | 2.8 |
| (0.4, 0.45) | 2.55 s, radius 3.1e-3 | 0.39 s, radius 5.1e-4 | 6.5 |
| (0.21, 0.24) | 23.8 s, radius 6.1e-3 | 3.10 s, radius 1.5e-3 | 7.7 |
| (0.34, 0.36) | 271 s, radius 3.5e-2 | 17.3 s, radius 9.3e-3 | 15.6 |
| (0.33, 0.35) | 326 s, radius 3.4e-2 | 20.3 s, radius 9.2e-3 | 16.1 |
