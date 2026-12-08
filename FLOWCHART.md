# Flowchart describing the algorithm's present implementation

The following four flowcharts describe how the present package
computes an integral. Each flowchart details a box of the one before
it:

1. the whole computation (`integrate_many`, `integrate_pieces`);
2. one `Refine` task (`refine`: cut the polytope, or integrate it);
3. the preparation of a piece (`prepare_piece`);
4. the evaluation of a prepared piece (`rule_sum`, `BrionSum`).

In the charts :

- a blue box is a function (`module.function`),
- a yellow rounded box is an object passed along,
- a diamond is a choice,
- and a red box is an error.

The objects are described in the [table at the end](#the-objects). The sections of
[`mathematics/radial-brion.pdf`](mathematics/radial-brion.pdf) give the mathematics.

## 1. The whole computation

`sieve_integral`, `sieve_integral_harman` and `sieve_integral_factors` check
their input, turn it into tasks, and call `integrate_many`. For Buchstab's
function there is one task per interval of analyticity (where it is given by one
Chebyshev series); otherwise there is a single task. For `k ≤ 1`,
`sieve_integral` does not call `integrate_many`, and instead computes the
integral using an explicit expression as logarithms. `h_bar2`
(`examples/h/computation_of_h.sage`) makes one task per slice of the polytopes
`Δ_F`, and calls `integrate_many` directly.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 600}}}%%
flowchart TD
  user["api.sieve_integral<br/>api.sieve_integral_harman<br/>api.sieve_integral_factors"]:::fn
  user --> tasks(["tasks: (ieqs, eqns, Integrand, options)"]):::obj
  tasks --> many["api.integrate_many"]:::fn
  many --> dim{"dimension k of<br/>the integral?"}
  dim -->|"k ≤ 1"| closed["segments.closed_form_integral"]:::fn
  dim -->|"k ≥ 2"| forms["integrand.with_essential_forms:<br/>variables of F"]:::fn
  forms --> homogeneous{"on Σ t_j = 1, with W<br/>homogeneous of degree 0?"}
  homogeneous -->|"yes"| section["api.section: the polytope of t_s = 1<br/>in the cone over it, one dimension less"]:::fn
  homogeneous -->|"no"| root["api.grids: ratios of the grids"]:::fn
  section --> root
  root --> refine0(["one Refine per task:<br/>Problem, ieqs, grids, negligible"]):::obj
  refine0 --> queue

  subgraph parent ["evaluate.integrate_pieces, in the parent process"]
    queue[["queue of tasks<br/>(Chunk before Refine)"]]:::store
    big[["BigPiece: the state of each<br/>piece summed in chunks"]]:::store
    mkchunks["evaluate.chunks<br/>split the first index of the rule into ranges"]:::fn
    chunkobj(["several Chunk per big piece:<br/>piece, RuleConfig, range [lo, hi)"]):::obj
    redo["evaluate.reconfigure<br/>(chart 4)"]:::fn
    values[["values: list of balls"]]:::store
  end

  subgraph worker ["in a worker process"]
    run["evaluate.run_task"]:::fn
    refine["evaluate.refine<br/>(chart 2)"]:::fn
    sumchunk["evaluate.sum_chunk<br/>(chart 4)"]:::fn
    kids(["cut: a Refine<br/>per part"]):::obj
    small(["integrated:<br/>a ball"]):::obj
    bigobj(["too much work<br/>for one task: Big"]):::obj
    part(["a ball,<br/>or Singular"]):::obj
  end

  queue -->|"a task"| run
  run -->|"Refine"| refine
  run -->|"Chunk"| sumchunk
  refine --> kids
  refine --> small
  refine --> bigobj
  sumchunk --> part
  kids --> queue
  small --> values
  bigobj --> big
  part --> big
  big -->|"new piece"| mkchunks
  mkchunks --> chunkobj
  chunkobj --> queue
  big -->|"all chunks done,<br/>one was Singular"| redo
  redo -->|"new RuleConfig"| mkchunks
  big -->|"all chunks done, none<br/>Singular: their balls, and<br/>the error of the piece"| values
  values --> sum["api.integrate_many:<br/>sort the balls, add them up"]:::fn
  closed -->|"a ball"| sum
  sum --> result(["a ball containing the integral"]):::obj

  classDef fn fill:#dbeafe,stroke:#2563eb,color:#111827
  classDef obj fill:#fef3c7,stroke:#d97706,color:#111827
  classDef store fill:#e5e7eb,stroke:#4b5563,color:#111827
  classDef err fill:#fee2e2,stroke:#dc2626,color:#111827
```

- `k` is the number of variables of integration: `d`, or `d − 1` if the polytope
  lies on `Σ t_j = 1`. (A polytope of dimension less than `k` has integral 0.)
- The weight `W` is homogeneous of degree 0 when `F` is constant on `Σ t_j = 1`
  and there is no factor `P_f(L_f(t))`. Its integral is then reduced to one over
  a full-dimensional polytope of `ℝ^{d−1}`, namely the section `t_s = 1` of the
  cone over the polytope (Section 3.8). With a factor `B(t_r/t_s)`, the section
  is taken at `t_s = 1`, and `B(t_r)` becomes a factor `P_f(L_f(u))`; otherwise
  `t_s` is the coordinate of largest least value.
- `negligible` is the option `slice_negligible` of the task, if given: a polytope
  whose trivial bound is below `slice_negligible` times `2^-p` is replaced by that
  bound before it is cut (chart 2).
- With `processes=1`, or while there is only one task, `run_task` runs in the parent
  process.
- The loop ends when the queue is empty and no task is running.
- The `Chunk` tasks are made in the parent process, when a `Refine` task returns a
  `Big` piece. Each of them sums about `CHUNK_WORK` operations (0.2 to 0.3 s).
- If a chunk is `Singular`, the parent waits for the other chunks of the piece, then
  changes the rule and makes new chunks for the whole piece.
- `run_task` also returns the changes the task made to `evaluate.counts`, which the
  parent adds to its own.

## 2. One `Refine` task: cut, or integrate

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 600}}}%%
flowchart TD
  task(["Refine: problem, ieqs, grids,<br/>piece, seconds, negligible"]):::obj
  task --> has{"already prepared?<br/>(piece given)"}
  has -->|"yes"| trivial
  has -->|"no"| fixed{"exactly one grid (a fixed<br/>facteur), and no negligible?"}
  fixed -->|"no"| prep["evaluate.prepared<br/>→ pieces.prepare_piece (chart 3)"]:::fn
  prep -->|"DegreeTooHigh:<br/>polytope too wide"| left{"a grid left?"}
  left -->|"no"| error["DegreeTooHigh is raised"]:::err
  left -->|"yes"| cut
  prep -->|"piece, seconds"| one{"exactly one grid, and<br/>the piece not Trivial?"}
  one -->|"yes"| cut
  one -->|"no"| trivial
  fixed -->|"yes"| cut["geometry.grid_parts<br/>cut by the first grid"]:::fn
  cut --> blind(["a Refine per part, not prepared,<br/>with the remaining grids"]):::obj

  trivial{"Trivial?"}
  trivial -->|"yes"| bound["evaluate.evaluate_piece"]:::fn
  bound --> ball
  trivial -->|"no"| worth{"a grid left, and<br/>worth trying?"}
  worth -->|"yes"| parts["evaluate.prepared_parts: cut by the next grid<br/>(geometry.grid_parts), prepare each part (chart 3)"]:::fn
  parts --> cheaper{"cost of the parts<br/>against the piece?"}
  cheaper -->|"lower"| children(["a Refine per part, prepared,<br/>with the finer grids"]):::obj
  cheaper -->|"a little higher:<br/>try the next grid"| worth
  cheaper -->|"too high: stop"| size
  worth -->|"no"| size{"work above<br/>CHUNK_WORK?"}
  size -->|"yes"| bigobj(["Big: the prepared piece, which the<br/>parent splits into Chunk tasks (chart 1)"]):::obj
  size -->|"no"| integrate["evaluate.integrate_piece<br/>(chart 4)"]:::fn
  integrate --> ball(["a ball"]):::obj

  classDef fn fill:#dbeafe,stroke:#2563eb,color:#111827
  classDef obj fill:#fef3c7,stroke:#d97706,color:#111827
  classDef err fill:#fee2e2,stroke:#dc2626,color:#111827
```

- The grids are `4, 2.5, 1.6, 1.3, 1.15` with `facteur="auto"`, a single one with a
  number, none with `None`.
- A polytope is prepared with the threshold `negligible` for its trivial bound, if
  the task has one. Its parts are prepared with the default threshold.
- The cost of a piece (`evaluate.cost`) is the work of its cubature rule plus
  the CPU time of its preparation, in the same unit (`SECONDS_PER_WORK`).
- "Worth trying": the work of the piece is at least `SMALL_PIECE = 3` times the cost
  of its preparation.
- "Too high": when cost is above `GIVE_UP = 3/2` times the piece, or above the
  previous grid. `prepared_parts` stops cutting as soon as this happens.
- A grid which has no line across the polytope is skipped.
- The polytopes of the parts are built by `geometry.polytope_from_inequalities`.

## 3. The preparation of a piece

`pieces.prepare_piece` computes everything that does not depend on the nodes: the
cones in exact integer arithmetic (FLINT), the volume in ball arithmetic (Arb), the
weight and the bound on the error in exact rational arithmetic.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 600}}}%%
flowchart TD
  input(["polytope, border, precision p, Integrand,<br/>centres (by default, the midpoints<br/>of the ranges), negligible"]):::obj
  input --> vc["_cones.rescaled_cones<br/>the vertex cones of the rescaled polytope:<br/>rays, pulling triangulation, determinants"]:::fn
  vc -->|"vertices, generators, cones"| vol["_cones.volume_ball<br/>Brion's formula for the volume"]:::fn
  vol -->|"bound on the volume"| rw["integrand.recentred_weight"]:::fn
  rw -->|"RecentredWeight"| triv{"trivial bound below<br/>negligible times 2^-p?"}
  triv -->|"yes"| trivial(["Trivial: centre, radius"]):::obj
  triv -->|"no"| rate["chebyshev.chebyshev_inverse_rate"]:::fn
  rate -->|"rate of convergence"| ws["integrand.weight_structure<br/>truncate the series of the weight"]:::fn
  ws -->|"WeightStructure"| deg["pieces.least_degree<br/>(truncation_bound)"]:::fn
  deg -->|"none up to 2047"| high["DegreeTooHigh"]:::err
  deg -->|"degree N"| conf["rules.choose_config<br/>(geometry.bad_pairs)"]:::fn
  conf -->|"RuleConfig: order, ms"| piece(["PreparedPiece"]):::obj

  classDef fn fill:#dbeafe,stroke:#2563eb,color:#111827
  classDef obj fill:#fef3c7,stroke:#d97706,color:#111827
  classDef err fill:#fee2e2,stroke:#dc2626,color:#111827
```

- The coordinates are divided by the centres (Section 2.1), and each ray is stored
  once, with its opposite.
- The trivial bound is the volume times a bound on the integrand. `negligible` is
  `2^-10` by default (`pieces.NEGLIGIBLE`).
- `choose_config` picks the order of the coordinates and the numbers of nodes so as
  to avoid the singular nodes it can foresee (`bad_pairs`).

## 4. The evaluation of a prepared piece

A small piece is summed within its `Refine` task, a big one by several `Chunk`
tasks. Both use `rule_sum`, and both change the rule in the same way if it has
singular nodes.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 600}}}%%
flowchart TD
  small(["PreparedPiece of a small piece"]):::obj --> ip["evaluate.integrate_piece"]:::fn
  ip -->|"piece, RuleConfig"| ep["evaluate.evaluate_piece"]:::fn
  ep -->|"all the nodes"| rs
  chunk(["Chunk, made by evaluate.chunks (chart 1):<br/>problem, piece, config, lo, hi, key"]):::obj --> sc["evaluate.sum_chunk"]:::fn
  sc -->|"nodes of first index<br/>in [lo, hi)"| rs

  rs["evaluate.rule_sum"]:::fn
  rs --> bs["evaluate.brion_sum<br/>(rules.conical_factors → gauss_jacobi)"]:::fn
  bs -->|"nodes and weights,<br/>data of the piece"| kernel["_brion_sum.BrionSum, then its method run<br/>Brion's formula at each node, in Arb"]:::fn
  kernel -->|"sum, failed nodes"| failed{"failed nodes?"}
  failed -->|"none"| done(["a ball: the sum of the rule"]):::obj
  failed -->|"yes: these nodes again,<br/>at twice the precision"| bs
  failed -->|"still failing at 4 times<br/>the precision, and on<br/>a singular hyperplane"| sing["SingularNode is raised"]:::err
  failed -->|"still failing at 16 times<br/>the precision"| stop["ArithmeticError is raised"]:::err

  done --> value(["small piece: ball + error of the piece<br/>chunk: ball (the parent adds the error, once)"]):::obj

  sing --> attempt{"which configuration<br/>has failed?"}
  attempt -->|"the 1st, 2nd or 3rd"| rec["evaluate.reconfigure"]:::fn
  attempt -->|"the 4th"| stop
  rec --> again(["new RuleConfig<br/>(and new PreparedPiece the 3rd time):<br/>the whole piece is summed again"]):::obj

  classDef fn fill:#dbeafe,stroke:#2563eb,color:#111827
  classDef obj fill:#fef3c7,stroke:#d97706,color:#111827
  classDef err fill:#fee2e2,stroke:#dc2626,color:#111827
```

- The first precision is `p + 80` bits, rounded up to a multiple of 64
  (`evaluate.start_precision`).
- A node fails if the value there is not finite, or if its radius is above the
  tolerance of the piece.
- A node is on a singular hyperplane if some `⟨x, g⟩` contains 0 there, `g` being a
  ray of a cone (Remark 2.4).
- `reconfigure` tries in turn: one more node in the last direction; a random order of
  the coordinates (both by `rules.next_config`); the piece prepared again around
  slightly moved centres (`pieces.perturbed_centres`, then chart 3).
- For a small piece, `integrate_piece` catches `SingularNode` and loops. For a big
  one, `sum_chunk` returns `Singular` instead, and the loop is in the parent process
  (chart 1).

## The objects

| object | defined in | contents | made by | used by |
| --- | --- | --- | --- | --- |
| task | a tuple | inequalities, equations, `Integrand`, options (`precision`, `facteur`, `slice_negligible`) | the `sieve_integral*` functions, `h_bar2` | `integrate_many` |
| `Integrand` | `integrand.py` | the weight: polynomial `F`, Chebyshev factors, ratio factor, whether it is known to be ≥ 0, essential forms of `F` | the `sieve_integral*` functions, `h_bar2`, `section` | `prepare_piece`, `closed_form_integral` |
| `Problem` | `evaluate.py` | what the pieces of one task share: `Integrand`, `border`, precision `p`, field of the result | `integrate_many` | every `Refine` and `Chunk` |
| `Refine` | `evaluate.py` | `Problem`, inequalities of the polytope, grids left to try, threshold `negligible`; and if already prepared, the piece and the time it took | `integrate_many`, `refine` | `refine` |
| `Trivial` | `pieces.py` | centre and radius of an interval containing the integral | `prepare_piece` | `evaluate_piece` |
| `PreparedPiece` | `pieces.py` | vertices, generators and cones of the rescaled polytope; data of the weight; degree and `RuleConfig`; bound on the error; tolerance at the nodes | `prepare_piece` | `rule_sum` |
| `RuleConfig` | `rules.py` | order of the coordinates, number of nodes in each direction | `choose_config`, `next_config` | `brion_sum` |
| `Big` | `evaluate.py` | a `PreparedPiece` too long to sum in one task | `refine` | `integrate_pieces` |
| `BigPiece` | `evaluate.py` | its progress in the parent: configuration, attempt, chunks left, their balls | `integrate_pieces` | `integrate_pieces` |
| `Chunk` | `evaluate.py` | `Problem`, `PreparedPiece`, `RuleConfig`, range `[lo, hi)` of the first index, `key` of the `BigPiece` | `chunks` | `sum_chunk` |
| `Singular` | `evaluate.py` | message of a chunk with singular nodes | `sum_chunk` | `integrate_pieces` |
| `counts` | `evaluate.py` | numbers of pieces, nodes, retries and so on, and times; one copy per process | `refine`, `rule_sum`, `reconfigure`… | `integrate_many` (`verbose`) |
