# Design-space exploration — `silk.optimize`

`silk.optimize` samples and drives circuit design points; it does not search
for the best one. Pass Variables into the circuit, collect them in a VariableSpace,
and evaluate sampled or externally proposed points with Optimizer. A `Variable` is created —
usually via `pdk.<device>.<param>.variable(name=, value=, bounds=)`, which
pulls its bounds from the PDK catalog, or directly via `Variable(name,
value=, bounds=)` for a behavioral-model knob — and passed as a device
parameter at construction time. A `VariableSpace` collects a list of variables;
`space.sample(n, method=...)` generates joint `{name: value}` design points,
and `space.apply(point)` writes each value back onto its variable. Because
the variable object *is* the parameter (not a copy of its value), the next
`generate_netlist()` picks up the new value automatically — no re-wiring
step. `Optimizer` wraps a testbench and a `VariableSpace` into a single
`evaluate(point) → record` call.

```python
from silk import Variable, load_pdk
from silk.optimize import VariableSpace

pdk = load_pdk('sky130')

w_n = pdk.nmos1p8.w.variable(name='w_n', value=1.0, bounds=(0.42, 20.0))
l   = pdk.nmos1p8.l.variable(name='l',   value=0.15, bounds=(0.15, 1.0))

# w_n / l are passed as device parameters at construction time — the link
# is the object identity, not a snapshot of .value at this point.
mn = pdk.nmos1p8('mn', d='out', g='in', s='0', b='0', w=w_n, l=l)

space = VariableSpace([w_n, l])
```

Use `VariableSpace(mod.variables())` to collect variables already attached to
a circuit and its placed child modules. This includes device parameters,
source and waveform parameters, ideal passives, expression inputs and
behavioral-model parameters. Shared variables appear once; distinct variables
with the same name need distinct dictionary keys when constructing the space.
Behavioral models still read a plain variable parameter through
`params['k'].value`.

Discovery reads stored values without running models or drawing statistical
samples. It includes variables inside `Normal.nominal`/`sigma` and
`Uniform.low`/`high`, and inside standard containers and object-bearing NumPy
arrays. Nested statistical declarations are still unsupported when attaching
or running a model. Arbitrary object attributes, callable internals and SPICE
text are not searched. Unplaced `add_submodule` registrations and legacy
`add_element` parameter lists or `PassiveBase.value` storage are also excluded.

When a catalog parameter declares `allowed`, both
`pdk.<device>.<param>.variable(...)` and `pdk.<device>.variable(param, ...)`
create a categorical Variable. Its categories are the legal values in your
author units. Pass `categories=` to select a subset in your preferred
order, or `bounds=` to restrict the domain further. The resulting domain
must contain at least one value and any supplied initial value. Categorical
device Variables use linear scale and take no resolution. Grid, LHS and
Halton sampling and the Optimizer select from the resulting categories.

## Bounds

`pdk.<device>.<param>.variable(...)` derives `bounds` from the PDK catalog
when you don't pass one explicitly. A catalog entry with no declared upper
limit comes back as `(lo, None)`. `validate()` and `clip()` treat a
`None` end as unbounded. Sampling a continuous or integer variable needs a finite interval, and calling `space.sample()` on a
variable with an open bound raises a `ValueError` naming the variable and
telling you to supply finite bounds:

```python
unbounded_w = pdk.nmos1p8.w.variable(name='w_n', value=1.0)
print(unbounded_w.bounds)          # (0.42, None)

try:
    VariableSpace([unbounded_w]).sample(5)
except ValueError as exc:
    print(exc)
# Cannot sample — variable(s) with unbounded end(s): 'w_n'
# (bounds=(0.42, None)). Sampling needs finite (min, max); PDK catalogs
# often set no upper limit, so pass bounds explicitly, e.g.
# pdk.nmos1p8.w.variable(name='w_n', value=1.0, bounds=(0.42, 20.0)).
```

The fix is to pass `bounds=(lo, hi)` explicitly at `.variable()` time, as in
the example above.

## Sampling methods

`Variable.sample(n, method='random', *, seed=0)`,
`VariableSpace.sample(n, method='random', *, seed=0)` and `Optimizer.sweep(..., seed=0)`
use a fresh NumPy generator per call. The same integer seed reproduces the
same points; the default is **0**, so repeating a call repeats its points.
Pass a different seed to select another reproducible draw, or `seed=None`
for fresh OS entropy. Booleans and non-integers raise `TypeError`; negative
integers raise `ValueError`. Python and NumPy global random states are untouched.
One generator is shared across all variables and groups in a space sample;
`sweep` forwards its seed to that sample.

Halton/grid values are independent of the seed for numeric and categorical
variables. Categorical random/LHS retain seeded random draws in both APIs.
For positive `n`, categorical grid enumerates every category once in declared
order in both `Variable.sample` and `VariableSpace.sample`, regardless of `n`;
`n=0` returns no samples. A space grid combines these with other variables in
the cross-product of groups and ungrouped columns.

For related numeric variables, pass `groups=[[w_n, l]]` to the
`VariableSpace` constructor. Variables in a group share the LHS stratum
permutation and the Halton base. Variables outside groups are independent.
Grid sampling steps grouped variables together through their grid columns by
index. Each group must have equal actual column lengths; mismatches raise
`ValueError` naming every variable and its count in that group. This includes
categorical columns (all categories) and resolution-limited numeric columns
(which may have fewer than `n` values). Groups and ungrouped variables cross in
the order of their first member in the variable declaration; each output dict
keeps the variable declaration order. For example, three variables
`[w_n, w_p, l]` with `groups=[[w_n, w_p]]` and three values each produce nine
points: each width pair is held while `l` traverses its three values. Random
sampling remains independent.

Categorical Halton maps `floor(u * category_count)` to the declared categories,
using the same sequence as discrete numeric Halton: base 2 for `Variable.sample`
and the group's prime base for `VariableSpace.sample`. It does not guarantee
all categories appear in a finite prefix, even when `n` reaches the category
count. For example, five base-2 draws over five categories visit indices
`[2, 1, 3, 0, 3]`, missing index 4. Use grid for exhaustive category coverage.

`space.sample(n, method=...)` supports four methods. All four respect a
variable's `resolution` (if `enforce_resolution=True`, the default): sampled
values snap to the discrete grid `[lo, lo+res, lo+2*res, ...]` instead of
landing at arbitrary floats.

- **`'random'`** — independent draws in the variable's scale coordinates.
- **`'lhs'`** — Latin Hypercube: each variable is independently stratified
  into `n` equal-width strata, one sample per stratum.
- **`'halton'`** — a deterministic sequence designed to cover the interval
  evenly with relatively few points.
- **`'grid'`** — cross-product of groups and ungrouped columns. `n` is a
  requested count per numeric variable; the output size is the product of
  actual axis lengths, including all categorical choices. Grouped columns
  step together and must have equal lengths. The number of points grows
  quickly with the number of independent axes.

Set `scale='log'` on a numeric `Variable` to sample all four methods in log
coordinates. Draws are then projected onto the resolution or integer domain.
For example, `Variable('x', bounds=(1, 1000), scale='log').sample(4, 'grid')`
gives approximately `[1, 10, 100, 1000]`. Log bounds must be finite and satisfy
`0 < lo <= hi` when sampling; PDK-derived incomplete bounds are allowed at
construction. Log scale rejects categorical variables.

`var_type` accepts exactly `'continuous'`, `'integer'`, or `'categorical'`;
`scale` accepts exactly `'linear'` (default) or `'log'`. Both options validate
on assignment too. Unknown sampling methods raise `ValueError`, even for `n=0`.

`resolution` is the variable's quantization property; `n` chooses samples.
Linear resolution and integer grids select up to `n` distinct values across
the full permitted domain, using evenly spaced domain indices. An enforced
resolution grid anchors at the lower bound. Without enforced resolution, linear integers use
`ceil(lo)..floor(hi)`: bounds `(1.2, 4.8)` have exactly `[2, 3, 4]`.
`n=0` returns none; `n=1` selects the first value. A requested count above the
available domain emits one `UserWarning` per affected variable per call,
naming the request and actual count. It points at the public sample/sweep caller
and follows Python's filters, including warnings-as-errors before evaluation.
Warnings appear in terminals, editors and notebooks; they are not persisted in
`SpecReport` or optimizer results.

Resolution controls both sampling and assignment. Set
`enforce_resolution=False` to bypass it. Linear grids select distinct values
when possible; log grids retain `n` draws and may repeat after rounding or
snapping. Random, LHS and Halton also retain `n` draws and may repeat.
Sampling and `apply()` keep projected values within bounds.

Integer variables require a whole-number `resolution` when one is set and a
whole-number lower bound when both are set. Construction and assignment reject
incompatible grids with `ValueError`, naming the variable, resolution, bounds
and remedy. Use an integer resolution and lower bound, or
`var_type='continuous'`. This rule applies to both scales, even with
`enforce_resolution=False`. An open lower bound is allowed until sampling,
when it must be supplied. Integral floats such as `2.0` are accepted; sampled
integer values are Python integers.

```python
points = space.sample(3, method='random', seed=7)
assert points == space.sample(3, method='random', seed=7)

space.sample(3, method='lhs', seed=None)  # fresh entropy each call

halton_points = space.sample(3, method='halton')
assert len(halton_points) == 3

space.sample(2, method='grid')      # 2 variables -> 2**2 = 4 points
# [{'w_n': 0.42, 'l': 0.15}, ..., {'w_n': 20.0, 'l': 1.0}]
```

## `apply()` is atomic

`space.apply(point)` sets each variable's `.value` from a `{name: value}`
dict. Points reach `apply()` from *outside* `sample()` too — an external
optimizer proposes an out-of-bounds candidate, a hand-written sweep dict has
a typo, a point loaded from a file is stale — so every value is validated
against its variable's bounds (or categories) **before any value is
assigned**. A bad point raises `ValueError` naming the variable, the
offending value, and its bounds, and leaves every variable in the space
unchanged:

```python
before = (w_n.value, l.value)
try:
    space.apply({'w_n': 5.0, 'l': 999.0})
except ValueError as exc:
    print(exc)
# Invalid value for variable 'l': 999.0 is not valid (bounds=(0.15, 1.0))
assert (w_n.value, l.value) == before
```

Values that are in-bounds but off the resolution grid are not rejected —
they're legal input, and the value setter's snapping handles them. Unknown
keys raise `KeyError`. A partial point leaves omitted variables unchanged.

## The `Optimizer` harness

`Optimizer(test, space)` accepts an authored or selected `ModuleTestbench`.
It reads measurements from a scalar `SpecReport` or from every reported
condition in a deterministic plan. Custom tests returning the scalar
dictionary shape `{'metrics': {...}}` remain supported. The following fragment assumes `test`
is an already configured testbench with the named metrics. Declare objectives and limits, then evaluate points:

```python
from silk.optimize import Optimizer

opt = Optimizer(test, space)  # test is a wired ModuleTestbench
opt.add_objective('gain_dB',  maximize=True)
opt.add_objective('power_uW', minimize=True)
opt.add_constraint('phase_margin', min=45.0)
opt.add_constraint('power_uW',     max=500.0)

record = opt.evaluate({'w_n': 2.0, 'l': 0.3})
# {'id': 0, 'params': {...}, 'corner': 'tt', 'status': 'success',
#  'metrics': {...}, 'feasible': True, 'error': None, 'error_type': None,
#  'timestamp': ..., 'applied_params': {...}, 'constraints': [...]}
```

`Optimizer.evaluate(point, corner=<omitted>, *, n_workers=None)` evaluates one
design candidate using the selected test plan or plans. A scalar evaluation
calls its test once. Exploration can execute a collection in several phases
while reusing completed results. `ModuleTestbench.evaluate(rawfile=...)`
measures existing simulation data without launching a simulator.

A report with valid metrics produces a successful evaluation even when its
specs fail (`report.passed == False`). Feasibility uses the testbench's
declared specs by default, with optimizer margins and explicit overrides
applied as described below. An extractor's
`"Error: ..."` metric value still produces `metric_error`.

### Variables, default specs, and margins

`add_objective(name, ...)` and `add_constraint(name, ...)` accept either a
registered metric name or a `Variable` in the optimizer's `VariableSpace`.
With an `i_ref` variable already included in the space:

```python
opt.add_objective(i_ref, minimize=True)  # no current-reporting metric needed
opt.add_constraint(i_ref, max=40e-6)     # sample value in amperes
```

The variable must be the same object used to construct the VariableSpace. Its sample
key is used even when the VariableSpace was constructed with a different dictionary
key. Ranking reads the recorded sample, not the
variable's current value. `record['params']` retains the requested point;
`record['applied_params']` snapshots the complete applied sample after
resolution snapping (including unchanged variables from partial requests).
Variable objectives and limits use this applied snapshot.
Older history records without `applied_params` remain readable, using their
recorded `params`; absent historical limit provenance reads as `None`.
Strings always refer to measured metrics.
A metric and variable with the same sample key cannot both be objectives
(or both be explicit constraints); use a distinct VariableSpace dictionary key.

All specs declared on the optimized testbench become feasibility limits,
including strict `<` / `>` and equality `==`. Multiple specs on one metric
all apply. An explicit `add_constraint('metric', min=..., max=...)` replaces
**all** spec-derived limits on that metric. Explicit min/max bounds remain
inclusive. This affects optimization only; it does not edit the testbench's
spec declarations or its report's pass/fail result.

`add_margin(spec_name, amount)` tightens a single uniquely named spec.
For a testbench declaring the following spec names and targets:

```python
opt.add_margin('gain > 60 dB', 3)      # > 63 dB
opt.add_margin('Vos < 5 mV', 1e-3)    # < 0.004, when target is 0.005 volts
```

Use the target's numeric unit; labels are not parsed for unit conversion.
Margins must be finite and nonnegative. Lower limits increase, upper limits
decrease, and the comparison operator is preserved. Equality specs and
unknown or ambiguous names raise `ValueError` with a remedy. Repeating a
margin call replaces that spec's margin. Explicit metric constraints take
precedence regardless of call order. There is no global or percent margin.

`record['constraints']` snapshots the effective limits used for that point;
`summary()['constraints']` describes the current configuration. Each limit
includes `source` (`spec`, `spec+margin`, or `explicit constraint`), its metric
or sample key and `value_source`, and its operator/target or min/max bounds.
Spec limits also include `spec_name`, `spec_target`, `margin`, and declared
`units`; explicit limits list the spec names they `overrides`.
For standalone checks use `opt.feasible(metrics, params=sample)` when a
variable is constrained. Missing constrained values, including omitted
sample keys, are infeasible.

A scalar NaN measurement remains unchanged in history and a completed
extraction still has `status='success'`, so the sweep continues. NaN fails
any constraint declared for that metric. NaN in any declared objective
excludes the record from `opt.best`; if every candidate is excluded, `best`
is `None`. An objective-only NaN leaves constraint feasibility unchanged,
and an unrelated NaN diagnostic affects neither feasibility nor selection.
These rules also apply to NumPy floating scalars. Positive and negative
infinity use ordinary bound comparisons and objective scoring.

Every declared objective must have a recorded value for a candidate to be
`best`: absent, `None`, and string values also exclude it. This applies to
metric objectives and Variable objectives (using `applied_params`, or `params`
for legacy records), without changing history, status or constraint feasibility.
Variable-only objectives allow empty metrics. `summary()['best']` is
the same record as `best`, `None` when no candidate is eligible.

`best` checks successful records against the current testbench specs, margins
and explicit metric/Variable constraints each time it is read. Changing only
limits can immediately exclude an old winner or admit a previously infeasible
record. It compares recorded measurements and applied parameters again without
rerunning simulations or applying parameters; legacy records use `params`.
It returns the original record, preserving historical `feasible` verdicts and
`constraints` snapshots. A newly admitted winner can therefore still have
`feasible=False`. `summary()['best']` follows current selection, while
`summary()['feasible_count']` counts historical feasible verdicts.
This rechecks acceptance limits; it does not establish that old measurements
remain valid after circuit, backend, stimulus, model or extractor changes.

`Optimizer.add_constraint(name, min=None, max=None)` sets numeric limits
on measured metrics or variables. `Module.add_constraint(obj)`, available
after `import silk.constraints`, attaches layout constraints to a circuit.

### Declared deterministic conditions

Each design point runs the test's declared corners, temperatures, supply
voltages, Variable lists and zipped groups, including inherited conditions.
A declaration with one row still returns collection evidence. An omitted
corner runs the full collection or passes `'tt'` to a scalar test. Explicit
`None` delegates to the test's default, which runs the full collection for
a declared plan. An explicit corner selects according to the testbench
rules. Only evidence covering the entire declared plan can verify the
candidate. Editing the target plan or switching placements can make earlier
collection records ineligible.

The optimizer rejects invalid worker budgets and design Variables whose
identities overlap a declared condition before applying or sampling points. A Variable in a source expression also overlaps if the declared
supply list overrides that source.

Use `add_objective()` to register an objective.

```python
add_objective(
    name=None, minimize=None, maximize=None, *,
    reduction='worst', weight=1.0, statistic=None, percentile=None,
    sigma=None, test=None,
)
```
A metric's worst value is its maximum when minimizing and its minimum when
maximizing. Ties identify the first attaining planned row. A mean weights
all planned rows equally and requires every contributor to be finite.
Missing or invalid readings make the reduction unavailable. Variable
objectives read the applied sample once. Every effective limit applies to
every successful row, including when an objective uses the mean.

A collection record adds four fields to the scalar record and sets its
top-level `metrics` to `None`.

| Field | Contents |
|---|---|
| `conditions` | Rows in declared order, followed by unexpected keys. Each has the actual planner key, requested corner, temperature, supply, source and Variable assignments, plus copied metrics and original checks, optimizer feasibility, status, error information and the rawfile path when available. Row statuses are `success`, `failed`, `metric_error` and `missing`. |
| `objectives` | The objective snapshot with source, direction, reduction, weight, value, attaining `condition` for worst, contributor `conditions`, and a reason if unavailable. Variable objectives have no condition keys. |
| `coverage` | Counts of planned, executed, failed and skipped entries, plus `complete`, missing keys with reasons, and unexpected keys. Executed counts planned entries with reports or recorded run failures, including preparation failures. Aborts without per-run evidence leave execution, failure and skip counts unknown (`None`). |
| `verification` | Deterministic target with the placement and full run inventory, and a completeness flag. Verification requires complete coverage without run or extraction failures. |

Any recorded run failure gives the candidate `simulation_failure`.
Extraction failure gives `metric_error` when there are no run failures.
A successful subset can demonstrate infeasibility. When no limit is known
to fail and required rows are missing, its feasible verdict is `None`.

After this preflight, `evaluate()` records completed evaluations and handled
run/bounds failures in `opt.history`, along with incomplete exploration
records. Each record has one of seven `status` strings.
Objective and constraint values must be real; input errors such as complex
constraint values propagate before a record is appended. The statuses are listed in
`silk/optimize/optimizer.py`:

| status | meaning |
|---|---|
| `'parameter_error'` | `space.apply()` raised `KeyError` or `ValueError` — bad point, out of bounds; other exception types propagate. |
| `'netlist_error'` | `CircuitError` from the run, except `SimulationError`, which is classified separately. |
| `'simulation_failure'` | `SimulationError`, including missing, aborted or incomplete simulation data. |
| `'metric_error'` | Simulation ran, but one or more metric extractors raised (stored as `"Error: ..."` strings in the metrics dict). |
| `'unexpected_error'` | Any other exception from `test.run()`, caught and logged the same way. |
| `'screened'` | Exploration left the candidate with incomplete requested evidence, for example when the strategy stopped or selected other candidates for completion. Coverage and scheduling record the omissions. Verified best and Pareto exclude the candidate. |
| `'success'` | All steps completed; `feasible` reflects the declared constraints. |

`opt.sweep(n, method='lhs', corner=<omitted>, max_failures=None, n_workers=None, *, seed=0)`
samples points from the space and evaluates each, continuing through
failures by default. For grid sampling, `n` is per numeric variable.
`max_failures` stops early when the cumulative failure count reaches the
limit, which can save time when many points fail simulation.

### Named test suites

Pass a nonempty mapping of aliases to native authored or selected test
handles to evaluate several tests per design candidate. Aliases are distinct,
nonblank strings and the optimizer copies the mapping in input order. A
one-entry mapping also produces suite records. Custom test overrides use the
single-test constructor form. Native suites can mix scalar, deterministic and Monte Carlo tests.

```python
opt = Optimizer({'transfer': transfer_tb, 'startup': startup_tb}, space)
opt.add_objective('error', minimize=True, test='transfer')
opt.add_objective('error', minimize=True, weight=2.0, test='startup')
opt.add_constraint('power', max=100e-6, test='transfer')
opt.add_margin('startup time limit', 1e-9, test='startup')
records = opt.sweep(20, method='lhs', seed=7, n_workers=4)
print(opt.best, opt.pareto)
```

Give the test alias for every suite metric objective, metric constraint and
spec margin. Each test contributes its own specs, and an explicit metric
constraint overrides specs only on that metric in its named test. Pass a
Variable from the space without `test=` to use its recorded design value once
per candidate. `feasible({alias: metrics, ...}, params=None)` requires one
metric mapping for every alias and checks those observations and global
Variable limits. Full-plan eligibility comes from the recorded verification.

Each candidate applies the design once. The optimizer checks shared
behavioral process sources and captures every full target before any member
runs. Omit `corner` for each declared collection's full plan and `'tt'` for
scalars. An explicit `None` or corner string follows each test's native
behavior. Candidates and tests run in order, with the requested worker
budget resolved separately for the active test. Behavioral runs stay in
process. Three conditions in one test and two in another cost five runs per
candidate. `max_failures` counts unsuccessful candidates after all their
members have run.

Each suite record sets `metrics=None` and holds detached condition rows in
test and plan order. A row retains its actual plan key, or `None` for a scalar,
and adds `test`. Effective limits and objectives also carry `test`, with
`None` for design Variables. Objective contributors identify both test and
key. Coverage includes totals and per-test counts, with qualified missing and
unexpected keys. Verification retains per-test targets, completion and errors.
The first unsuccessful test supplies the candidate status and error type.
`best` and `pareto` require complete evidence for all current targets and
use current limits over the stored measurements and applied design values.
`summary()` qualifies its declarations by test and counts historical verdicts.

### Monte Carlo scores and joint yield

Declare the sample count, variation and seed on a native test with
`set_monte_carlo()`. The optimizer runs the full declared sample plan at
each candidate and reduces samples separately at each deterministic point.
The `sweep(seed=...)` argument controls design-point sampling. The test's
declared seed controls Monte Carlo draws.
With a numeric objective, the default sample score is the worst in the
objective's direction. Choose `statistic='mean'` for the arithmetic mean,
`percentile=q` for a linear percentile with `0 <= q <= 100`, or `sigma=k`
for the mean plus `k` sample standard deviations when minimizing and minus
when maximizing. Sigma requires two or more observations and uses
`ddof=1`. Mean, percentile and sigma require finite real values. Every
numeric score requires a usable observation from every planned sample.
The outer `reduction='worst'` or `'mean'` combines the point scores with
equal weight per point.

Declare `add_objective(None, maximize=True, statistic='yield')` to score the
fraction of observed samples in which every effective metric check passed
together. Specs, explicit metric bounds and margins define the sample
checks. An executed failure counts as a failed trial. Missing executions
prevent full verification. An explicit yield declaration requires at least
one effective sample check. Design Variable constraints remain candidate
gates. Use `test='alias'` for any metric or yield declaration in a suite.
Each test and point has its own yield evidence. The optimizer's yield
scores describe joint checks within a point and test.

The declared test acceptance applies by default. Every sample must pass
when `min_yield` is unset, otherwise each check's marginal yield must meet
`min_yield` at every point. A yield objective leaves this policy in effect.
An explicit yield constraint replaces its test's acceptance floor with an
inclusive joint-yield limit at every point. If each of two checks passes
three out of four samples and the failures are disjoint, each marginal
yield is 75% and joint yield is 50%.

```python
tb.set_monte_carlo(200, variation='mismatch', seed=101)
opt = Optimizer(tb, space)
opt.add_objective('offset_V', minimize=True, percentile=95)
opt.add_constraint(None, min=.95, statistic='yield')
records = opt.sweep(8, method='lhs', seed=7, n_workers=4)

opt.add_constraint(None, min=.95, statistic='yield', confidence=.95)
tb.set_monte_carlo(200, variation='mismatch', seed=202)
record = opt.evaluate(candidate_point, n_workers=4)
```

With `confidence=`, each requested lower or upper limit uses an exact
one-sided binomial bound. For invocation `j`, the search allocates
`(1 - c*) / (j * (j + 1))`, where `c*` is the highest requested
confidence in that invocation. It divides the allocation among all
planned candidates, then among each candidate's requested tails at all
full-target points. Skipped work leaves its share unused. A bound that
cannot establish the requested limit is inconclusive. An inconclusive
candidate cannot win under that confidence contract. Two-sided constraints
spend a separate share for each asserted tail.

Choose the candidate and predicates before observing the fresh draws.
Changing folders or run labels leaves stream identity unchanged. The
optimizer checks overlap with streams it has used and with known retained
selected-test evidence. Streams used outside that evidence are the user's
responsibility. Candidates in one fixed sweep may share common random
numbers. The probability statement assumes independent, identically
distributed Bernoulli trials within each point and a fixed supplied model,
installed model data and callback state. It applies to each condition's
joint check probability. Only the optimizer's own confidence invocations
participate in its error allocation. Empirical records can be re-evaluated
from their sample evidence. A confidence certificate is tied to its frozen
checks, limits and statistical declarations.

See [Limitations](#limitations) for how confidence accounting and stream
tracking are scoped to the current Optimizer.

### Parallel design points (`n_workers`)

For a scalar `ModuleTestbench` test, `sweep()` can run multiple
design points at once. A declared collection sweep evaluates one candidate
at a time and gives the worker budget to its condition runs, as does
`evaluate()`. A scalar evaluation performs one physical run.
For both worker routes, `n_workers=None`/`1` (default) is serial and
in-process, an int caps at the CPU count, `'all'` uses every CPU (resolved
through `silk.simulation.executor.resolve_n_workers` — same semantics as
`run_corners`/`run_all_tests`; behavioral is always forced to serial). Each
worker is a full extra OS process with its own parsed PDK model library —
size `n_workers` for memory, not just CPU count.

Parallel sweeps use the `fork` multiprocessing start method. Where `fork`
is unavailable, silk falls back to serial execution with a `RuntimeWarning`.

Every point is applied to the space in the parent process with
`space.apply(point)`. Device parameters and metrics that read a variable's
`.value` therefore see the value used for that point.
Only the simulator launch itself moves to a worker, through the shared
`silk.simulation.executor.run_tasks` pool — the same executor
`run_corners`/`run_all_tests` use — and metric extraction happens back in
the parent, one point at a time, in submission order. Results (metrics,
`feasible`, `best` and NaN handling) are therefore identical
between `n_workers=None` and `n_workers>1`; only wall-clock time and each
point's output folder differ.

Collection evaluations and authored native scalar sweeps use
`run_label='point_<id>'`, including serial runs. The testbench keeps the same
netlist object and ends with the state of the last evaluated point.
A refusal before result replacement preserves earlier loaded results; a
failure after replacement starts clears current results and implicit reload
paths. Metric extraction failures retain the new simulation data. An
executor error with unknown replacement state does not itself erase results.

A custom test, including a `ModuleTestbench` subclass overriding `run()`,
always runs through its own `run()` serially; passing `n_workers > 1` raises
`TypeError`.

Collection sweeps check `max_failures` between candidates. Scalar sweeps
check it after each *chunk* of `n_workers` points (1 for serial, so serial behaviour — including how much compute is skipped — is
unchanged), not after every single point when running in parallel: a
chunk already dispatched to the pool runs to completion before the count
is checked. History keeps only the prefix through the failure limit; the
live bench and variables may describe a later point than the last history entry.

Read results back off the harness:

```python
opt.history      # every record, in order
opt.successes    # status == 'success'
opt.failures     # any non-success status
opt.best         # lowest weighted score among eligible records, or None
opt.pareto       # eligible nondominated records in history order
opt.summary()    # counts, best, objectives and current constraints
```

`opt.best` does not apply the winner. When it is not `None`, use
`space.apply(opt.best['applied_params'])`, then rerun the test before
inspecting its waveforms.

`best` negates maximization objectives. In declaration order it divides each
signed value by the number of objectives, multiplies by its weight, and sums
the terms. If finite inputs overflow during this calculation, ranking sums
the terms exactly before converting the final score to float. A final score
outside the finite float range raises `ValueError`.
Weights default to 1.0 and must be strictly positive finite
`numbers.Real` scalars representable as positive finite Python floats.
Boolean, Decimal, symbolic Variable, string and array weights are excluded.
The score uses the measured units without automatic range or unit normalization.
The first record wins a score tie.

`pareto` uses the same eligibility rules. A record is dominated when another
is no worse in every objective and strictly better in at least one. Weights
have no effect on dominance, and equal vectors retain every tied record.
Both properties use current objectives, reductions and limits over the
recorded evidence, without reruns or changes to history. Collection records
also need complete verification for the current native deterministic target.
`VariableSpace.to_bounds()` / `to_list()` / `from_list()`
exist specifically to interoperate with array-based optimizer APIs.

## Reading results for an AI agent or surrogate model

There are no dedicated export methods. Everything is public:

- `opt.history` / `opt.successes` / `opt.failures` / `opt.best` / `opt.pareto` — records,
  each with `params`, `applied_params`, `metrics`, `status` and `feasible`.
- `opt.summary()` — counts, `best`, `objectives` and `constraints`.
  `summary()['objectives']` is a list in declaration order (the order `best`
  uses), one dict per objective: `name`, `goal` (`'minimize'` or
  `'maximize'`), `value_source` (`'metric'` or `'variable'`), `reduction` and
  `weight`.
- `opt.space.variables()` — a new `{space key: Variable}` dict in
  `opt.space.names` order, holding the very `Variable` objects (bounds,
  `var_type`, `scale`, categorical choices, current `value`).

Building `(X, y)` for a surrogate in user code:

```python
import numbers

import numpy as np

names = opt.space.names
objs = [o['name'] for o in opt.summary()['objectives']]
rows = [r for r in opt.successes
        if r['metrics'] is not None
        and all(isinstance(r['metrics'].get(n), numbers.Real) for n in objs)]
X = np.array([[r['applied_params'][n] for n in names] for r in rows], dtype=float)
y = np.array([[r['metrics'][n] for n in objs] for r in rows], dtype=float)
```

This sketch assumes scalar metric objectives and numeric variables. For a collection read the reduced values in the record’s `objectives`; for a Variable
objective read `r['applied_params'][name]` instead, and map categorical
values yourself. Decide your own policy for NaN objectives (they remain in
history as successes).

## Preview, run budgets and condition order

`preview(n=1, method='lhs', corner=<omitted>, *, seed=0, n_workers=None,
sampling='full', max_runs=None, screen=None, n_conditions=None, keep=3, sample_counts=None)` counts a sweep against the current test
declarations. It uses the actual number of sampled design points. A grid can
produce more or fewer points than its requested size, including when it uses
categories or grouped variables. Test counts in a suite add together for each
candidate. An explicit corner counts only its requested rows.

The detached result contains `candidates`, `sampling`, `tests`, `runs`,
`retry_reserve`, `required_runs`, `max_runs`, `fits` and `unknown`.
`required_runs` adds `runs` and `retry_reserve`. Each entry in `tests` contains
`test` (the alias or `None`), `report_key`, `owner_path`, `kind`,
`condition_keys`, `run_keys`, `runs_per_candidate`,
`retry_reserve_per_candidate` and `workers`.
An opaque custom `run()` has unknown cost. Its entries explain the reason in
`unknown`. An empty sweep costs zero. `fits` is `None` when the total cost or
budget is unknown. Preview applies no design points, allocates no run folders,
and spends no Monte Carlo confidence allocation or sample streams.

`evaluate()` and `sweep()` accept `max_runs` as an optional nonnegative
integer limit per call. The optimizer checks the full request before applying
design points, allocating output or starting execution. Each planned condition
or Monte Carlo sample attempt costs one unit. A Monte Carlo declaration with
`samples_per_process > 1` reserves one additional attempt per sample for
fallback, even if the runner ends up running each sample separately. An
insufficient limit raises `ValueError`. A nonempty bounded request for a custom
`run()` raises `NotSupportedError`. A declaration that changes the admitted plan
during execution causes the optimizer to refuse the changed plan.

`method` samples design points and `sampling` chooses condition work.
`sampling='full'` uses canonical declaration order. `sampling='worst_first'`
requires native test execution and uses prior compatible history to order
conditions by failure frequency, then by how often they have the worst
objective values and the least slack on effective checks. Ties and cold starts
use declaration order. Monte Carlo samples move together by condition with
their original indices and seeds. Both modes request the same complete plan
and have the same preview cost. Eligibility for `best` and `pareto` still
requires verification against the complete current target.

This sweep uses the previewed cost as its limit when the cost is known.

```python
cost = opt.preview(20, method='lhs', seed=7, n_workers=4)
if cost['required_runs'] is not None:
    records = opt.sweep(20, method='lhs', seed=7, n_workers=4,
                        sampling='worst_first', max_runs=cost['required_runs'])
    chosen = opt.best
```

Collection and suite records include `scheduling` with the mode, compatibility
data, canonical and dispatch orders, known submissions and retries, and budget
reservations. Reservations measure admitted work and submissions identify work
sent to the executor. Reports, failures and retained results remain in
canonical order. Metric callbacks observe execution order. With reordered work,
the current result can follow the last executed condition. Select a retained
condition or sample key to read its matching report and waveforms.

### Explore conditions before completing candidates

`sampling='explore'` runs one shared initial subset per test for every sampled
design. `screen` puts explicit conditions first. With `n_conditions` set, Silk
draws the remaining initial conditions uniformly without replacement from the
requested plan. The positive integer limit includes screens and is capped
independently for each test. With no limit, every condition runs, with screens
first and remaining conditions in declaration order. `worst_first` also
accepts a screen prefix and runs the rest in learned order. `full` accepts
neither `screen` nor `n_conditions`.

```python
cost = opt.preview(20, method='lhs', seed=7, sampling='explore',
                   screen=['tt'], n_conditions=2, keep=3)
records = opt.sweep(20, method='lhs', seed=7, n_workers=4, sampling='explore',
                    screen=['tt'], n_conditions=2, keep=3,
                    max_runs=cost['required_runs'])
chosen = opt.best
```

`['tt']` selects the `tt` key of a single corners-only test whose request
includes `tt`. Use whole tuple keys for grids and `(test_alias, condition_key)`
pairs for suites. Preview exposes the exact keys in `tests[].condition_keys`.
By default, one Monte Carlo condition uses every declared sample at that point.
Selection uses an independent RNG with the same call seed. An integer seed
makes preview's initial keys reproducible for unchanged declarations.
With `seed=None`, Silk generates and records a selection seed for each call.

Silk ranks provisional candidates using their observed hard checks and
objective reductions. It fills successive nondominated fronts by weighted
score and original design order, then considers eligible candidates with
unavailable or inconclusive evidence in design order. `keep` defaults to
three. Silk restores each selected design's recorded applied values and
completes its remaining requested rows in the same invocation. Every
already complete candidate remains eligible. A candidate eliminated by the
heuristic might have won a full sweep. Only complete evidence for the current
target can supply `best` or `pareto`. An explicit corner may limit the request
to part of that target. `evaluate(point, sampling='full')` completes an
externally chosen design. With exploration or a strategy, `evaluate` completes the requested plan
for its single design even if preliminary evidence fails a limit.

For `M` sampled designs, `E` initial runs per design, `F` full requested runs
per design and `K = min(keep, M)`, the primary upper bound is
`M*E + K*(F-E)`. Suite costs add and chunk fallback reservations use the same
formula with retry costs. With 20 designs, 45 conditions, 200 samples per
condition and a cap of nine, the bound is 57,600 primary attempts at
`keep=3`. Full evaluation takes 180,000 attempts. Preview's `exploration`
entry reports the cap, screen, effective keep, full, initial and completion
bounds, selection seed and built-in initial keys.

Collection and suite records carry provisional objective values, observed
feasibility, phase work keys, survivor IDs and disposition under
`scheduling.selection`. An unfinished candidate without a run error has
status `screened`. Missing coverage records why a condition was skipped.
`failures` includes every non-success status, including screened candidates.
`max_failures` counts actual execution, parameter and metric failures once per
candidate in exploration and stops further dispatch when the threshold is
reached. Scalar records keep their usual fields.

### Escalate Monte Carlo samples at fixed looks

Pass cumulative `sample_counts` to `preview`, `sweep` or `evaluate` with
`sampling='explore'` or a strategy. The list or tuple must contain strictly
increasing positive integers and end at the declared sample count of every
Monte Carlo test in the suite. At least one native Monte Carlo test is
required. A single count `(N,)` runs one look. Omit the argument for
whole-condition sampling.

A schedule of `(20, 60, 200)` runs 20, 40 and 140 new samples at each
retained condition, preserving its original indices and seeds. All admitted
designs start the first look. Each subsequent look starts after the current
one finishes. For 20 designs and the default `keep=3`, the caps are 20, 10
and 3 candidates. Intermediate caps use the original design count divided
by successive powers of two, rounded up and bounded below by the final
survivor count. The final look uses at most `keep`. When `n_conditions` is
omitted, built-in exploration includes every requested condition. A smaller
subset leaves work for mandatory completion. Deterministic and scalar rows
run once. Final survivors finish every requested condition at the declared
count. Completing an explicit corner can still leave the full target partial.

```python
tb.set_monte_carlo(200, variation='mismatch', seed=101)
opt = Optimizer(tb, space)
opt.add_objective('offset_V', percentile=95)
opt.add_constraint(None, min=.95, statistic='yield', confidence=.95)
cost = opt.preview(20, method='lhs', seed=7, sampling='explore',
                   sample_counts=(20, 60, 200), keep=3)
records = opt.sweep(20, method='lhs', seed=7, n_workers=4,
                    sampling='explore', sample_counts=(20, 60, 200),
                    keep=3, max_runs=cost['required_runs'])
chosen = opt.best  # may be None, including at the cap
```

This assumes the test registers `offset_V` and at least one effective sample
check. The test seed controls the draws. The optimizer seed selects designs
and conditions. Preview does not produce measurements.

Preview reports `sample_counts`, `active_caps`, per-look `new_runs` upper
bounds, and the final `completion_runs` bound. Each look counts the maximum
active designs times the selected Monte Carlo points times the new samples.
Add the initial deterministic and scalar work and each final survivor's
unselected conditions. Chunked work reserves one fallback attempt per sample.
For the 20-design example with 45 Monte Carlo points, the all-condition
primary bound is 54,900 attempts, or 67,500 at `keep=5`. Selecting nine
points with `keep=3` gives 32,580. These bounds cover early strategy exits.
Halving can discard the true optimum, and attempt counts give no runtime
guarantee.

A prefix yield below a floor can recover at later looks. A hard
deterministic failure or an observed failure under the default all-pass
policy is irreversible. The `scheduling.escalation` record retains
look evidence, provisional objective values and promotion reasons. Full
coverage and final values determine eligibility for `best` and `pareto`.

With confidence enabled, Silk divides each candidate's strict allocation
across all full-target asserted tails and all declared looks. Every look
uses its preallocated share, including the final one. A passing early
bound is provisional. Even all-pass observations can remain inconclusive
at the cap, with `feasible=None`. Use fresh samples for a later independent
confidence evaluation.

### Choose condition work with a strategy

A callable is trusted synchronous Python. It runs in the parent after
mandatory screens finish and receives detached copies of history, admissible
work and budget, plus a reproducible seed for that callback. Preview validates
the callable signature without calling it.

```python
def first_condition(history, remaining, *, budget, seed):
    if not remaining:
        return None
    first = remaining[0]
    owner = first['work_key'][:2]
    condition = first['condition_key']
    return [row['work_key'] for row in remaining
            if row['work_key'][:2] == owner and row['condition_key'] == condition]

records = opt.sweep(20, sampling=first_condition, n_conditions=2, keep=3)
```

Each row has a `work_key` of `(candidate_id, test_alias_or_None, plan_key)`,
the input `point`, `condition_key`, `sample_index` and `run_cost` including
possible retry. The budget includes `max_runs`, `required_runs`,
`reserved_dispatched_runs`, `remaining_runs`, `completion_reserve`, `keep`
and `phase='explore'`. Silk validates a whole returned list or tuple before
dispatch. Keys must be unique, currently offered and within the condition
cap. An MC group must include every sample contiguously in canonical sample
order. With fixed looks, the whole group is the current original-index
increment. Mandatory screens run first in each look, and the conditions
chosen in the first look stay fixed for later looks. The detached budget
also provides `sample_counts`, `look_index` (zero-based), cumulative
`look_count` and `active_candidate_ids`. At an early exit, each point
contributes its latest complete declared prefix to promotion. Silk then
completes the survivors at the original final count with the original
confidence allocation. `None` or an empty sequence ends exploration and starts survivor
selection. Completion remains Silk's responsibility. Strategy mutations to
live parameters or declarations cause a refusal. Strategies can choose
different subsets across candidates, so comparisons remain heuristic. User
exceptions propagate and completed observations remain in history.

## Worked examples

- `silk/examples/parameter_sweep_example.py` — the sampling half only,
  using the packaged sky130 catalog, without installed models or a simulator:
  `Variable` + `VariableSpace`,
  all four sampling methods compared, `apply()` → `generate_netlist()`
  sweep loop, coverage plot. Run from the repo root with
  `MPLBACKEND=Agg .venv/bin/python -m silk.examples.parameter_sweep_example`.
- `silk/examples/source_follower_optimize.py` — the full constrained
  loop: `Optimizer` minimizing bias current subject to bandwidth and gain
  constraints, `sweep(method='lhs')`, and `opt.best`, passing the AC
  `ModuleTestbench` directly to `Optimizer`.
  Needs ngspice and installed sky130 models resolved through silk settings
  (see [settings](settings.md)). Run from the repo root with
  `MPLBACKEND=Agg .venv/bin/python -m silk.examples.source_follower_optimize`.

## Store run measurements

Give an Optimizer a new SQLite destination to store each finished run point.
The file is separate from the circuit design database. It contains the
design and condition inputs, all measured metrics and checks, execution errors,
and starting and per-run circuit fingerprints. Monte Carlo rows retain their
original sample indices and seeds. A failed check is distinct from a failed
execution.

```python
from silk.optimize import Optimizer, export_results, query_results

opt = Optimizer(tb, space, db_path='sizing.sqlite')
opt.sweep(20, method='lhs', seed=7)
rows = query_results('sizing.sqlite', optimizer=opt, limit=100)
if rows:
    next_page = query_results('sizing.sqlite', after_id=rows[-1]['id'], limit=100)
export_results('sizing.sqlite', 'sizing.json')
```

| `db_path` | `archive_waveforms` | Behavior |
| --- | --- | --- |
| Omitted | `None` or `True` | Use the existing output policy. |
| Omitted | `False` | Raise `ValueError`. |
| Supplied | `None` or `False` | Commit each run's measurements, then delete its waveform, including partial waveforms from failed runs. |
| Supplied | `True` | Commit measurements and use the existing output policy. |

Logs and decks remain available after waveform deletion. An encoding or
storage error raises `DatabaseError` and preserves the affected waveform.
A deletion error leaves the measurements committed and records the cleanup
error. The destination is created on the first admitted evaluation or sweep.
One Optimizer can add later calls to its own file. Preview never creates it.

Pages use increasing integer row IDs. `after_id` is exclusive and `limit`
accepts 1 through 10,000. Passing an Optimizer checks each row against a
detached copy of its circuit and bindings without simulating. Omit it to
inspect rows independently, including failures with no circuit fingerprint.
Exports include failed rows and require a new destination. Use `format='csv'`
for a table with strict JSON in each `metrics_json` and `checks_json` cell.
The default JSON export includes search metadata and rows.

Each row returned by `query_results()` has these fields:

| Field | Meaning |
| --- | --- |
| `id` | Increasing integer row ID used for paging. |
| `candidate_id` | Stored candidate ID shared by runs for the same evaluation. |
| `test` | Suite alias, or `None` for a single test. |
| `test_name` | Registered test name. |
| `owner_path` | Test owner's hierarchical path. |
| `report_key` | Report key identifying the test placement. |
| `key` | Run point key identifying the condition and, for Monte Carlo, the sample. |
| `params` | Requested candidate parameters. |
| `applied_params` | Design variable values after applying the candidate, or `None` if application failed. |
| `variables` | Prepared run's condition-variable name/value pairs, empty if none were recorded. |
| `requested_conditions` | Requested `corner`, `temperature`, `supply` and `supply_source`. Unavailable settings may be `None`. |
| `operating_conditions` | Operating conditions reported by the run, or `None` when unavailable. |
| `backend` | Effective simulator selected for the test. |
| `sample_index` | Original Monte Carlo sample index, or `None` when unavailable. |
| `seed` | Seed for the Monte Carlo sample, or `None` when unavailable. |
| `base_seed` | Base seed for the Monte Carlo stream, or `None` when unavailable. |
| `variation` | Variation mode for the Monte Carlo sample, or `None` when unavailable. |
| `launched` | Whether the recorded outcome indicates execution was launched. |
| `status` | Run classification. See the values below. |
| `error` | Execution or metric error message, or `None`. |
| `error_type` | Recorded error classification, or `None`. |
| `metrics` | Observed metric values or extraction errors, including partial results when available. |
| `checks` | Recorded spec comparisons, with identity, operator, target, observed value and pass/fail result. |
| `metric_warnings` | Recorded warning dictionaries grouped by metric name. |
| `metric_errors` | Recorded extraction errors grouped by metric name. |
| `structure_scheme` | Fingerprint scheme for the prepared circuit, or `None`. |
| `structure_hash` | Fingerprint digest for the prepared circuit, or `None`. |
| `structure_error` | Reason the applied circuit could not be proved, or `None`. |
| `waveform_status` | Cleanup outcome or retention policy. See the values below. |
| `waveform_error` | Waveform cleanup error message, or `None`. |

A run's `status` is `success` when metric extraction succeeds, even if a spec
check fails. Failures are classified as `parameter_error` (candidate could
not be applied), `metric_error`, `simulation_failure`, `netlist_error`,
`unexpected_error`, or `failed` when only a failure message is available.

A `waveform_status` of `deleted` means cleanup removed waveform files.
`kept` means Optimizer cleanup has left the waveform under the existing
output policy or cleanup is still pending. `absent` means there was no
waveform available for cleanup. `error` means cleanup raised an error.

When a history record has saved measurements, its `measurement_candidate_id`
matches the rows' `candidate_id`. An interrupted call can leave committed
rows without a corresponding history record, so use this field to join them.

The database records measurements for inspection. Search history, confidence
accounting, and waveform retention still belong to the running Optimizer and
the existing output policy. A stored search cannot be resumed.

## Limitations

- Use `sweep()` for a fixed sample set or drive `evaluate()` from your search algorithm.
- History, candidate decisions, confidence allocations and used-sample tracking
  live in the current Optimizer object. A new process or
  Optimizer does not carry the previous search's confidence budget or remember
  its sample streams. Do not combine separate sessions into a single
  search-wide probability claim. For a new probability evaluation, choose
  the candidate and predicates before drawing fresh samples.
  Use [`db_path`](#store-run-measurements) for durable per-run measurements.
  To save history and summary for inspection, use `json.dump` on
  `{'history': opt.history, 'summary': opt.summary()}` with a `default=`
  hook for NumPy scalars. The output repeats the `best` record from `history`.
