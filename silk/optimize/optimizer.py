"""Optimizer — evaluation harness for circuit design optimization.

Optimizer evaluates a VariableSpace point on one or several named testbenches. It records
scalar results or evidence across the testbench's declared deterministic
and Monte Carlo conditions. Weighted scores and Pareto dominance rank eligible candidates
using the declared objectives and limits.

Design principles
-----------------
- **Testbench execution**: the testbench plans, simulates and measures
  each candidate. The optimizer logs evidence, checks limits and ranks points.
- **Every call is logged**: successes and failures alike, each with a unique
  status tag so they can be filtered and analysed separately later.
- **Objectives and constraints are declared separately** from metrics.
  add_metric() (on ModuleTestbench) measures things; add_objective() and
  add_constraint() (on Optimizer) tell the optimizer what to optimise
  and what counts as feasible.

Evaluation statuses
-------------------
``'parameter_error'``   space.apply() failed — bad point, out of bounds.
``'netlist_error'``     CircuitError raised during netlist generation.
``'simulation_failure'``SimulationError raised — ngspice exited non-zero.
``'metric_error'``      Simulation succeeded but one or more metric
                        extractors raised (stored as "Error: ..." strings
                        in the metrics dict by ModuleTestbench).
``'unexpected_error'``  Any other exception from test.run() — a bug or an
                        environment failure, not a design-point failure.
``'screened'``          Exploration left incomplete requested evidence.
                        Coverage and scheduling describe the omissions.
                        Excluded from verified best and Pareto.
``'success'``           All steps completed; ``feasible`` flag set by
                        evaluating constraints.
"""

import math
import operator
import pickle
import time
from collections.abc import Mapping
from contextlib import ExitStack, closing, contextmanager, nullcontext
from copy import deepcopy
from dataclasses import asdict, replace
from decimal import Decimal
from fractions import Fraction
from inspect import (
    getattr_static, isasyncgenfunction, iscoroutine, iscoroutinefunction, isgeneratorfunction, signature,
)
from functools import partial
from itertools import groupby
from pathlib import Path
from uuid import uuid4
from weakref import WeakKeyDictionary
from numbers import Complex, Integral, Real
from statistics import mean, stdev
from threading import Lock
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np

from silk.optimize.parameter_space import VariableSpace
from silk.circuit.variable import Variable, _VarExpr, _leaf_variables, _sampling_rng
from silk.circuit.module_test import (
    ModuleTestbench, _RunSpec, _simulate_run_outcome, _planned_outcome,
    _optimizer_plan_inventory, _optimizer_run_order,
)
from silk.circuit.monte_carlo import MonteCarloResults, _joint_check_counts, clopper_pearson_bound
from silk.circuit.modules_testbench import _check_process_sources
from silk.circuit.spec_report import CornerResults, SpecReport, SpecResult
from silk.circuit.test_placement import SelectedTestbench, authored_test, execution_scope
from silk.exceptions import (
    CircuitError, DatabaseError, EvidenceMismatchError, MonteCarloError, NotSupportedError,
    SimulationConfigurationError, SimulationError,
)
from silk.simulation.conditions import _resolve_supply_source
from silk.simulation.executor import RunTask, resolve_n_workers, run_tasks


_UNSET = object()


# ---------------------------------------------------------------------------
# n_workers support (TASK-301.5): prepare in the parent, simulate through the
# shared executor, evaluate in the parent, in point order.
# ---------------------------------------------------------------------------
#
# Identity-preserving adoption of a worker's simulated state onto the live
# netlist lives in ModuleTestbench._evaluate_run itself now (TASK-301.3's
# module_test._SIMULATED_STATE_ATTRS) -- there is one shared list, not one
# per caller. _evaluate_run() already no-ops the copy when its result IS
# the live netlist (the serial, no-pickling case here), so this module
# just hands the worker's _RunSimResult straight to it.


def _run_design_point(run_dir, spec):
    """Picklable worker adapter carrying the shared attempt outcome.

    Error classification belongs to the parent optimizer; replacement state
    belongs to the testbench's shared outcome consumer.
    """
    return _simulate_run_outcome(spec)


class Optimizer:
    """Evaluation harness for circuit design optimization.

    Parameters
    ----------
    test : ModuleTestbench, dict or object
        An authored or selected testbench with ``add_module_under_test()``
        already called. The native test returns a scalar ``SpecReport`` or
        deterministic ``CornerResults``. Custom tests can return a scalar
        ``{'metrics': {...}}`` from ``run(corner=...)``. A nonempty mapping of
        aliases to native test handles evaluates each member in insertion order.
    space : VariableSpace
        The joint parameter space.  Variables in the space must be
        linked to the circuit's device parameters via
        ``update_element()`` before calling ``evaluate()``.
    db_path : str or os.PathLike or None, optional
        Path to a new SQLite file for per-run measurements from native
        testbenches. The first admitted evaluation or sweep creates it.
        The default, None, disables measurement storage.
    archive_waveforms : bool or None, optional
        True follows the existing output policy. False deletes waveforms
        after committing their measurements and requires ``db_path``;
        otherwise the constructor raises ValueError. The default, None,
        follows the existing output policy without ``db_path`` and deletes
        waveforms after committing measurements when ``db_path`` is supplied.

    Examples
    --------
    >>> from silk import Variable, VariableSpace, Optimizer
    >>> class Bench:
    ...     def run(self, corner=None):
    ...         return {'metrics': {'gain': width.value}}
    >>> width = Variable('w', value=2.0, bounds=(1.0, 4.0))
    >>> opt = Optimizer(Bench(), VariableSpace([width]))
    >>> _ = opt.add_objective('gain', minimize=False)
    >>> record = opt.evaluate({'w': 3.0})
    >>> record['status'], record['metrics']['gain']
    ('success', 3.0)
    """

    def __init__(self, test: Union[ModuleTestbench, Mapping[str, ModuleTestbench]], space: VariableSpace,
                 *, db_path=None, archive_waveforms=None) -> None:
        self._suite = dict(test) if isinstance(test, Mapping) else None
        if self._suite is not None:
            if not self._suite:
                raise ValueError("Optimizer requires at least one named test")
            for alias, handle in self._suite.items():
                if not isinstance(alias, str):
                    raise TypeError("Optimizer test aliases must be strings")
                if not alias.strip():
                    raise ValueError("Optimizer test aliases must be nonblank")
                self._require_suite_test(alias, handle)
        self.test = test if self._suite is None else MappingProxyType(self._suite)
        self.space = space
        if archive_waveforms is not None and type(archive_waveforms) is not bool:
            raise TypeError('archive_waveforms must be a bool or None.')
        if archive_waveforms is False and db_path is None:
            raise ValueError('archive_waveforms=False requires db_path so measurements can be committed before waveform deletion.')
        self._measurement_path = Path(db_path).absolute() if db_path is not None else None
        self._measurement_keep_waveforms = db_path is None if archive_waveforms is None else archive_waveforms
        self._measurement_identity = None
        self._measurement_search_id = None
        self._measurement_lock = Lock() if db_path is not None else None
        self._measurement_connection = None
        self._measurement_next_id = 0
        if db_path is not None and not all(self._native_run(handle)
                                          for handle in (self._suite or {None: test}).values()):
            raise TypeError('db_path requires a native ModuleTestbench execution path.')

        self._objectives:  Dict[Union[str, tuple], Dict]   = {}
        self._constraints: Dict[Union[str, tuple], Dict]   = {}
        self._history:     List[Dict]        = []
        self._objective_sources: Dict[Union[str, tuple], str] = {}
        self._constraint_sources: Dict[Union[str, tuple], str] = {}
        self._margins: Dict[Union[str, tuple], float] = {}
        self._mc_used_streams = set()
        self._mc_call_count = 0
        self._mc_allocations = []
        self._mc_certificates = {}

    @contextmanager
    def _measurement_call(self, points):
        if self._measurement_path is None:
            yield
            return
        from silk.db import _optimizer_measurements as measurements

        if not self._measurement_lock.acquire(blocking=False):
            raise DatabaseError('An Optimizer measurement invocation is already active.')
        try:
            for index, point in enumerate(points):
                measurements.validate_inputs(point, path=f'points[{index}]')
            if self._measurement_identity is None:
                bindings, structures, design_paths = _measurement_bindings(self)
                params = self._applied_params()
                search_id = uuid4().hex
                metadata = dict(search_id=search_id, starting_params=params,
                                variable_names=list(params), bindings=bindings)
                connection, self._measurement_identity = measurements.create_search(
                    self._measurement_path, metadata=metadata, structures=structures,
                    design_paths=design_paths)
                self._measurement_search_id = search_id
            else:
                connection = measurements.open_search(
                    self._measurement_path, identity=self._measurement_identity,
                    search_id=self._measurement_search_id)
            with closing(connection):
                self._measurement_connection = connection
                history_start = len(self._history)
                self._measurement_id_offset = max(self._measurement_next_id - history_start, 0)
                self._measurement_candidate_ids = set()
                try:
                    yield
                finally:
                    for record in self._history[history_start:]:
                        candidate_id = record['id'] + self._measurement_id_offset
                        if candidate_id in self._measurement_candidate_ids:
                            record['measurement_candidate_id'] = candidate_id
                    self._measurement_candidate_ids.clear()
                    self._measurement_connection = None
        finally:
            self._measurement_lock.release()

    @contextmanager
    def _measurement_scope(self, record, handle, alias=None):
        connection = self._measurement_connection
        if connection is None:
            yield None
            return
        from silk.circuit.module_test import _measurement_scope, _measurement_waveforms
        from silk.circuit.test_execution import current_invocation
        from silk.db import _optimizer_measurements as measurements
        from silk.db.structure_tracker import snapshot_structure

        cleanup = []
        coordinator = current_invocation()
        if coordinator is not None:
            if coordinator not in _measurement_pending:
                shared, protected = [], set()
                _measurement_pending[coordinator] = shared, protected
                coordinator.completion_callbacks.append(
                    partial(_finish_measurement_waveforms, shared, protected=protected))
            shared, protected = _measurement_pending[coordinator]

        def capture(test, spec):
            if spec is not None:
                measurements.validate_inputs(
                    [[var.name, value] for var, value in spec.variable_values], path='variables')
            return snapshot_structure(spec.netlist if spec is not None else test.netlist)

        def store(test, key, spec, outcome, report, error, run, structure):
            reference = None
            if outcome is not None and (coordinator is not None or not self._measurement_keep_waveforms):
                reference = _measurement_waveforms(outcome)
            if reference and self._measurement_keep_waveforms:
                protected.add(reference)
                reference = None
            try:
                with measurements._storage_errors('assemble run'):
                    sample = getattr(run, 'sample', None)
                    if run is not None:
                        requested = {name: getattr(run, name)
                                     for name in ('corner', 'temperature', 'supply', 'supply_source')}
                    else:
                        context = spec.attempt_context['requested_conditions'] if spec is not None else {}
                        invocation = (spec.invocation if spec is not None
                                      else getattr(report, '_operating_invocation', ()))
                        supply = context.get('voltage')
                        supply_source = None
                        if len(invocation) >= 2 and invocation[1]:
                            supply_source, supply = invocation[1][:2]
                        requested = dict(corner=key, temperature=context.get('temperature'),
                                         supply=supply, supply_source=supply_source)
                    row = dict(candidate_id=record['id'] + self._measurement_id_offset, test=alias, test_name=handle.test_name,
                               owner_path=handle.owner_path, report_key=handle.report_key, key=key,
                               params=record['params'], applied_params=record['applied_params'],
                               variables=[[var.name, value] for var, value in
                                          (run.variable_values if run is not None else ())],
                               requested_conditions=requested,
                               operating_conditions=None,
                               backend=handle._effective_simulator(),
                               sample_index=getattr(sample, 'index', None),
                               seed=getattr(sample, 'seed', None),
                               base_seed=getattr(sample, 'base_seed', None),
                               variation=getattr(sample, 'variation', None),
                               metrics={}, checks=[], metric_warnings={}, metric_errors={},
                               status=record['status'], error=record['error'], error_type=record['error_type'],
                               launched=getattr(outcome, 'launched', False),
                               structure_scheme=None, structure_hash=None, structure_error=None,
                               waveform_status='kept' if self._measurement_keep_waveforms else 'absent',
                               waveform_error=None)
                    if structure is None:
                        row['structure_error'] = 'No provable applied circuit was prepared.'
                    else:
                        row['structure_scheme'], row['structure_hash'], _ = structure
                    if error is not None:
                        if isinstance(error, Exception):
                            self._record_run_error(row, error)
                            row['error_type'] = getattr(outcome, 'error_type', None) or row['error_type']
                        else:
                            row.update(status='failed', error=error, error_type=error.partition(':')[0])
                    partial = getattr(outcome, 'measurement_facts', None) or {}
                    for field in ('metrics', 'metric_errors'):
                        if field in partial:
                            row[field] = partial[field]
                    conditions = partial.get('operating_conditions')
                    if conditions is not None:
                        row['operating_conditions'] = conditions.to_dict()
                    warnings = partial.get('metric_warnings', {})
                    if report is not None or partial.get('report') is not None:
                        report = report if report is not None else partial['report']
                        self._detach_report(row, report)
                        del row['rawfile_path']
                        conditions = report.operating_conditions
                        row.update(metrics=dict(report.metrics),
                                   operating_conditions=conditions.to_dict() if conditions is not None else None,
                                   metric_errors=report.metric_errors)
                        warnings = report.metric_warnings
                        if error is None:
                            extracted = self._record_from_result(dict(applied_params=record['applied_params'],
                                                                      constraints=[]), report)
                            row.update({key: extracted.get(key) for key in ('status', 'error', 'error_type')})
                    row['metric_warnings'] = {name: [warning.to_dict() for warning in records]
                                              for name, records in warnings.items()}
                    if reference:
                        row['waveform_status'] = 'kept'
                row_id = measurements.store_run(connection, row, structure=structure)
            except BaseException:
                if reference and coordinator is not None:
                    protected.add(reference)
                raise
            self._measurement_candidate_ids.add(row['candidate_id'])
            self._measurement_next_id = max(self._measurement_next_id, row['candidate_id'] + 1)
            if reference:
                cleanup.append((self, reference, row_id))

        def flush():
            if coordinator is None:
                _finish_measurement_waveforms(cleanup, connection=connection)
            elif cleanup:
                shared.extend(cleanup)
            cleanup.clear()

        scope = (authored_test(handle), handle.owner_path, capture, store,
                 not self._measurement_keep_waveforms, flush)
        token = _measurement_scope.set(scope)
        try:
            if record['status'] == 'parameter_error':
                corner = record['corner']
                plan = handle._plan_runs(corner=corner, _allocate_output=False)
                if plan is None:
                    store(handle, handle._default_corner() if corner is None else corner,
                          None, None, None, None, None, None)
                else:
                    for run in plan:
                        store(handle, run.key, None, None, None, None, run, None)
            yield scope
        except BaseException as exc:
            if isinstance(exc, Exception) and not isinstance(exc, DatabaseError):
                flush()
            elif coordinator is not None:
                protected.update(reference for _, reference, _ in cleanup)
            raise
        else:
            flush()
        finally:
            _measurement_scope.reset(token)

    @staticmethod
    def _statistic_argument(name, value, low, high, *, strict=False):
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not (low < value < high if strict else low <= value <= high)):
            raise ValueError(f'{name} must be a finite real scalar in the required range')
        try:
            result = float(value)
        except OverflowError as exc:
            raise ValueError(f'{name} must be a finite real scalar') from exc
        if not math.isfinite(result) or (strict and not low < result < high):
            raise ValueError(f'{name} must be a finite real scalar in the required range')
        return result

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def add_objective(
        self,
        name: Optional[Union[str, Variable]] = None,
        minimize: Optional[bool] = None,
        maximize: Optional[bool] = None,
        *,
        reduction: str = 'worst',
        weight: float = 1.0,
        statistic=None,
        percentile=None,
        sigma=None,
        test: Optional[str] = None,
    ) -> 'Optimizer':
        """Designate a measured metric or VariableSpace variable as an objective.

        For multi-objective optimization, all declared objectives are
        combined in their measured units by the weighted linear score in
        ``best``. An unavailable objective excludes the record from ranking
        without changing constraint feasibility.

        Parameters
        ----------
        name : str or Variable
            Registered metric name, or a variable in this VariableSpace. Variable
            values are read from recorded samples, never from live state.
        minimize : bool, optional
            Set to ``True`` to minimize (e.g. power, settling time).
            Mutually exclusive with ``maximize``.
        maximize : bool, optional
            Set to ``True`` to maximize (e.g. gain, bandwidth).
            Mutually exclusive with ``minimize``.
        reduction : {'worst', 'mean'}
            Reduce a collection metric across all declared conditions. Worst
            follows the objective direction. Mean requires finite values.
        weight : float
            Positive finite real scalar, excluding bool. Applies to best.
        statistic : {'worst', 'mean', 'yield'}, optional
            Sample selector for a native Monte Carlo target. Joint yield uses
            name=None. Numeric metrics default to the worst sample.
        percentile, sigma : float, optional
            Select a linear percentile in [0, 100] or a directional number of
            sample standard deviations. Supply at most one sample selector.
        test : str, optional
            Required alias for a suite metric or yield target. Omit for a
            design Variable or a single-test optimizer.

        Returns
        -------
        Optimizer
            ``self``, for method chaining.

        Notes
        -----
        Exactly one of ``minimize`` or ``maximize`` should be ``True``.
        For backwards compatibility, if neither is specified, defaults to
        ``minimize=True``.

        Examples
        --------
        Single-objective optimization::

            opt.add_objective('power_uW', minimize=True)

        Multi-objective optimization (equally weighted)::

            opt.add_objective('gain_dB', maximize=True)
            opt.add_objective('power_uW', minimize=True)
            best = opt.best  # Combined via linear equation
        """
        # Handle backwards compatibility
        # minimize=False historically meant "don't minimize" → maximize
        if minimize is False and maximize is None:
            maximize = True
        # Default: if neither specified, minimize
        elif minimize is None and maximize is None:
            minimize = True

        # Validation: can't specify both
        if minimize is True and maximize is True:
            raise ValueError("Cannot specify both minimize=True and maximize=True")

        if sum(value is not None for value in (statistic, percentile, sigma)) > 1:
            raise ValueError('Choose only one of statistic, percentile or sigma')
        if statistic is not None and (not isinstance(statistic, str)
                                      or statistic not in ('worst', 'mean', 'yield')):
            raise ValueError("statistic must be 'worst', 'mean' or 'yield'")
        name, source = self._resolve_target(name, test, statistic)
        if source == 'variable' and any(x is not None for x in (statistic, percentile, sigma)):
            raise ValueError('Statistical selectors require a metric or yield target')
        if percentile is not None:
            percentile = self._statistic_argument('percentile', percentile, 0, 100)
            statistic = 'percentile'
        if sigma is not None:
            sigma = self._statistic_argument('sigma', sigma, 0, math.inf)
            statistic = 'sigma'
        if not isinstance(reduction, str) or reduction not in ('worst', 'mean'):
            raise ValueError(f"Objective {name!r} reduction must be 'worst' or 'mean'")
        weight_error = f"Objective {name!r} weight must be a finite positive real scalar"
        if isinstance(weight, bool) or not isinstance(weight, Real):
            raise ValueError(weight_error)
        try:
            weight = float(weight)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(weight_error) from exc
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(weight_error)
        if name in self._objective_sources and self._objective_sources[name] != source:
            raise ValueError(f"Objective {name!r} already refers to a different value source")
        self._objective_sources[name] = source
        self._objectives[name] = {
            'minimize': minimize is True,
            'maximize': maximize is True,
            'reduction': reduction,
            'weight': weight,
            **({'statistic': statistic, 'percentile': percentile, 'sigma': sigma}
               if statistic is not None else {}),
        }
        return self

    def add_constraint(
        self,
        name: Optional[Union[str, Variable]] = None,
        min: Optional[float] = None,
        max: Optional[float] = None,
        *,
        statistic=None,
        confidence=None,
        test: Optional[str] = None,
    ) -> 'Optimizer':
        """Add an explicit feasibility constraint on a metric or VariableSpace variable.

        A point is feasible only when *all* constraints are satisfied.
        A NaN value cannot satisfy a declared constraint.
        Constraints are checked after a successful simulation; failed
        evaluations are marked ``feasible=None``.

        Parameters
        ----------
        name : str or Variable
            Metric name or variable in this VariableSpace. An explicit metric
            constraint replaces all spec-derived limits on that metric.
        min : float, optional
            Lower bound (inclusive).  ``None`` means unbounded below.
        max : float, optional
            Upper bound (inclusive).  ``None`` means unbounded above.
        statistic : {'yield'}, optional
            Use name=None to apply joint yield limits at every point of the
            target's declared Monte Carlo plan.
        confidence : float, optional
            A confidence level in (0, 1) for exact one-sided yield bounds.
        test : str, optional
            Required alias for a suite metric or yield target. Omit for a
            design Variable or a single-test optimizer.

        Returns
        -------
        Optimizer
            ``self``, for method chaining.
        """
        if statistic is not None and (not isinstance(statistic, str) or statistic != 'yield'):
            raise ValueError("Constraint statistic must be 'yield'")
        name, source = self._resolve_target(name, test, statistic)
        if source == 'yield':
            if min is None and max is None:
                raise ValueError('Yield requires min or max')
            min = self._statistic_argument('min', min, 0, 1) if min is not None else None
            max = self._statistic_argument('max', max, 0, 1) if max is not None else None
            if min is not None and max is not None and min > max:
                raise ValueError('Yield min must be at most max')
        elif confidence is not None:
            raise ValueError('confidence requires a yield constraint')
        if confidence is not None:
            confidence = self._statistic_argument('confidence', confidence, 0, 1, strict=True)
        if name in self._constraint_sources and self._constraint_sources[name] != source:
            raise ValueError(f"Constraint {name!r} already refers to a different value source")
        self._constraint_sources[name] = source
        self._constraints[name] = {'min': min, 'max': max}
        if source == 'yield':
            self._constraints[name]['confidence'] = confidence
        return self

    def _resolve_target(self, target, test, statistic=None):
        """Keep metric strings distinct from identity-checked VariableSpace variables."""
        if statistic == 'yield':
            if target is not None:
                raise ValueError("statistic='yield' requires name=None")
            self._target_test(test)
            return self._target_key(test, 'yield', None), 'yield'
        if isinstance(target, str):
            self._target_test(test)
            return self._target_key(test, 'metric', target), 'metric'
        if isinstance(target, Variable):
            if test is not None:
                raise ValueError("Variable targets are design-global; omit test=.")
            names = [name for name, var in self.space._vars.items() if var is target]
            if len(names) == 1:
                return self._target_key(None, 'variable', names[0]), 'variable'
            raise ValueError(
                f"Variable {target.name!r} must appear exactly once in this VariableSpace; "
                "pass the Variable used to construct the VariableSpace."
            )
        raise TypeError("Expected a metric name or a Variable from this VariableSpace")

    def _target_test(self, alias):
        if self._suite is not None:
            if not isinstance(alias, str) or alias not in self._suite:
                raise ValueError(
                    f"Expected test= with one of {list(self._suite)!r}; got {alias!r}.")
            return self._suite[alias]
        if alias is not None:
            raise ValueError("Omit test= when optimizing a single testbench")
        return self.test

    def _target_key(self, alias, source, name):
        return (alias, source, name) if self._suite is not None else name

    def _test_specs(self, alias=None):
        # Custom run-only test objects need not expose spec declarations.
        specs = getattr(self._target_test(alias), '_specs', ())
        return specs if isinstance(specs, (list, tuple)) else ()

    def add_margin(self, spec_name: str, amount: float, *, test: Optional[str] = None) -> 'Optimizer':
        """Tighten one named spec by an absolute, finite, nonnegative amount.

        Use the same numeric unit as the spec target (no parsing of its
        label): 3 for a dB target, 1e-3 for a voltage target stored in volts.
        Lower limits increase; upper limits decrease. Equality specs cannot
        have margins. Repeated calls replace the margin. An explicit metric
        constraint still overrides the spec, regardless of call order.
        Pass the spec's test alias for a suite and omit it for a single test.
        """
        declarations = self._test_specs(test)
        specs = [s for s in declarations if s['name'] == spec_name]
        if len(specs) != 1:
            available = [s['name'] for s in declarations]
            raise ValueError(
                f"Unknown or ambiguous spec name {spec_name!r}; "
                f"use a unique testbench spec name from {available!r}."
            )
        if specs[0]['op'] == '==':
            raise ValueError(
                f"Cannot add a margin to == spec {spec_name!r}; "
                "use an explicit add_constraint with min/max bounds."
            )
        if not isinstance(amount, (int, float)) or not math.isfinite(amount) or amount < 0:
            raise ValueError("Margin must be a finite, nonnegative number in the spec target's unit")
        key = (test, spec_name) if self._suite is not None else spec_name
        self._margins[key] = amount
        return self

    def _effective_constraints(self):
        """Fresh serializable limit descriptions, also used for evaluation."""
        if self._suite is None:
            return self._test_limits(self._test_specs(), self._constraints,
                                     self._constraint_sources)

        limits = []
        for alias in (*self._suite, None):
            bounds = {name: rule for (test, _, name), rule in self._constraints.items()
                      if test == alias}
            sources = {name: source for test, source, name in self._constraints
                       if test == alias}
            margins = {name: margin for (test, name), margin in self._margins.items()
                       if test == alias}
            specs = self._test_specs(alias) if alias is not None else ()
            limits.extend(dict(limit, test=alias) for limit in
                          self._test_limits(specs, bounds, sources, margins))
        return limits

    def _test_limits(self, specs, constraints, sources, margins=None):
        if margins is None:
            margins = self._margins
        explicit_metrics = {name for name in constraints if sources[name] == 'metric'}
        limits = []
        for spec in specs:
            if spec['metric'] in explicit_metrics:
                continue
            margin = margins.get(spec['name'], 0)
            target = spec['target']
            target += margin if spec['op'] in ('>', '>=') else -margin
            declaration = spec.get('spec')
            limits.append({
                'name': spec['metric'], 'value_source': 'metric',
                'op': spec['op'], 'target': target,
                'source': 'spec+margin' if spec['name'] in margins else 'spec',
                'spec_name': spec['name'], 'spec_target': spec['target'],
                'margin': margin, 'units': getattr(declaration, 'units', ''),
            })
        for name, bounds in constraints.items():
            source = sources[name]
            limits.append({
                'name': name, 'value_source': source, **bounds,
                'source': 'explicit constraint',
                'overrides': [s['name'] for s in specs
                              if source == 'metric' and s['metric'] == name],
            })
        return limits

    def _applied_params(self):
        """Freeze the complete sample after resolution snapping, before running."""
        return {name: var.value for name, var in self.space._vars.items()}

    @staticmethod
    def _record_params(record):
        """Older persisted records only captured the requested parameters."""
        return record.get('applied_params', record['params'])

    @staticmethod
    def _value(name, source, metrics, params):
        value = (params if source == 'variable' else metrics).get(name)
        if isinstance(value, Complex) and not isinstance(value, Real):
            raise ValueError(
                f"optimizer value {name!r}: complex values cannot be ordered; "
                "choose result.real or abs(result).")
        return value

    # ------------------------------------------------------------------
    # Single evaluation
    # ------------------------------------------------------------------

    def _uses_native_run(self):
        return self._native_run(self.test)

    @staticmethod
    def _native_run(handle):
        if isinstance(handle, SelectedTestbench) and getattr_static(handle, 'run', _UNSET) is not _UNSET:
            return False
        test = authored_test(handle)
        return (isinstance(test, ModuleTestbench)
                and getattr(test.run, '__func__', None) is ModuleTestbench.run)

    def _preflight(self, n_workers, *, sweep=False):
        return self._test_preflight(self.test, n_workers, sweep=sweep)

    def _test_preflight(self, test, n_workers, *, sweep=False, alias=None):
        native = self._native_run(test)
        if self._measurement_path is not None and not native:
            raise TypeError('db_path requires a native ModuleTestbench execution path.')
        # Validate before applying the behavioral backend's serial policy.
        resolved = resolve_n_workers(n_workers)
        collection = False
        monte_carlo = None
        if native:
            corners, monte_carlo = test._run_declarations()
            axes = test._condition_axes()
            collection = monte_carlo is not None or corners is not None or test._has_condition_grid()
            if collection:
                self._check_design_overlap(test, axes)
        yield_key = self._target_key(alias, 'yield', None)
        wants_yield = yield_key in self._objectives or yield_key in self._constraints
        wants_statistics = any(
            config.get('statistic') is not None and (self._suite is None or key[0] == alias)
            for key, config in self._objectives.items())
        if (wants_yield or wants_statistics) and monte_carlo is None:
            raise MonteCarloError(f'Optimizer: statistical selectors require declared Monte Carlo for test {alias!r}')
        if wants_yield and not any(limit['value_source'] == 'metric'
                                   and limit.get('test') == alias
                                   and ('op' in limit or limit['min'] is not None
                                        or limit['max'] is not None)
                                   for limit in self._effective_constraints()):
            name = alias if alias is not None else test.report_key
            raise MonteCarloError(
                f'Optimizer: joint yield requires at least one effective metric/spec check for test {name!r}.')
        if resolved > 1 and (not native or (
                sweep and not collection and not isinstance(test, ModuleTestbench))):
            raise TypeError(
                "Parallel optimization requires a native ModuleTestbench execution path. "
                f"The run() on {type(test).__name__} cannot be split across workers.")
        if native and self._suite is not None:
            resolved = resolve_n_workers(resolved, backend=test._effective_simulator())
        elif native and self._backend_name() == 'behavioral':
            resolved = 1
        return collection, resolved

    def _check_design_overlap(self, test, axes):
        condition_vars = [leaf for var, _ in test._variable_lists
                          for leaf in _leaf_variables(var)]
        supplies = axes['supply']
        if supplies is not None and supplies[0] is not None and test.netlist is not None:
            # Resolve the declared source without applying its voltage or
            # admitting the rest of the sweep. The planner owns setup errors.
            _, source, _ = _resolve_supply_source(test.netlist, supplies[1])
            if source is not None:
                condition_vars.extend(_leaf_variables(source.dc))
        for var in self.space._vars.values():
            if any(var is condition for condition in condition_vars):
                raise SimulationConfigurationError(
                    f"Optimizer: Variable {var.name!r} is both a design variable and a declared "
                    "condition. Remove it from VariableSpace or clear its condition declaration.")

    def _collection_target(self, test=None):
        if test is None:
            test = self.test
        planned = test._plan_runs(corner=None, _allocate_output=False)
        if planned is None:
            return None
        groups = [[member if isinstance(member, str) else member.name for member in group]
                  for group in test._groups]
        target = {
            'report_key': test.report_key, 'owner_path': test.owner_path,
            'inventory': [
                dict(key=run.key, corner=run.corner, temperature=run.temperature,
                     supply=run.supply, supply_source=run.supply_source,
                     variables=[[var.name, value] for var, value in run.variable_values],
                     groups=groups)
                for run in planned
            ],
        }
        if planned and planned[0].sample is not None:
            target.update(
                settings=asdict(planned[0].monte_carlo), backend=test._effective_simulator(),
                law=self._mc_law(test)[0],
                spec_ids={item['name']: getattr(item.get('spec'), 'key', item['name'])
                          for item in test._specs},
                samples=[dict(key=run.key, seed=run.sample.seed, base_seed=run.sample.base_seed,
                              behavioral_records=[asdict(item) for item in run.sample.behavioral_records or ()])
                         for run in planned],
            )
        return deepcopy(target)

    def _mc_projection(self, test, guards):
        """Encode managed expressions independently of applied design values."""
        from silk.circuit._behavioral_identity import _dump, _value_key
        from silk.simulation._replay import _plain
        from silk.simulation.variation import Normal, Uniform

        roles = {id(var): ('design', name) for name, var in self.space._vars.items()}
        for index, (target, _) in enumerate(test._variable_lists):
            for var in _leaf_variables(target):
                roles[id(var)] = ('condition', index, var.name)

        def project(value):
            if isinstance(value, Variable):
                guards.append(value)
                role = roles.get(id(value))
                return ['variable', role if role is not None else (value.name, _value_key(value.value))]
            if isinstance(value, _VarExpr):
                return ['expression', value._fn.__name__, [project(op) for op in value._ops]]
            if isinstance(value, (Normal, Uniform)):
                fields = ((value.nominal, value.sigma) if isinstance(value, Normal)
                          else (value.low, value.high))
                return [type(value).__name__, value.variation, value.name, [project(x) for x in fields]]
            if isinstance(value, dict):
                return ['mapping', sorted([[project(k), project(v)] for k, v in value.items()], key=_dump)]
            if isinstance(value, (tuple, list)):
                return [type(value).__name__, [project(x) for x in value]]
            try:
                return _value_key(value)
            except TypeError:
                return _value_key(_plain(value))

        return project

    def _mc_law(self, handle):
        """Snapshot managed declarations and retain separate live binding guards."""
        from functools import partial

        from silk.circuit._behavioral_identity import _dump, _value_key
        from silk.simulation._behavioral_elements import AlgebraicModel
        from silk.simulation._replay import _plain
        from silk.simulation.behavioral import BehavioralEngine
        from silk.simulation.conditions import apply_inherited_supply
        from silk.simulation.variation import DRAW_SCHEME

        if isinstance(handle, SelectedTestbench):
            with execution_scope(handle._entry()):
                return self._mc_law(authored_test(handle))

        test = handle
        backend = test._effective_simulator()
        guards = []
        project = self._mc_projection(test, guards)
        netlist = test.netlist
        if backend == 'behavioral':
            saved = netlist._supply_voltage, netlist._supply_source
            try:
                if not netlist._supply_explicit:
                    apply_inherited_supply(netlist, test._inherited_supply())
                blocks, _ = BehavioralEngine()._flatten(netlist, report=False)
            finally:
                netlist._supply_voltage, netlist._supply_source = saved
            declarations = []
            for key, block in blocks.items():
                model = block.device
                if isinstance(model, AlgebraicModel):
                    model_key = (type(model).__qualname__, project(vars(model)))
                else:
                    fn = model._behavioral_model
                    guards.append(fn)
                    bound = []
                    while isinstance(fn, partial):
                        bound.append(project((fn.args, fn.keywords)))
                        fn = fn.func
                    code = getattr(fn, '__code__', getattr(getattr(fn, '__call__', None), '__code__', None))
                    model_key = (project(model._behavioral_params), _value_key(code),
                                 model._behavioral_execution, bound)
                declarations.append((key, block.segments, block.mismatch, _plain(block.pins), model_key))
            law = (backend, DRAW_SCHEME, declarations)
        else:
            pdk_fields = ('library_location', 'extra_includes', 'corners', 'default_corner',
                          'statistical', 'user_units', 'xyce_library_location',
                          'xyce_extra_includes', 'osdi_files')

            def pdk_config(pdk):
                return [(name, _plain(getattr(pdk, name, None))) for name in pdk_fields]

            def configuration(module):
                return (module.mismatch_enabled, pdk_config(module.pdk_details),
                        [(name, configuration(entry['device']))
                         for name, entry in module.elem_dict.items()
                         if hasattr(entry['device'], 'elem_dict')])

            law = (backend, pdk_config(test.pdk_details), configuration(netlist))
        return _dump(_value_key(law)), tuple(guards)

    @staticmethod
    def _same_bindings(left, right):
        return len(left) == len(right) and all(a is b for a, b in zip(left, right))

    def _confidence_contract(self, handles, *, invocation=False):
        from silk.circuit._behavioral_identity import _dump, _value_key
        from silk.simulation._replay import _plain

        limits = self._effective_constraints()
        contracts = []
        guards = []
        for alias, test in handles:
            requested = next((lim for lim in limits if lim.get('test') == alias
                              and lim.get('confidence') is not None), None)
            if not self._native_run(test):
                continue
            corners, settings = test._run_declarations()
            if settings is None or (requested is None and not invocation):
                continue
            law, bindings = self._mc_law(test)
            guards.extend((test, *bindings))
            member_limits = [lim for lim in limits if lim.get('test') == alias]
            checks = self._mc_checks(member_limits)
            # Every extractor participates in sample success. Derived metrics
            # also depend on their inputs' declarations.
            project = self._mc_projection(test, guards)
            metrics = []
            for entry in test._metrics:
                for field in ('fn', 'extractor', 'expression'):
                    if field in entry:
                        guards.append(entry[field])
                metric_values = {key: project(value) for key, value in entry.items()
                                 if key in ('name', 'type', 'params', 'analysis',
                                            'slots', 'signals', 'expression')}
                metrics.append(metric_values)
            spec_ids = [(spec['name'], getattr(spec.get('spec'), 'key', None))
                        for spec in test._specs]
            conditions = [(var.name, tuple(values)) for var, values in test._variable_lists]
            groups = [[var if isinstance(var, str) else var.name for var in group]
                      for group in test._groups]
            contract = dict(test=alias, report_key=test.report_key, owner_path=test.owner_path,
                            law=law, n=settings.n, variation=settings.variation,
                            corners=corners, axes=_plain(test._condition_axes()),
                            variables=_plain(conditions), groups=groups, checks=_plain(checks),
                            spec_ids=spec_ids, metrics=metrics, requested=deepcopy(requested))
            if invocation:
                contract.update(settings=_plain(settings), limits=_plain(member_limits))
            contracts.append(contract)
        if invocation:
            guards.extend(self.space._vars.values())
            contracts.append(dict(limits=_plain(limits)))
        return _dump(_value_key(contracts)), tuple(guards)

    def _begin_mc_invocation(self, points):
        handles = tuple(self._suite.items()) if self._suite is not None else ((None, self.test),)
        confidences = [rule['confidence'] for rule in self._constraints.values()
                       if rule.get('confidence') is not None]
        prior = set(self._mc_used_streams)
        for _, handle in handles:
            if not isinstance(handle, SelectedTestbench):
                continue
            report = handle.report
            if isinstance(report, MonteCarloResults):
                if report._draw_scheme is not None:
                    prior.update(('behavioral', report.settings.seed, key[1]) for key in report.seeds)
                else:
                    prior.update(('spice', seed) for seed in report.seeds.values())
        self._mc_used_streams.update(prior)
        state = dict(handles=handles, prior=prior, used=set(), count=len(points), records=[],
                     confidence=max(confidences) if confidences else None, allocation=None)
        if confidences:
            state['frozen'], state['frozen_bindings'] = self._confidence_contract(handles, invocation=True)
            state['contract'], state['bindings'] = self._confidence_contract(handles)
        return state

    def _mc_drift(self, invocation, applied=None):
        if invocation is None or invocation['confidence'] is None:
            return None
        if applied is not None and self._applied_params() != applied:
            return 'Optimizer: applied design values changed during the confidence invocation.'
        try:
            current, bindings = self._confidence_contract(invocation['handles'], invocation=True)
            if (current == invocation['frozen']
                    and self._same_bindings(bindings, invocation['frozen_bindings'])):
                return None
        except (CircuitError, TypeError, ValueError, AttributeError, KeyError) as exc:
            return f'Optimizer: confidence declarations became invalid during the invocation ({exc}).'
        return 'Optimizer: confidence declarations changed during the invocation.'

    @staticmethod
    def _mc_stream(sample):
        if sample['base_seed'] is not None:
            return ('behavioral', sample['base_seed'], sample['key'][1])
        return ('spice', sample['seed'])

    def _require_no_mc_drift(self, invocation):
        reason = self._mc_drift(invocation)
        if reason is not None:
            self._invalidate_confidence(invocation, reason)
            raise MonteCarloError(reason)
    def _mc_candidate_allocation(self, invocation, index, targets):
        if invocation is None or invocation['confidence'] is None:
            return None
        tails = []
        for alias, target in targets:
            if target is None or 'samples' not in target:
                continue
            samples = target['samples']
            streams = [self._mc_stream(sample) for sample in samples]
            by_point = [(sample['key'][0], stream) for sample, stream in zip(samples, streams)]
            if len(set(by_point)) != len(by_point):
                raise MonteCarloError('Optimizer: duplicate Monte Carlo sample streams within a point')
            limit = self._constraints.get(self._target_key(alias, 'yield', None), {})
            if limit.get('confidence') is None:
                continue
            prior = invocation['prior'] | (self._mc_used_streams - invocation['used'])
            if prior.intersection(streams):
                name = alias if alias is not None else target['report_key']
                raise MonteCarloError(
                    f'Optimizer: confidence for test {name!r} requires fresh Monte Carlo samples; '
                    'sample streams overlap earlier evidence. Choose a fresh set_monte_carlo(seed=...) '
                    'before evaluating this candidate, or omit confidence= for an empirical result.')
            for point in dict.fromkeys(sample['key'][0] for sample in samples):
                for bound, side in (('min', 'lower'), ('max', 'upper')):
                    if limit.get(bound) is not None:
                        tails.append(dict(test=alias, point=point, side=side,
                                          confidence=limit['confidence']))
        if not tails:
            raise MonteCarloError('Optimizer: confidence requires a nonempty full Monte Carlo target')
        allocation = invocation['allocation']
        j = self._mc_call_count + 1 if allocation is None else allocation['call_index']
        budget = (1 - Fraction(invocation['confidence'])) / (j * (j + 1))
        share = budget / invocation['count']
        looks = invocation.get('sample_counts')
        exact_alpha = share / (len(tails) * (len(looks) if looks else 1))
        alpha = float(exact_alpha)
        if alpha > exact_alpha:
            alpha = math.nextafter(alpha, 0)
        if not math.isfinite(alpha) or alpha <= 0:
            raise MonteCarloError('Optimizer: allocated Monte Carlo tail error alpha is not positive and finite')
        budget, share = float(budget), float(share)
        if allocation is None:
            self._mc_call_count = j
            allocation = dict(call_index=j, strictest_confidence=invocation['confidence'],
                              candidate_count=invocation['count'], call_budget=budget,
                              candidate_budget=share, candidates=[])
            invocation['allocation'] = allocation
            self._mc_allocations.append(allocation)
        result = dict(call_index=j, strictest_confidence=invocation['confidence'],
                      candidate_count=invocation['count'], candidate_index=index,
                      call_budget=budget, candidate_budget=share, tail_count=len(tails),
                      tails=[dict(tail, alpha=alpha) for tail in tails], fresh=True,
                      contract=invocation['contract'], invalidated=None)
        if looks:
            result.update(sample_counts=looks, look_count=len(looks))
        allocation['candidates'].append(deepcopy(result))
        return result

    def _remember_mc_launch(self, target, invocation):
        if target is not None and 'samples' in target:
            streams = {self._mc_stream(sample) for sample in target['samples']}
            self._mc_used_streams.update(streams)
            if invocation is not None:
                invocation['used'].update(streams)

    def _invalidate_confidence(self, invocation, reason):
        if invocation['allocation'] is not None:
            invocation['allocation']['invalidated'] = reason
        for record in invocation['records']:
            certificate = record['verification']['confidence']
            certificate['invalidated'] = reason
            if record['feasible'] is True:
                record['feasible'] = None

    def _finish_mc_candidate(self, record, invocation, certificate, reason):
        if certificate is None:
            return
        if 'sample_counts' in certificate:
            certificate['complete'] = (record['status'] == 'success'
                                       and record['verification']['complete']
                                       and certificate['invalidated'] is None)
        record['verification']['confidence'] = certificate
        invocation['records'].append(record)
        self._mc_certificates[certificate['call_index'], certificate['candidate_index']] = (
            id(record), invocation['bindings'], deepcopy(certificate),
            record['status'] == 'success' and record['verification']['complete'],
            {item['test']: deepcopy(item['points']) for item in record['verification'].get('monte_carlo', ())})
        if reason is not None:
            self._invalidate_confidence(invocation, reason)
            raise MonteCarloError(reason)

    @staticmethod
    def _work_identity(key):
        if type(key) is tuple:
            return (tuple, tuple(Optimizer._work_identity(item) for item in key))
        return (type(key), key)

    @staticmethod
    def _run_options(sampling, max_runs, screen, n_conditions, keep, sample_counts):
        if isinstance(sampling, str) and sampling in ('full', 'worst_first', 'explore'):
            mode = sampling
        elif callable(sampling):
            mode = 'callable'
            for function in (sampling, getattr(sampling, '__call__', None)):
                if any(check(function) for check in
                       (iscoroutinefunction, isasyncgenfunction, isgeneratorfunction)):
                    raise TypeError('Optimizer sampling strategy: expected a synchronous function.')
            try:
                contract = signature(sampling)
            except (ValueError, TypeError):
                contract = None
            if contract is not None:
                try:
                    contract.bind([], [], budget={}, seed=0)
                except TypeError as exc:
                    raise TypeError(f'Optimizer sampling strategy: {exc}') from exc
        else:
            raise ValueError("Optimizer: sampling must be 'full', 'worst_first', 'explore' or callable.")
        for name, value in [('keep', keep), ('n_conditions', n_conditions)]:
            if name == 'n_conditions' and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f'Optimizer: {name} must be a positive integer.')
        if mode in ('full', 'worst_first') and (n_conditions is not None or keep != 3):
            raise ValueError('Optimizer: n_conditions and keep require explore or callable sampling.')
        if screen is not None and (mode == 'full' or not isinstance(screen, (tuple, list))):
            raise ValueError('Optimizer: screen must be a list or tuple for non-full sampling.')
        if max_runs is not None:
            if isinstance(max_runs, bool) or not isinstance(max_runs, Integral) or max_runs < 0:
                raise ValueError('Optimizer: max_runs must be None or a nonnegative integer.')
            max_runs = int(max_runs)
        if sample_counts is not None:
            if (mode not in ('explore', 'callable')
                    or not isinstance(sample_counts, (list, tuple)) or not sample_counts
                    or any(isinstance(n, bool) or not isinstance(n, Integral) or n <= 0
                           for n in sample_counts)
                    or any(a >= b for a, b in zip(sample_counts, sample_counts[1:]))):
                raise ValueError('Optimizer: sample_counts requires explore or callable sampling '
                                 'and a strictly increasing list or tuple of positive integers.')
            sample_counts = tuple(map(int, sample_counts))
        return mode, max_runs, sample_counts

    def _condition_admission(self, cost, screen, n_conditions, keep, seed, sample_counts=None):
        mode = cost['sampling']
        if mode == 'full' or (mode == 'worst_first' and screen is None):
            return cost
        if cost['unknown'] and mode in ('explore', 'callable'):
            raise NotSupportedError('Optimizer: exploration requires native test execution.')
        tests = cost['tests']
        if sample_counts is not None:
            counts = {test['test']: max(key[1] for key in test['run_keys']) + 1
                      for test in tests if test['kind'] == 'monte_carlo'}
            if not counts or any(n != sample_counts[-1] for n in counts.values()):
                raise ValueError('Optimizer: sample_counts must end at the declared N of every '
                                 f'Monte Carlo member, found {counts!r}.')
        lookup = {}
        prefixes = {test['test']: [] for test in tests}
        for test in tests:
            alias = test['test']
            for key in test['condition_keys'] or ():
                qualified = key if self._suite is None else (alias, key)
                lookup[self._work_identity(qualified)] = alias, key
        for supplied in screen or ():
            try:
                alias, key = lookup[self._work_identity(supplied)]
            except (KeyError, TypeError):
                raise ValueError(f'Optimizer: unknown screen condition {supplied!r}.') from None
            if key in prefixes[alias]:
                raise ValueError(f'Optimizer: duplicate screen condition {supplied!r}.')
            prefixes[alias].append(key)
        cost['_screen'] = prefixes
        if mode == 'worst_first':
            return cost
        _sampling_rng(0 if seed is None else seed)
        selection_seed = seed if seed is not None else np.random.SeedSequence().entropy
        keep = int(keep)
        n_conditions = None if n_conditions is None else int(n_conditions)
        caps = {}
        initial = {}
        full = explored = retry_full = retry_explored = 0
        for ordinal, test in enumerate(tests):
            alias = test['test']
            conditions = test['condition_keys']
            prefix = prefixes[alias]
            cap = len(conditions) if n_conditions is None else min(n_conditions, len(conditions))
            caps[alias] = cap
            if len(prefix) > cap:
                raise ValueError(f'Optimizer: screen exceeds n_conditions for test {alias!r}.')
            remaining = [key for key in conditions if key not in prefix]
            if mode == 'explore':
                if n_conditions is not None:
                    rng = np.random.default_rng(np.random.SeedSequence(
                        selection_seed, spawn_key=(1, ordinal)))
                    remaining = [remaining[i] for i in rng.choice(
                        len(remaining), size=cap - len(prefix), replace=False)]
                initial[alias] = prefix + remaining
            rows = test['runs_per_candidate']
            retries = test['retry_reserve_per_candidate']
            full += rows
            retry_full += retries
            if conditions:
                explored += cap * (rows // len(conditions))
                retry_explored += cap * (retries // len(conditions))
        count = cost['candidates']
        survivors = min(keep, count)
        completion = survivors * (full - explored)
        runs = count * explored + completion
        retries = count * retry_explored + survivors * (retry_full - retry_explored)
        look_cost = {}
        if sample_counts is not None:
            last = len(sample_counts) - 1
            active_caps = (count, *(survivors if j == last else
                                   max(survivors, (count + 2**j - 1) // 2**j)
                                   for j in range(1, last + 1)))
            selected_mc = sum(caps[test['test']] for test in tests if test['kind'] == 'monte_carlo')
            selected_retry = sum(caps[test['test']] for test in tests
                                 if test['retry_reserve_per_candidate'])
            increments = [b - a for a, b in zip((0, *sample_counts), sample_counts)]
            work = [h * delta for h, delta in zip(active_caps, increments)]
            new_runs = [selected_mc * attempts for attempts in work]
            new_runs[0] += count * (explored - selected_mc * sample_counts[-1])
            runs = sum(new_runs) + completion
            retries = selected_retry * sum(work) + survivors * (retry_full - retry_explored)
            look_cost = dict(sample_counts=sample_counts, active_caps=active_caps,
                             new_runs=tuple(new_runs))
        required = runs + retries
        limit = cost['max_runs']
        cost.update(runs=runs, retry_reserve=retries, required_runs=required,
                    fits=None if limit is None else required <= limit,
                    exploration=dict(condition_limit=n_conditions, screen=list(screen or ()),
                                     keep=survivors, full_runs=count * full,
                                     initial_runs=look_cost['new_runs'][0] if look_cost else count * explored,
                                     completion_runs=completion,
                                     bound_kind='upper_bound', selection_seed=selection_seed,
                                     initial_keys=initial if mode == 'explore' else None, **look_cost),
                    _caps=caps, _keep=keep, _seed=seed)
        return cost

    def _count_members(self, members, candidates, sampling, limit):
        native = [(alias, test, request) for alias, test, _, request, _ in members
                  if self._native_run(test)]
        if native:
            _check_process_sources((), tests=native)
        tests, unknown = [], []
        for alias, test, _, request, workers in members:
            if not self._native_run(test):
                name = alias if alias is not None else type(test).__name__
                unknown.append(dict(test=name, reason='run override has no planner-owned count'))
                tests.append(dict(test=alias, report_key=None, owner_path=None, kind='custom',
                                  condition_keys=None, run_keys=None, runs_per_candidate=None,
                                  retry_reserve_per_candidate=None, workers=workers))
                continue
            planned = test._plan_runs(corner=request, _allocate_output=False)
            kind, keys, reserve = _optimizer_plan_inventory(test, planned, request)
            conditions = list(dict.fromkeys(key[0] for key in keys)) if kind == 'monte_carlo' else keys
            tests.append(dict(test=alias, report_key=test.report_key, owner_path=test.owner_path,
                              kind=kind, condition_keys=list(conditions), run_keys=keys,
                              runs_per_candidate=len(keys), retry_reserve_per_candidate=reserve,
                              workers=workers))
        if not candidates:
            runs = reserve = 0
        elif unknown:
            runs = reserve = None
        else:
            runs = candidates * sum(test['runs_per_candidate'] for test in tests)
            reserve = candidates * sum(test['retry_reserve_per_candidate'] for test in tests)
        required = None if runs is None else runs + reserve
        return deepcopy(dict(
            candidates=candidates, sampling=sampling, tests=tests, runs=runs, retry_reserve=reserve,
            required_runs=required, max_runs=limit,
            fits=None if required is None or limit is None else required <= limit, unknown=unknown,
        ))

    def _admit_runs(self, members, candidates, sampling, limit,
                    screen=None, n_conditions=None, keep=3, seed=0, sample_counts=None):
        if sampling == 'full' and limit is None:
            return None
        cost = self._condition_admission(
            self._count_members(members, candidates, sampling, limit),
            screen, n_conditions, keep, seed, sample_counts)
        if cost['unknown'] and (sampling == 'worst_first' or cost['required_runs'] is None):
            name = cost['unknown'][0]['test']
            raise NotSupportedError(
                f"Optimizer: test {name!r} has a run override whose physical run count "
                "cannot be bounded. Use native test execution.")
        if cost['fits'] is False:
            raise ValueError(
                f"Optimizer: max_runs={limit} cannot cover {cost['runs']} planned runs plus "
                f"{cost['retry_reserve']} retry reservations ({cost['required_runs']} required); "
                "increase max_runs or change the declared plan.")
        return cost

    def preview(self, n=1, method='lhs', corner=_UNSET, *, seed=0,
                n_workers=None, sampling='full', max_runs=None,
                screen=None, n_conditions=None, keep=3, sample_counts=None):
        """Count the declared attempts for a sweep without applying design points."""
        mode, limit, sample_counts = self._run_options(
            sampling, max_runs, screen, n_conditions, keep, sample_counts)
        resolve_n_workers(n_workers)
        if getattr(self.space.sample, '__func__', None) is VariableSpace.sample:
            points = self.space._sample(n, method=method, seed=seed)
        else:
            points = list(self.space.sample(n, method=method, seed=seed))
        members = self._sweep_members(corner, n_workers, exploration=mode in ('explore', 'callable'))
        cost = self._condition_admission(self._count_members(members, len(points), mode, limit),
                                         screen, n_conditions, keep, seed, sample_counts)
        return {key: value for key, value in cost.items() if not key.startswith('_')}

    def _sweep_members(self, corner, n_workers, *, exploration=False):
        if self._suite is not None:
            return self._suite_preflight(corner, n_workers)
        if exploration and not self._native_run(self.test):
            raise NotSupportedError('Optimizer: exploration requires native test execution.')
        collection, resolved = self._preflight(n_workers, sweep=not exploration)
        request = (None if collection else 'tt') if corner is _UNSET else corner
        return [(None, self.test, collection, request, resolved)]

    def _check_scalar_admission(self, test, request, admitted):
        if self._native_run(test):
            corners, mc = test._run_declarations()
            _, keys, _ = _optimizer_plan_inventory(test, None, request)
            if (corners is None and mc is None and not test._has_condition_grid()
                    and keys == admitted['run_keys']
                    and test.owner_path == admitted['owner_path']
                    and test.report_key == admitted['report_key']):
                return
        raise SimulationConfigurationError(
            'Optimizer: declared scalar run changed after admission. '
            'Start a new invocation with the current declarations.')

    def _scheduling(self, members, targets, record, admission):
        mode = admission['sampling'] if admission is not None else 'full'
        compatibility = []
        orders = []
        for index, ((alias, test, collection, request, _), target) in enumerate(zip(members, targets)):
            if not collection:
                canonical = [target['corner']]
                kind, reserve = 'scalar', 0
                identity = {key: target[key] for key in ('owner_path', 'report_key', 'corner')}
            else:
                mc = target is not None and 'settings' in target
                kind = 'monte_carlo' if mc else 'deterministic'
                canonical = [row['key'] for row in target['inventory']
                             if request is None or row['corner'] == str(request)] if target else []
                reserve = len(canonical) if mc and target['settings']['samples_per_process'] > 1 else 0
                identity = {key: value for key, value in (target or {}).items()
                            if key not in ('samples', 'settings')}
                if mc:
                    identity['settings'] = {key: target['settings'][key]
                                            for key in ('n', 'variation', 'min_yield')}
            compatibility.append((alias, kind, identity))
            available = (admission['tests'][index] if admission is not None else None)
            if available is not None:
                if not collection:
                    self._check_scalar_admission(test, request, available)
                if collection and request is not None:
                    requested = test._plan_runs(corner=request, _allocate_output=False)
                    kind, canonical, reserve = _optimizer_plan_inventory(test, requested, request)
                if (not self._native_run(test) or available['kind'] != kind
                        or available['run_keys'] != canonical
                        or available['retry_reserve_per_candidate'] != reserve
                        or available['owner_path'] != test.owner_path
                        or available['report_key'] != test.report_key):
                    raise SimulationConfigurationError(
                        f'Optimizer: declared run inventory for test {alias!r} changed after '
                        'admission. Start a new invocation with the current declarations.')
            orders.append(dict(test=alias, canonical=canonical, ordered=list(canonical),
                               submitted=None, rerun=None, kind=kind, reserve=reserve,
                               owner_path=test.owner_path, report_key=test.report_key))
        objective_config = [(key, self._objective_sources.get(key),
                             {k: v for k, v in value.items() if k != 'weight'})
                            for key, value in self._objectives.items()]
        frozen = deepcopy((compatibility, record['constraints'], objective_config))
        if mode == 'worst_first':
            for order in orders:
                learned = self._learn_order(order, frozen)
                prefix = self._expand_conditions(
                    order, admission.get('_screen', {}).get(order['test'], ()))
                order['ordered'] = prefix + [key for key in learned if key not in prefix]
        budget = dict(max_runs=None, call_required_runs=None,
                      candidate_reserved_runs=None, retry_reserve=None)
        if admission is not None:
            reserve = sum(test['retry_reserve_per_candidate'] for test in admission['tests'])
            candidate = sum(test['runs_per_candidate'] for test in admission['tests']) + reserve
            budget.update(max_runs=admission['max_runs'], call_required_runs=admission['required_runs'],
                          candidate_reserved_runs=candidate, retry_reserve=reserve)
            if not members:
                orders = [dict(test=test['test'], canonical=test['run_keys'],
                               ordered=test['run_keys'], submitted=None, rerun=None)
                          for test in admission['tests']]
        return dict(mode=mode, compatibility=frozen if members else None, orders=orders, budget=budget)

    def _learn_order(self, order, compatibility):
        keys = order['canonical']
        mc = order['kind'] == 'monte_carlo'
        groups = {}
        for key in keys:
            groups.setdefault(key[0] if mc else key, []).append(key)
        if len(groups) < 2:
            return list(keys)
        counts = {key: [[0, 0] for _ in range(3)] for key in groups}

        def vote(category, values, extreme=None):
            values = {key: value for key, value in values if self._mc_real(value)}
            if not values:
                return
            target = extreme(values.values()) if extreme is not None else True
            for key in groups.keys() & values.keys():
                value = values[key]
                counter = counts[key][category]
                counter[0] += int(value == target)
                counter[1] += 1

        alias = order['test']
        for record in self._history:
            schedule = record.get('scheduling', {})
            if schedule.get('compatibility') != compatibility:
                continue
            coverage = record['coverage']
            if 'selection' in schedule and not coverage['complete']:
                continue
            if self._suite is not None:
                coverage = coverage['tests'].get(alias, {})
            unexpected = set(coverage.get('unexpected_keys', ()))
            rows = {row['key']: row for row in record['conditions']
                    if row.get('test') == alias and row['key'] not in unexpected}
            limits = [limit for limit in record['constraints'] if limit.get('test') == alias]
            if mc:
                evidence = next((item for item in record['verification'].get('monte_carlo', ())
                                 if item['test'] == alias), None)
                if evidence is None:
                    continue
                points = [point for point in evidence['points'] if not point['missing'] and point['trials']]
                vote(0, ((point['key'], int(point['decision'] == 'fail')) for point in points
                         if point['decision'] in ('pass', 'fail')))
                override = evidence['override']
                if override is None:
                    floor = evidence['original_min_yield']
                    floor = 1 if floor is None else floor
                    for index in range(len(evidence['checks'])):
                        vote(2, ((point['key'], point['marginal'][index] / point['trials'] - floor)
                                 for point in points), min)
                else:
                    for side, bound, sign in [('min', 'lower', 1), ('max', 'upper', -1)]:
                        threshold = override[side]
                        if threshold is not None:
                            field = bound if override.get('confidence') is not None else 'fraction'
                            vote(2, ((point['key'], sign * (point[field] - threshold))
                                     for point in points if self._mc_real(point[field])), min)
            else:
                checks = self._mc_checks(limits)
                variable_limits = [limit for limit in limits if limit['value_source'] == 'variable']
                variables_pass = self._check_feasible({}, self._record_params(record), variable_limits)
                metric_limits = [limit for limit in limits if limit['value_source'] == 'metric']
                failed = {}
                for key, row in rows.items():
                    if row['status'] in ('failed', 'metric_error'):
                        failed[key] = 1
                    elif row['status'] == 'success':
                        feasible = row['feasible']
                        if feasible is False and not variables_pass:
                            # A design-wide limit can mask the condition verdict.
                            feasible = self._check_feasible(row['metrics'], constraints=metric_limits)
                        if feasible is not None:
                            failed[key] = int(not feasible)
                vote(0, failed.items())
                for check in checks:
                    readings = []
                    for key, row in rows.items():
                        value = (row['metrics'] or {}).get(check['name'])
                        if row['status'] == 'success' and self._mc_real(value):
                            target = check['target']
                            infinity = (-math.inf, math.inf)
                            if value in infinity or target in infinity:
                                if value == target:
                                    continue
                                difference = math.inf if value > target else -math.inf
                            else:
                                value = int(value) if isinstance(value, Integral) else float(value)
                                target = int(target) if isinstance(target, Integral) else float(target)
                                try:
                                    difference = value - target
                                except OverflowError:
                                    difference = Fraction(value) - Fraction(target)
                                else:
                                    if difference in infinity:
                                        difference = Fraction(value) - Fraction(target)
                            op = check['op']
                            slack = (difference if op in ('>', '>=') else
                                     -difference if op in ('<', '<=') else
                                     -abs(difference) if op == '==' else abs(difference))
                            readings.append((key, slack))
                    vote(2, readings, min)
            for objective in record['objectives']:
                if objective.get('test') != alias or objective['source'] == 'variable':
                    continue
                if mc:
                    readings = ((point['key'], point['value'])
                                for point in objective.get('by_condition', ()))
                else:
                    readings = ((key, (row['metrics'] or {}).get(objective['name']))
                                for key, row in rows.items() if row['status'] == 'success')
                vote(1, readings, max if objective['minimize'] else min)

        def rates(key):
            return tuple(Fraction(hits, total) if total else 0 for hits, total in counts[key])

        return [key for point in sorted(groups, key=rates, reverse=True) for key in groups[point]]

    @staticmethod
    def _store_scheduling(record, scheduling):
        record['scheduling'] = deepcopy(dict(scheduling, orders=[
            {field: order[field] for field in ('test', 'canonical', 'ordered', 'submitted', 'rerun')}
            for order in scheduling['orders']
        ]))

    def evaluate(self, point: Dict[str, Any], corner: str = _UNSET, *,
                 n_workers: Optional[Any] = None,
                 sampling='full', max_runs=None, screen=None,
                 n_conditions=None, seed=0, sample_counts=None) -> Dict:
        """Apply a design point and log scalar or collection evidence.

        Omit corner for the full declared plan or the scalar default 'tt'.
        Explicit None follows the test's default. An explicit corner can
        produce evidence for only part of the declared target. The worker
        budget applies to the active test's conditions. Built-in modes visit
        suite tests in mapping order. Exploration can record evidence in
        several phases. Custom run-only tests receive just the corner
        argument and execute serially.
        """
        mode, limit, sample_counts = self._run_options(
            sampling, max_runs, screen, n_conditions, 3, sample_counts)
        if mode in ('explore', 'callable'):
            _sampling_rng(0 if seed is None else seed)
            members = self._sweep_members(corner, n_workers, exploration=True)
            admission = self._admit_runs(members, 1, mode, limit, screen, n_conditions, 1, seed, sample_counts)
            with self._measurement_call([point]):
                return self._explore([point], corner, members, admission, sampling, single=True)[0]
        if type(seed) is not int or seed != 0:
            raise ValueError('Optimizer: evaluate seed requires explore or callable sampling.')
        if self._suite is not None:
            point = deepcopy(point)
            members = self._suite_preflight(corner, n_workers)
            admission = self._admit_runs(members, 1, mode, limit, screen)
            with self._measurement_call([point]):
                return self._evaluate_suite(point, corner, members, self._begin_mc_invocation([point]),
                                            admission=admission)
        collection, resolved = self._preflight(n_workers)
        if corner is _UNSET:
            corner = None if collection else 'tt'
        admission = self._admit_runs([(None, self.test, collection, corner, resolved)],
                                     1, mode, limit, screen)
        if collection:
            point = deepcopy(point)
        invocation = self._begin_mc_invocation([point]) if collection else None
        with self._measurement_call([point]):
            return self._evaluate_point(point, corner, collection, resolved, invocation, admission=admission)

    def _evaluate_point(self, point, corner, collection, resolved, invocation=None, index=0, *, admission=None):
        if corner is _UNSET:
            corner = None if collection else 'tt'
        record = self._new_record(point, corner)
        target = result = failure = certificate = reason = None
        scheduling = self._scheduling([], [], record, admission) if collection else None
        if self._apply_point(record, point):
            self._require_no_mc_drift(invocation)
            if collection:
                target = self._collection_target()
                scheduling = self._scheduling(
                    [(None, self.test, collection, corner, resolved)], [target], record, admission)
                certificate = self._mc_candidate_allocation(invocation, index, [(None, target)])
            self._remember_mc_launch(target, invocation)
            order = scheduling['orders'][0] if scheduling is not None else None
            if not collection and admission is not None:
                admitted = admission['tests'][0]
                self._check_scalar_admission(self.test, corner, admitted)
                keys = admitted['run_keys']
                order = dict(canonical=keys, ordered=keys, kind='scalar', reserve=0,
                             owner_path=admitted['owner_path'], report_key=admitted['report_key'])
            result, failure = self._run_member(record, self.test, collection, resolved,
                                               target=target, order=order,
                                               validate=admission is not None)
            reason = self._mc_drift(invocation, record['applied_params'])
        if record['status'] == 'parameter_error' and self._measurement_connection is not None:
            with self._measurement_scope(record, self.test):
                pass
        if collection:
            alpha = certificate['tails'][0]['alpha'] if certificate is not None else None
            self._record_collection(record, target, result, failure, alpha=alpha)
            record['objectives'] = self._reduce_objectives(record)
            self._store_scheduling(record, scheduling)
        self._history.append(record)
        self._finish_mc_candidate(record, invocation, certificate, reason)
        return record

    def _new_record(self, point, corner):
        return {
            'id': len(self._history), 'params': dict(point), 'applied_params': None,
            'corner': corner, 'status': None, 'metrics': None, 'feasible': None,
            'error': None, 'error_type': None, 'timestamp': time.time(),
            'constraints': self._effective_constraints(),
        }
    def _apply_point(self, record, point):
        try:
            self.space.apply(point)
            record['applied_params'] = self._applied_params()
        except (KeyError, ValueError) as exc:
            record.update(status='parameter_error', error=str(exc),
                          error_type=type(exc).__name__)
            return False
        return True

    def _run_member(self, record, test, collection, resolved, *, label=None, target=None,
                    order=None, validate=False, alias=None):
        corner = record['corner']
        if validate and (not self._native_run(test) or order['owner_path'] != test.owner_path
                         or order['report_key'] != test.report_key):
            raise SimulationConfigurationError(
                'Optimizer: test execution or placement changed after admission. '
                'Start a new invocation with the current declarations.')
        try:
            if order is not None:
                order['validate'] = validate
            scope = (_optimizer_run_order(authored_test(test), test.owner_path, order)
                     if order is not None else nullcontext())
            with scope, self._measurement_scope(record, test, alias):
                if collection or label is not None:
                    result = test.run(corner=corner, n_workers=resolved,
                                      run_label=label or f"point_{record['id']}")
                else:
                    result = test.run(corner=corner)
            if collection:
                expects_mc = target is not None and 'settings' in target
                if (not isinstance(result, CornerResults)
                        or isinstance(result, MonteCarloResults) != expects_mc):
                    expected = 'MonteCarloResults' if expects_mc else 'deterministic CornerResults'
                    raise NotSupportedError(f"Optimizer expected {expected}")
            else:
                if isinstance(result, MonteCarloResults):
                    raise NotSupportedError('Optimizer custom run overrides must return one scalar report')
                metrics = result.metrics if isinstance(result, SpecReport) else result['metrics']
        except Exception as exc:
            if self._measurement_connection is not None and isinstance(exc, DatabaseError):
                raise
            if order is not None and order.get('invalid') is exc:
                raise
            self._record_run_error(record, exc)
            return None, exc
        if not collection:
            self._record_from_metrics(record, metrics)
        return result, None

    def _require_suite_test(self, alias, test):
        if isinstance(test, SelectedTestbench):
            test._entry()
        if not self._native_run(test):
            raise TypeError(
                f"Test {alias!r} must use native ModuleTestbench.run; "
                "use the single-test form for custom run methods.")

    def _suite_preflight(self, corner, n_workers):
        members = []
        for alias, test in self._suite.items():
            self._require_suite_test(alias, test)
            collection, budget = self._test_preflight(test, n_workers, alias=alias)
            request = (None if collection else 'tt') if corner is _UNSET else corner
            members.append((alias, test, collection, request, budget))
        return members

    def _suite_target(self, members):
        targets = []
        for alias, test, collection, request, _ in members:
            if collection:
                target = self._collection_target(test)
                kind = 'monte_carlo' if target and 'settings' in target else 'deterministic'
            else:
                kind = 'scalar'
                target = dict(
                    report_key=test.report_key, owner_path=test.owner_path, request=request,
                    corner=test._default_corner() if request is None else request,
                )
            targets.append(dict(test=alias, kind=kind, target=target))
        return targets

    @staticmethod
    def _recorded_suite_request(target):
        # An outer None can be explicit or omitted. A scalar target records
        # the actual request, which is None or 'tt' respectively.
        return next((item['target']['request'] for item in target if item['kind'] == 'scalar'),
                    _UNSET)

    def _evaluate_suite(self, point, corner, members, invocation=None, index=0, *, admission=None):
        record = self._new_record(point, None if corner is _UNSET else corner)
        targets = []
        results = []
        scheduling = self._scheduling([], [], record, admission)
        certificate = reason = None
        if self._apply_point(record, point):
            self._require_no_mc_drift(invocation)
            _check_process_sources((), tests=[(alias, test, request)
                                              for alias, test, _, request, _ in members])
            targets = self._suite_target(members)
            scheduling = self._scheduling(members, [entry['target'] for entry in targets], record, admission)
            certificate = self._mc_candidate_allocation(
                invocation, index, [(entry['test'], entry['target']) for entry in targets])
            for ordinal, (alias, test, collection, request, budget) in enumerate(members):
                member = dict(
                    record, corner=request,
                    constraints=[limit for limit in record['constraints'] if limit['test'] == alias])
                target = targets[ordinal]['target']
                if reason is not None:
                    member.update(status='missing', error=reason, error_type='MonteCarloError')
                    if collection:
                        self._record_collection(member, target, None, None,
                                                missing_reason='suite_interrupted')
                    else:
                        member['corner'] = target['corner']
                        self._record_scalar_member(member, None, missing_reason='suite_interrupted')
                    results.append((alias, member))
                    continue
                self._remember_mc_launch(target, invocation)
                result, failure = self._run_member(
                    member, test, collection, budget, label=f"point_{record['id']}_test_{ordinal}",
                    target=target, order=scheduling['orders'][ordinal], alias=alias,
                    validate=admission is not None)
                if collection:
                    alpha = certificate['tails'][0]['alpha'] if certificate is not None else None
                    self._record_collection(member, target, result, failure, alpha=alpha)
                else:
                    self._record_scalar_member(member, result)
                results.append((alias, member))
                reason = self._mc_drift(invocation, record['applied_params'])

        if record['status'] == 'parameter_error' and self._measurement_connection is not None:
            for alias, test, _, request, _ in members:
                with self._measurement_scope(dict(record, corner=request), test, alias):
                    pass
        self._record_suite(record, members, targets, results, certificate)
        record['objectives'] = self._reduce_objectives(record)
        self._store_scheduling(record, scheduling)
        self._history.append(record)
        self._finish_mc_candidate(record, invocation, certificate, reason)
        return record

    def _record_suite(self, record, members, targets, results, certificate):
        rows = [dict(row, test=alias) for alias, member in results
                for row in member['conditions']]
        coverage = {alias: member['coverage'] for alias, member in results}
        counts = {}
        for field in ('planned', 'executed', 'failed', 'skipped'):
            values = [entry[field] for entry in coverage.values()]
            counts[field] = (None if None in values or (not values and field in ('planned', 'skipped'))
                             else sum(values))
        missing = [dict(item, test=alias) for alias, entry in coverage.items()
                   for item in entry['missing']]
        unexpected = [dict(test=alias, key=key) for alias, entry in coverage.items()
                      for key in entry['unexpected_keys']]
        verified = [
            dict(test=alias, status=member['status'], error=member['error'],
                 error_type=member['error_type'], complete=member['verification']['complete'])
            for alias, member in results
        ]
        complete = len(results) == len(members) and all(entry['complete'] for entry in coverage.values())
        record.update(
            conditions=rows,
            coverage=dict(**counts, complete=complete, missing=missing,
                          unexpected_keys=unexpected, tests=coverage),
            verification=dict(kind='suite', target=targets, tests=verified,
                              complete=len(results) == len(members) and all(entry['complete'] for entry in verified)),
        )
        mc_evidence = [dict(entry, test=alias) for alias, member in results
                       for entry in member['verification'].get('monte_carlo', ())]
        if mc_evidence or certificate is not None:
            record['verification'].update(monte_carlo=mc_evidence, confidence=None)
        if results:
            global_limits = [limit for limit in record['constraints'] if limit['test'] is None]
            hard_pass = self._check_feasible({}, record['applied_params'], global_limits)
            passed = hard_pass and all(member['feasible'] is not False for _, member in results)
            unsuccessful = next((entry for entry in verified if entry['status'] not in ('success', 'missing')), None)
            if unsuccessful is not None:
                record.update(status=unsuccessful['status'], error_type=unsuccessful['error_type'],
                              error=f"Test {unsuccessful['test']!r}: {unsuccessful['error']}")
                if mc_evidence and not passed:
                    record['feasible'] = False
            else:
                accepted = complete and all(member['feasible'] is True for _, member in results)
                record.update(status='success', feasible=(True if accepted else None) if passed else False)

    def _record_scalar_member(self, record, result, *, missing_reason=None):
        conditions = getattr(result, 'operating_conditions', None)
        row = dict(
            key=None, corner=getattr(result, 'corner', record['corner']),
            temperature=getattr(conditions, 'temperature_c', None),
            supply=getattr(conditions, 'supply_voltage_v', None),
            supply_source=getattr(conditions, 'supply_source', None), variables=[],
            checks=[], rawfile_path=None,
        )
        row.update({field: deepcopy(record[field]) for field in
                    ('metrics', 'feasible', 'status', 'error', 'error_type')})
        if isinstance(result, SpecReport):
            self._detach_report(row, result)
        missing = [dict(key=None, reason=missing_reason)] if missing_reason else []
        record.update(
            conditions=[row],
            coverage=dict(planned=1, executed=int(not missing),
                          failed=int(result is None and not missing), skipped=len(missing),
                          complete=not missing, missing=missing, unexpected_keys=[]),
            verification=dict(complete=record['status'] == 'success'),
        )

    # ------------------------------------------------------------------
    # Batch sweep
    # ------------------------------------------------------------------

    def sweep(
        self,
        n: int,
        method: str = 'lhs',
        corner: str = _UNSET,
        max_failures: Optional[int] = None,
        n_workers: Optional[Any] = None,
        *,
        seed: Optional[int] = 0,
        sampling='full',
        max_runs=None,
        screen=None,
        n_conditions=None,
        keep=3,
        sample_counts=None,
    ) -> List[Dict]:
        """Evaluate *n* jointly sampled design points.

        Continues through failures by default.  Set *max_failures* to
        abort early if too many cumulative problems occur — useful when
        a bad region of parameter space causes systematic ngspice crashes.

        Parameters
        ----------
        n : int
            Number of design points (for ``method='grid'`` this is
            requested points per variable — see :meth:`VariableSpace.sample`).
            Grid size is the product of actual group and ungrouped column counts. Shortened
            linear numeric grids emit UserWarning at this call's caller;
            standard filters apply before evaluation, with no report persistence.
        method : str
            Sampling method passed to :meth:`VariableSpace.sample`.
        seed : int or None
            Sampling seed passed to the space (default 0). None uses fresh
            OS entropy; booleans and non-integers raise TypeError.
        corner : str or None
            Omission uses the full declared plan or the scalar default 'tt'.
            Explicit None follows the test's default.
        max_failures : int, optional
            Stop the sweep early when the failure count reaches this limit.
            Exploration counts execution, parameter and metric errors once
            per candidate. ``None`` lets the sweep continue through failures.
            Full and worst-first collection
            sweeps stop between candidates. Scalar points are dispatched to the executor in chunks of ``n_workers`` points
            (1 when serial), so this can still stop before every point in
            *n* has been prepared and simulated — but a chunk already
            dispatched to the pool runs to completion before the count is
            checked: with real parallelism, some compute
            beyond the returned records may still have happened.
        n_workers : None, int or 'all', optional
            Requested worker count for ``test``, resolved through
            ``silk.simulation.executor.resolve_n_workers`` (``None``/
            ``1`` -> serial in-process, an int -> that many workers capped
            at the CPU count, ``'all'`` -> every CPU; behavioral is always
            forced to 1). Only ``ModuleTestbench`` test
            objects support ``n_workers > 1`` — a custom test (one whose
            ``run()`` alone silk drives) always runs serially, and
            requesting more than one worker for it raises ``TypeError``.
            Each worker is a full extra OS process with its own parsed PDK
            — size ``n_workers`` for memory, not just CPU count.

            Full and worst-first sweeps of a single scalar test can distribute
            candidates to workers and adopt results in submission order.
            Collection and suite sweeps, exploration, and callable sampling
            run one candidate and one test at a time, with workers serving
            the active test's conditions. Native suite runs use
            ``point_<id>_test_<ordinal>``, with a zero-based test ordinal.

        sampling : str or callable
            Full runs in declaration order. Worst-first uses earlier
            compatible observations. Explore and callable sampling run
            initial conditions and then complete selected candidates.
        max_runs : int or None
            Maximum reserved physical run attempts, including retries.
        screen : list or tuple or None
            Condition keys to run first, qualified by alias for suites.
        n_conditions : int or None
            Initial condition cap per test in exploration.
        keep : int
            Maximum number of candidates selected for completion.
        sample_counts : list or tuple of int or None
            Strictly increasing positive Monte Carlo sample counts for
            exploration or callable sampling. The final count must equal
            each Monte Carlo test's declared count. None samples whole
            conditions.

        Returns
        -------
        list of dict
            The records added to :attr:`history`. Full and worst-first can
            return fewer records after an early stop. Exploration retains all
            admitted candidates with explicit status and coverage.
        """
        mode, limit, sample_counts = self._run_options(
            sampling, max_runs, screen, n_conditions, keep, sample_counts)
        members = None
        if mode == 'full' and limit is None:
            members = self._sweep_members(corner, n_workers)
        else:
            resolve_n_workers(n_workers)
        if getattr(self.space.sample, '__func__', None) is VariableSpace.sample:
            points = self.space._sample(n, method=method, seed=seed)
        else:
            # Preserve custom public samplers; the built-in private entry
            # only carries warning depth for the standard implementation.
            points = list(self.space.sample(n, method=method, seed=seed))

        if members is None:
            # A custom sampler can change declarations. Count the request as
            # it stands after sampling, before any candidate is applied.
            members = self._sweep_members(corner, n_workers, exploration=mode in ('explore', 'callable'))
        admission = self._admit_runs(members, len(points), mode, limit,
                                     screen, n_conditions, keep, seed, sample_counts)
        if not points and (admission is not None or self._measurement_path is not None):
            return []
        with self._measurement_call(points):
            if mode in ('explore', 'callable'):
                return self._explore(points, corner, members, admission, sampling, max_failures)
            suite = members if self._suite is not None else None
            collection, resolved = False, None
            if suite is None:
                _, _, collection, corner, resolved = members[0]
            if suite is not None or collection or not isinstance(self.test, ModuleTestbench) or not self._uses_native_run():
                records: List[Dict] = []
                failures = 0
                invocation = None
                if suite is not None or collection:
                    points = [deepcopy(point) for point in points]
                    invocation = self._begin_mc_invocation(points)
                for index, pt in enumerate(points):
                    if suite is not None:
                        rec = self._evaluate_suite(pt, corner, suite, invocation, index, admission=admission)
                    elif collection or admission is not None or self._measurement_connection is not None:
                        rec = self._evaluate_point(
                            pt, corner, collection, resolved, invocation, index, admission=admission)
                    else:
                        rec = self.evaluate(pt, corner=corner)
                    records.append(rec)
                    if rec['status'] != 'success':
                        failures += 1
                        if max_failures is not None and failures >= max_failures:
                            break
                return records

            chunk = max(resolved, 1)
            records: List[Dict] = []
            failures = 0
            for start in range(0, len(points), chunk):
                batch = self._evaluate_points(points[start:start + chunk], corner, resolved,
                                              **({'admission': admission} if admission is not None else {}))
                for rec in batch:
                    records.append(rec)
                    self._history.append(rec)
                    if rec['status'] != 'success':
                        failures += 1
                        if max_failures is not None and failures >= max_failures:
                            return records
            return records

    @staticmethod
    def _expand_conditions(order, conditions):
        canonical = order['canonical']
        if order['kind'] != 'monte_carlo':
            return list(conditions)
        groups = {}
        for key in canonical:
            groups.setdefault(key[0], []).append(key)
        return [key for condition in conditions for key in groups[condition]]

    def _exploration_contract(self, members, *, freeze_mc_settings=False):
        from silk.circuit._behavioral_identity import _dump, _value_key

        guards = list(self.space._vars.values())
        declarations = []
        for alias, test, _, _, _ in members:
            guards.append(test)
            project = self._mc_projection(test, guards)
            metrics = []
            for entry in test._metrics:
                guards.extend(entry[key] for key in ('fn', 'extractor', 'expression')
                              if key in entry)
                metrics.append(project({key: value for key, value in entry.items()
                                        if key not in ('fn', 'extractor')}))
            specs = [(entry['name'], entry['metric'], entry['op'], project(entry['target']),
                      getattr(entry.get('spec'), 'key', None)) for entry in test._specs]
            _, monte_carlo = test._run_declarations()
            law = None
            if monte_carlo is not None:
                law, law_guards = self._mc_law(test)
                guards.extend(law_guards)
            settings = asdict(monte_carlo) if freeze_mc_settings and monte_carlo is not None else None
            declarations.append((alias, test._effective_simulator(), metrics, specs, law, settings))
        projection = (declarations, self._effective_constraints(), self._objectives,
                      self._objective_sources, self._constraint_sources)
        return _dump(_value_key(projection)), tuple(guards)

    @staticmethod
    def _strategy_snapshot(value):
        if isinstance(value, Mapping):
            return {Optimizer._strategy_snapshot(key): Optimizer._strategy_snapshot(item)
                    for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            items = [Optimizer._strategy_snapshot(item) for item in value]
            return tuple(items) if isinstance(value, tuple) else items
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                return np.array(Optimizer._strategy_snapshot(value.tolist()), dtype=object)
            return value.copy()
        if isinstance(value, Decimal):
            return Decimal(value)
        if isinstance(value, (str, bytes, Real, complex, np.number, np.bool_, type(None))):
            return deepcopy(value)
        return None

    def _provisional_values(self, record):
        if 'coverage' not in record:
            return [self._value(name, self._objective_sources[name], record['metrics'],
                                record['applied_params'] or {})
                    if record['metrics'] is not None or self._objective_sources[name] == 'variable'
                    else None for name in self._objectives]
        verification = record['verification']
        evidence = []
        for item in verification.get('monte_carlo', ()):
            evidence.append(dict(item, points=[point for point in item['points'] if not point['missing']]))
        observed = dict(record, conditions=[row for row in record['conditions']
                                            if row['status'] != 'missing'],
                        verification=dict(verification, monte_carlo=evidence))
        return [objective['value'] for objective in self._reduce_objectives(observed)]

    def _promote(self, states, keep):
        ranked, fallback = [], []
        for state in states:
            record = state['record']
            if record['status'] not in ('success', 'screened') or record['feasible'] is False:
                continue
            if (state['observed_feasible'] is not True
                    or any(self._unavailable(value) for value in state['values'])):
                fallback.append(state)
            else:
                ranked.append(state)
        chosen = []
        while ranked and len(chosen) < keep:
            front = [state for state in ranked if not any(
                self._dominates(other['values'], state['values']) for other in ranked)]
            front.sort(key=lambda state: self._weighted_score(state['values']))
            chosen.extend(front[:keep - len(chosen)])
            ids = {state['record']['id'] for state in front}
            ranked = [state for state in ranked if state['record']['id'] not in ids]
        return chosen + fallback[:max(0, keep - len(chosen))]

    def _prefix_evidence(self, member, target, looks, alpha):
        groups = {}
        for row in member['conditions']:
            if row['planned']:
                groups.setdefault(row['point'], []).append(row)
        rows, points = [], []
        for group in groups.values():
            observed = next((i for i, row in enumerate(group) if row['status'] == 'missing'),
                            len(group))
            taken = next((n for n in reversed(looks) if n <= observed), 0)
            if not taken:
                continue
            prefix = group[:taken]
            evidence, _, _, _ = self._mc_point_evidence(
                prefix, member['constraints'], target, alpha=alpha)
            rows.extend(prefix)
            points.extend(dict(point, look_count=taken,
                               successful_runs=sum(row['status'] == 'success' for row in prefix),
                               failed_runs=sum(row['status'] != 'success' for row in prefix))
                          for point in evidence)
        return rows, points

    @staticmethod
    def _observe_look(state, index, looks, survivors, cap, stop_reason=None):
        record = state['record']
        escalation = state['escalation']
        promoted = record['id'] in survivors
        complete = record['coverage']['complete']
        failed = record['status'] not in ('success', 'screened') or record['feasible'] is False
        reason = ('requested_plan_complete' if complete else
                  stop_reason or ('promoted' if promoted else
                                  'observed_failure' if failed else 'heuristic_screened'))
        if reason == 'heuristic_screened':
            escalation['eliminated'] = True
        prefixes = state.get('prefixes', [])
        coverage = record['coverage']
        rows = [row for row in record['conditions'] if row['status'] != 'missing']
        observed = [(row.get('test'), row['key']) for row in rows]
        selected = {state['scheduling']['orders'][i]['test']: points
                    for i, points in state['selected'].items()}
        missing = [row for row in record['conditions'] if row['status'] == 'missing'
                   and row.get('sample_index') is not None
                   and row['sample_index'] < looks[index]
                   and row['point'] in selected.get(row.get('test'), ())]
        escalation['reached_look'] = index
        escalation['observations'].append(dict(
            look_index=index, look_count=looks[index], survivor_ids=survivors, active_cap=cap,
            reason=reason, provisional_values=state['values'], points=prefixes,
            observed_keys=observed,
            condition_keys=[(item['test'], point['key'])
                            for item in prefixes for point in item['points']],
            successful_runs=(None if coverage['executed'] is None else
                             sum(row['status'] == 'success' for row in rows)),
            failed_runs=(None if coverage['failed'] is None else
                         sum(row['status'] in ('failed', 'metric_error') for row in rows)),
            missing_runs=len(missing),
            full_target_missing_runs=len(coverage['missing']),
            alpha=(state['certificate']['tails'][0]['alpha'] if state['certificate'] else None)))
        record['scheduling']['escalation'] = deepcopy(escalation)

    def _refresh_exploration(self, state, members, admission, *, reason):
        record = state['record']
        suite = self._suite is not None
        certificate = state['certificate']
        targets = state['targets']
        scheduling = state['scheduling']
        looks = admission['exploration'].get('sample_counts')
        if looks:
            scheduling['escalation'] = state['escalation']
        if not suite and not members[0][2]:
            if not state['attempted'] and record['status'] != 'parameter_error':
                record.update(status='screened', error=state['selection'].get('prelaunch_error', reason))
            state['values'] = self._provisional_values(record)
            state['observed_feasible'] = record['feasible']
            return

        if targets is not None:
            results = []
            prefix_rows, prefixes = [], []
            alpha = certificate['tails'][0]['alpha'] if certificate is not None else None
            for index, (alias, _, collection, request, _) in enumerate(members):
                target = targets[index]['target']
                result, failure, dispatch = state['results'].get(index, (None, None, None))
                limits = record['constraints'] if not suite else [
                    limit for limit in record['constraints'] if limit['test'] == alias]
                member = dict(record, corner=request, constraints=limits, status=None,
                              metrics=None, feasible=None, error=None, error_type=None)
                if failure is not None:
                    self._record_run_error(member, failure)
                if collection:
                    keys = state['attempted'].get(index, ())
                    self._record_collection(member, target, result, failure, alpha=alpha,
                                            missing_reason=reason, observed_keys=keys,
                                            known_failures=state['known_failures'].get(index),
                                            extracted_rows=(state.setdefault('extracted', {}).setdefault(index, {})
                                                            if looks else None))
                    if looks and target is not None and 'samples' in target:
                        unknown = member['coverage']['executed'] is None
                        rows, points = self._prefix_evidence(
                            member, target, looks, alpha if not unknown
                            and not member['verification']['mismatches']
                            and not member['coverage']['unexpected_keys'] else None)
                        prefix_rows.extend(dict(row, test=alias) for row in rows)
                        prefixes.append(dict(test=alias, points=points))
                        if (member['status'] == 'metric_error'
                                and len(keys) < admission['tests'][index]['runs_per_candidate']
                                and not member['verification']['mismatches']
                                and not member['coverage']['unexpected_keys']):
                            member.update(status='success', error=None, error_type=None)
                        if reason in ('heuristic_screened', 'not_promoted', 'strategy_stopped'):
                            selected = state['selected'].get(index, ())
                            for missing in member['coverage']['missing']:
                                if missing['reason'] == reason:
                                    missing['reason'] = ('look_not_reached' if missing['key'][0] in selected
                                                         else 'condition_not_selected')
                        checks = member['verification']['monte_carlo'][0]
                        if (checks['override'] is None and checks['original_min_yield'] is None
                                and any(point['successes'] < point['trials'] for point in points)):
                            member['feasible'] = False
                    elif looks:
                        prefix_rows.extend(dict(row, test=alias) for row in member['conditions']
                                           if row['status'] != 'missing')
                    if not keys and member['status'] is None:
                        member['status'] = 'missing'
                    if any(row['feasible'] is False for row in member['conditions']):
                        member['feasible'] = False
                elif dispatch is None:
                    member.update(status='missing', corner=target['corner'])
                    self._record_scalar_member(member, None, missing_reason=reason)
                else:
                    self._record_scalar_member(dispatch, result)
                    member = dispatch
                    if looks:
                        prefix_rows.extend(dict(row, test=alias) for row in member['conditions'])
                results.append((alias, member))
            if suite:
                record.update(status=None, feasible=None, error=None, error_type=None)
                self._record_suite(record, members, targets, results, certificate)
            else:
                record.update(results[0][1])
            points = [point for item in record['verification'].get('monte_carlo', ())
                      for point in item['points'] if not point['missing']]
            observed_pass = (any(row['status'] == 'success' for row in record['conditions'])
                             and all(point['decision'] == 'pass' for point in points)
                             and record['status'] in ('success', 'screened'))
            state['observed_feasible'] = (False if record['feasible'] is False
                                          else True if observed_pass else None)
            if looks:
                state['prefixes'] = prefixes
                provisional = dict(record, conditions=prefix_rows, verification=dict(
                    record['verification'], monte_carlo=prefixes))
                state['values'] = [entry['value'] for entry in self._reduce_objectives(provisional)]
                if (state['observed_feasible'] is True and
                        any(point['decision'] != 'pass' for item in prefixes for point in item['points'])):
                    state['observed_feasible'] = None
            else:
                state['values'] = self._provisional_values(record)
            record['objectives'] = self._reduce_objectives(record)
            requested_done = all(
                len(state['attempted'].get(index, ())) == test['runs_per_candidate']
                for index, test in enumerate(admission['tests']))
            if not requested_done and record['status'] in (None, 'success', 'missing', 'screened'):
                record.update(status='screened', feasible=False if record['feasible'] is False else None)
        else:
            state['values'] = [None] * len(self._objectives)
            if record['status'] != 'parameter_error':
                record.update(status='screened', error=reason)
            for order in scheduling['orders']:
                order.update(ordered=[], submitted=[], rerun=[])
            member_coverage = {}
            for test in admission['tests']:
                missing = [dict(key=key, reason=reason) for key in test['run_keys']]
                member_coverage[test['test']] = dict(
                    planned=len(missing), executed=0, failed=0, skipped=len(missing),
                    complete=False, missing=missing, unexpected_keys=[])
            if suite:
                missing = [dict(item, test=alias) for alias, entry in member_coverage.items()
                           for item in entry['missing']]
                coverage = dict(planned=len(missing), executed=0, failed=0, skipped=len(missing),
                                complete=False, missing=missing, unexpected_keys=[], tests=member_coverage)
            else:
                coverage = member_coverage[None]
            record.update(conditions=[], coverage=coverage,
                          verification=dict(kind='suite' if suite else admission['tests'][0]['kind'],
                                            target=[], complete=False))
            record['objectives'] = self._reduce_objectives(record)

        if not record['coverage']['complete']:
            for objective in record['objectives']:
                objective.update(value=None, condition=None, reason='Incomplete condition coverage')
        selection = state['selection']
        values, feasible = state.get('provisional', (state['values'], state['observed_feasible']))
        selection.update(reason=reason, provisional_values=values, observed_feasible=feasible)
        scheduling['selection'] = selection
        self._store_scheduling(record, scheduling)
        if certificate is not None:
            record['verification']['confidence'] = certificate

    def _explore(self, points, corner, members, admission, strategy, max_failures=None, *, single=False):
        points = deepcopy(points)
        invocation = self._begin_mc_invocation(points)
        options = admission['exploration']
        looks = options.get('sample_counts')
        contract, bindings = self._exploration_contract(members, freeze_mc_settings=bool(looks))
        active_caps = options.get('active_caps')
        invocation['sample_counts'] = looks
        look_index = 0
        mode = admission['sampling']
        tests = admission['tests']
        caps = admission['_caps']
        keep = options['keep']
        seed = options['selection_seed']
        start = len(self._history)
        record_corner = (None if corner is _UNSET else corner) if self._suite is not None else members[0][3]
        states, pending, groups = [], {}, {}
        alias_index = {member[0]: index for index, member in enumerate(members)}
        for point in points:
            record = self._new_record(deepcopy(point), record_corner)
            record.update(status='screened', error='awaiting_exploration')
            self._history.append(record)
            selection = dict(seed=admission['_seed'], selection_seed=seed, screen=options['screen'],
                             n_conditions=options['condition_limit'], caps=caps, keep=admission['_keep'],
                             survivors=[], role='screened',
                             phases=dict(screen=[], explore=[], complete=[]), callback_batches=[])
            state = dict(record=record, point=point, applied=None, selection=selection,
                         targets=None, certificate=None, scheduling=self._scheduling([], [], record, admission), results={},
                         attempted={}, retained={}, known_failures={}, values=[],
                         observed_feasible=None, activated=False)
            if looks:
                state['escalation'] = dict(sample_counts=looks, active_caps=active_caps,
                                           final_cap=looks[-1], reached_look=None, observations=[])
                state['selected'] = {}
            states.append(state)
            for test in tests:
                alias = test['test']
                run_cost = 1 + bool(test['retry_reserve_per_candidate'])
                for key in test['run_keys']:
                    condition, sample = key if test['kind'] == 'monte_carlo' else (key, None)
                    work = (record['id'], alias, key)
                    group = (record['id'], alias, condition)
                    pending[work] = dict(work_key=work, point=point, condition_key=condition,
                                         sample_index=sample, run_cost=run_cost)
                    groups.setdefault(group, []).append(work)

        active = None
        contenders = states
        spent = 0
        progress = False
        in_strategy = False
        survivors = []
        failure_ids = set()

        def contract_check():
            self._require_no_mc_drift(invocation)
            current, guards = self._exploration_contract(members, freeze_mc_settings=bool(looks))
            if current != contract or not self._same_bindings(guards, bindings):
                error = MonteCarloError if looks else ValueError
                raise error('Optimizer sampling strategy: live declarations changed.')

        def completion_reserve(dispatched=()):
            costs = [0] * len(states)
            omitted = set(dispatched)
            eligible = {state['record']['id'] for state in contenders}
            for work, row in pending.items():
                if work not in omitted and work[0] in eligible:
                    costs[work[0] - start] += row['run_cost']
            return sum(sorted(costs, reverse=True)[:keep])

        def stopped():
            return bool(failure_ids) and max_failures is not None and len(failure_ids) >= max_failures

        def activate(state):
            nonlocal active, progress
            record = state['record']
            if state is active:
                return True
            if not state['activated']:
                if not self._apply_point(record, state['point']):
                    if self._measurement_connection is not None:
                        for alias, test, _, request, _ in members:
                            with self._measurement_scope(dict(record, corner=request), test, alias):
                                pass
                    progress = True
                    failure_ids.add(record['id'])
                    return False
                record.update(status=None, error=None)
                state['applied'] = deepcopy(record['applied_params'])
            else:
                self.space.apply(state['applied'])
                if self._applied_params() != state['applied']:
                    raise ValueError('Optimizer sampling strategy: could not restore applied parameters.')
            contract_check()
            targets = self._suite_target(members)
            _check_process_sources((), tests=[(alias, test, request)
                                              for alias, test, _, request, _ in members])
            scheduling = self._scheduling(members, [entry['target'] for entry in targets],
                                          record, admission)
            if state['activated']:
                if targets != state['targets']:
                    raise ValueError('Optimizer sampling strategy: the candidate target changed on restoration.')
            else:
                certificate = self._mc_candidate_allocation(
                    invocation, record['id'] - start,
                    [(entry['test'], entry['target']) for entry in targets])
                for order in scheduling['orders']:
                    order.update(ordered=[], submitted=[], rerun=[])
                state.update(activated=True, targets=targets, scheduling=scheduling,
                             certificate=certificate)
            active = state
            return True

        def dispatch(batch, phase, ordinal=None, *, screens=()):
            nonlocal spent, progress
            if not batch:
                return
            batch_cost = sum(pending[key]['run_cost'] for key in batch)
            reserve = completion_reserve(batch) if phase != 'complete' else 0
            if spent + batch_cost + reserve > admission['required_runs']:
                raise ValueError('Optimizer sampling strategy: batch exceeds the admitted run budget.')
            for (candidate, alias), items in groupby(batch, key=lambda work: work[:2]):
                if stopped():
                    return
                work = list(items)
                state = states[candidate - start]
                record = state['record']
                if record['status'] == 'parameter_error':
                    continue
                try:
                    if not activate(state):
                        continue
                except (CircuitError, TypeError, ValueError) as exc:
                    state['selection']['prelaunch_error'] = str(exc)
                    if self._suite is None and not members[0][2]:
                        record['error'] = str(exc)
                    raise
                index = alias_index[alias]
                _, test, collection, request, workers = members[index]
                target = state['targets'][index]['target']
                contract_check()
                if self._suite_target(members) != state['targets']:
                    raise ValueError('Optimizer sampling strategy: the active candidate target changed.')
                order = state['scheduling']['orders'][index]
                selected = [key[2] for key in work]
                retained = state['retained'].setdefault(
                    index, dict(planned={}, reports={}, errors={}, reruns=set()))
                attempted = state['attempted'].get(index, set())
                test_cost = tests[index]
                points_per_test = len(test_cost['condition_keys'])
                rows_per_point = test_cost['runs_per_candidate'] // points_per_test
                cap = points_per_test if phase == 'complete' else caps[alias]
                handoff = dict(order, ordered=selected, submitted=None, rerun=None, retained=retained,
                               attempted=frozenset(attempted), quota=cap - len(attempted) // rows_per_point)
                if looks and test_cost['kind'] == 'monte_carlo':
                    chosen = state['selected'].setdefault(index, set())
                    handoff.update(sample_counts=looks, look_index=look_index,
                                   completion=phase == 'complete', selected_points=frozenset(chosen),
                                   quota=cap)
                    chosen.update(key[0] for key in selected)
                member = dict(record, corner=request, status=None, metrics=None, feasible=None,
                              error=None, error_type=None)
                if self._suite is not None:
                    member['constraints'] = [limit for limit in record['constraints']
                                             if limit['test'] == alias]
                label = f"point_{candidate}" if self._suite is None else f"point_{candidate}_test_{index}"
                if self._applied_params() != state['applied']:
                    raise ValueError('Optimizer sampling strategy: active design values changed.')
                launch_target = None
                if target is not None and 'samples' in target:
                    selected_keys = set(selected)
                    launch_target = {'samples': [sample for sample in target['samples']
                                                 if sample['key'] in selected_keys]}
                if looks and phase != 'complete':
                    state['entered_look'] = look_index
                self._remember_mc_launch(launch_target, invocation)
                try:
                    result, failure = self._run_member(
                        member, test, collection, workers, label=label if collection or self._suite else None,
                        target=target, order=handoff, validate=True, alias=alias)
                except (KeyboardInterrupt, SystemExit) as exc:
                    if looks:
                        progress = True
                        earlier, _, _ = state['results'].get(index, (None, None, None))
                        unknown = SimulationError(f'Execution interrupted by {type(exc).__name__}')
                        state['results'][index] = (earlier, unknown, member)
                        state['attempted'].setdefault(index, set()).update(selected)
                        order['ordered'].extend(selected)
                        order.update(submitted=None, rerun=None)
                    raise
                progress = True
                pending_conditions = {key: pending[key]['condition_key'] for key in work}
                spent += sum(pending.pop(key)['run_cost'] for key in work)
                state['attempted'].setdefault(index, set()).update(selected)
                order['ordered'].extend(selected)
                for field in ('submitted', 'rerun'):
                    order[field] = (None if order[field] is None or handoff[field] is None
                                    else order[field] + handoff[field])
                for key in work:
                    phase_key = 'screen' if pending_conditions[key] in screens else phase
                    state['selection']['phases'][phase_key].append(key)
                if ordinal is not None:
                    state['selection']['callback_batches'].append(dict(ordinal=ordinal, work_keys=work))
                known = (getattr(failure, 'failed', None) if result is None
                         else getattr(result, 'failed', None))
                if known:
                    state['known_failures'].setdefault(index, {}).update(known)
                last_result, last_failure, _ = state['results'].get(index, (None, None, None))
                if (looks and result is None and known
                        and test_cost['kind'] == 'monte_carlo'
                        and any(key in pending for condition in test_cost['condition_keys']
                                for key in groups[candidate, alias, condition])):
                    # A typed failed batch is evidence, even without a usable report.
                    failure = None
                if result is None and (failure is not None or looks):
                    result = last_result
                if last_failure is not None and getattr(last_failure, 'failed', None) is None:
                    failure = last_failure
                state['results'][index] = (result, failure, member)
                if not collection and self._suite is None:
                    record.update(member)
                self._refresh_exploration(state, members, admission,
                                          reason='condition_not_selected')
                if record['status'] not in ('success', 'screened'):
                    failure_ids.add(candidate)
                reason = self._mc_drift(invocation, record['applied_params'])
                if reason:
                    self._invalidate_confidence(invocation, reason)
                    if state['certificate'] is not None:
                        state['certificate']['invalidated'] = reason
                    raise MonteCarloError(reason)
                if looks:
                    contract_check()
                    if (self._applied_params() != state['applied']
                            or self._suite_target(members) != state['targets']):
                        reason = 'Optimizer: active design values or targets changed during the fixed look.'
                        self._invalidate_confidence(invocation, reason)
                        raise MonteCarloError(reason)

        def ordered_work(state, index, conditions):
            candidate = state['record']['id']
            alias = members[index][0]
            return [work for condition in conditions
                    for work in current_group(groups[candidate, alias, condition])]

        completing = False

        def current_group(work):
            return [key for key in work if key in pending and (
                not looks or completing or (
                    pending[key]['sample_index'] is None and look_index == 0
                    or pending[key]['sample_index'] is not None
                    and pending[key]['sample_index'] < looks[look_index]))]

        strategy_stopped = False
        ordinal = 0

        def run_strategy():
            nonlocal ordinal, strategy_stopped, in_strategy
            while mode == 'callable' and not stopped():
                offered = {}
                quotas = {}
                active_ids = {state['record']['id'] for state in contenders}
                for group, work in groups.items():
                    candidate, alias, condition = group
                    if candidate not in active_ids:
                        continue
                    state = states[candidate - start]
                    index = alias_index[alias]
                    samples = len(work)
                    used = len(state['attempted'].get(index, ())) // samples
                    quotas[candidate, alias] = caps[alias] - used
                    if looks and tests[index]['kind'] == 'monte_carlo':
                        selected = state['selected'].get(index, ())
                        if look_index and condition not in selected:
                            continue
                        quotas[candidate, alias] = (len(selected) if look_index else
                                                    caps[alias] - len(selected))
                    status = state['record']['status']
                    available = status in (None, 'success', 'screened') if looks else status != 'parameter_error'
                    if quotas[candidate, alias] > 0 and available:
                        for key in current_group(work):
                            offered[self._work_identity(key)] = key
                if not offered:
                    break
                in_strategy = True
                before_params = self._applied_params()
                before_targets = self._suite_target(members)
                before_evidence = [(getattr(test, 'report', None), dict(test._sweep_generations))
                                   for _, test, _, _, _ in members]
                contract_check()
                limit = admission['max_runs']
                arguments = dict(max_runs=limit, required_runs=admission['required_runs'],
                                 reserved_dispatched_runs=spent,
                                 remaining_runs=None if limit is None else limit - spent,
                                 completion_reserve=completion_reserve(), keep=keep, phase='explore')
                if looks:
                    arguments.update(sample_counts=looks, look_index=look_index,
                                     look_count=looks[look_index],
                                     active_candidate_ids=tuple(sorted(active_ids)))
                for state in contenders:
                    self._refresh_exploration(state, members, admission,
                                              reason='condition_not_selected')
                callback_seed = int(np.random.SeedSequence(
                    seed, spawn_key=(2, ordinal)).generate_state(1, dtype=np.uint64)[0])
                saved_records = tuple(self._history)
                history_snapshot = self._strategy_snapshot(saved_records)
                saved_contents = pickle.dumps(history_snapshot)
                try:
                    returned = strategy(deepcopy(list(history_snapshot)),
                                        self._strategy_snapshot([pending[key] for key in offered.values()]),
                                        budget=arguments, seed=callback_seed)
                except BaseException:
                    drift = self._mc_drift(invocation)
                    if drift is not None:
                        self._invalidate_confidence(invocation, drift)
                    raise
                finally:
                    history_changed = (
                        not self._same_bindings(saved_records, self._history)
                        or pickle.dumps(self._strategy_snapshot(saved_records)) != saved_contents)
                    if history_changed:
                        self._history[:] = saved_records
                        for record, original in zip(saved_records, history_snapshot):
                            record.clear()
                            record.update(original)
                contract_check()
                if history_changed:
                    raise ValueError('Optimizer sampling strategy: live history changed.')
                try:
                    current_targets = self._suite_target(members)
                except (CircuitError, TypeError, ValueError) as exc:
                    raise ValueError('Optimizer sampling strategy: live targets became invalid.') from exc
                if before_params != self._applied_params() or before_targets != current_targets:
                    raise ValueError('Optimizer sampling strategy: live parameters or targets changed.')
                if any(getattr(test, 'report', None) is not report
                       or test._sweep_generations != generations
                       for (_, test, _, _, _), (report, generations) in zip(members, before_evidence)):
                    raise ValueError('Optimizer sampling strategy: live execution changed.')
                if returned is not None and not isinstance(returned, (list, tuple)):
                    if iscoroutine(returned):
                        returned.close()
                    raise TypeError('Optimizer sampling strategy: return None or a list or tuple of work keys.')
                if not returned:
                    strategy_stopped = True
                    break
                try:
                    batch = [offered[self._work_identity(key)] for key in returned]
                except (TypeError, KeyError):
                    raise ValueError('Optimizer sampling strategy: return only offered work keys.') from None
                if len(set(batch)) != len(batch):
                    raise ValueError('Optimizer sampling strategy: duplicate work keys.')
                for group, work in groupby(batch, key=lambda key: (*key[:2], pending[key]['condition_key'])):
                    if list(work) != current_group(groups[group]):
                        raise ValueError('Optimizer sampling strategy: return whole condition groups in sample order.')
                    owner = group[:2]
                    quotas[owner] -= 1
                    if quotas[owner] < 0:
                        raise ValueError('Optimizer sampling strategy: batch exceeds a condition quota.')
                in_strategy = False
                dispatch(batch, 'explore', ordinal)
                ordinal += 1

        try:
            for look_index in range(len(looks) if looks else 1):
                for state in contenders:
                    if looks and state['record']['status'] not in (None, 'success', 'screened'):
                        continue
                    for index, test in enumerate(tests):
                        alias = test['test']
                        screens = admission['_screen'][alias]
                        if mode == 'explore':
                            initial = options['initial_keys'][alias]
                            dispatch(ordered_work(state, index, initial), 'explore', screens=screens)
                        else:
                            dispatch(ordered_work(state, index, screens), 'screen')
                run_strategy()
                if stopped():
                    break
                for state in contenders:
                    self._refresh_exploration(state, members, admission,
                                              reason='condition_not_selected')
                    state['provisional'] = (state['values'], state['observed_feasible'])
                final_look = not looks or look_index == len(looks) - 1
                cap = keep if final_look or strategy_stopped else active_caps[look_index + 1]
                if single:
                    chosen = [state for state in contenders
                              if not looks or state['record']['status'] in ('success', 'screened')]
                else:
                    chosen = self._promote(contenders, cap)
                if looks:
                    ids = [state['record']['id'] for state in chosen]
                    for state in contenders:
                        self._observe_look(state, look_index, looks, ids, cap,
                                           'strategy_stopped' if strategy_stopped else None)
                contenders = sorted(chosen, key=lambda state: state['record']['id'])
                if final_look or strategy_stopped:
                    survivors = chosen
                    break

            if not stopped():
                completing = True
                ids = {state['record']['id'] for state in survivors}
                for state in states:
                    if state['record']['id'] not in ids:
                        continue
                    for index, test in enumerate(tests):
                        dispatch(ordered_work(state, index, test['condition_keys']), 'complete')
        except BaseException:
            if not progress and not in_strategy:
                del self._history[start:]
            else:
                self._finalize_exploration(states, members, admission, invocation,
                                           survivors, 'strategy_interrupted')
            raise

        reason = 'max_failures' if stopped() else 'strategy_stopped' if strategy_stopped else 'not_promoted'
        self._finalize_exploration(states, members, admission, invocation, survivors, reason)
        return [state['record'] for state in states]

    def _finalize_exploration(self, states, members, admission, invocation, survivors, reason):
        ids = [state['record']['id'] for state in survivors]
        for state in states:
            record = state['record']
            requested_complete = all(len(state['attempted'].get(i, ())) == test['runs_per_candidate']
                                     for i, test in enumerate(admission['tests']))
            failed = record['status'] not in (None, 'success', 'screened') or record['feasible'] is False
            if requested_complete and record.get('coverage', {}).get('executed', 0) is not None:
                role = 'survivor' if state['selection']['phases']['complete'] else 'complete'
                missing_reason = 'corner_not_selected'
            elif reason in ('max_failures', 'strategy_interrupted'):
                role, missing_reason = 'interrupted', reason
            else:
                role, missing_reason = ('rejected' if failed else 'screened'), reason
            if 'escalation' in state:
                if role == 'screened' and state['escalation'].get('eliminated'):
                    missing_reason = 'heuristic_screened'
                state['escalation'].update(role=role, reason=missing_reason)
            state['selection'].update(role=role, survivors=ids)
            self._refresh_exploration(state, members, admission, reason=missing_reason)
            if 'escalation' in state:
                escalation = state['escalation']
                entered = state.get('entered_look')
                if (reason in ('max_failures', 'strategy_interrupted') and entered is not None
                        and entered != escalation['reached_look']):
                    self._observe_look(state, entered, escalation['sample_counts'], [],
                                       escalation['active_caps'][entered], reason)
            if 'scheduling' in record:
                if role == 'complete':
                    record['scheduling']['selection']['reason'] = 'requested_plan_complete'
                if role == 'survivor':
                    record['scheduling']['selection']['reason'] = 'promoted'
                if role == 'rejected':
                    rejection = ('observed_failure' if record['feasible'] is False else 'execution_error')
                    record['scheduling']['selection']['reason'] = rejection
            certificate = state['certificate']
            if certificate is not None and invocation['allocation'].get('invalidated'):
                certificate['invalidated'] = invocation['allocation']['invalidated']
                if record['feasible'] is True:
                    record['feasible'] = None
            self._finish_mc_candidate(record, invocation, certificate, None)
            if 'escalation' in state:
                record['scheduling']['escalation']['final_verdict'] = record['feasible']

    def _backend_name(self):
        """The simulator name :meth:`resolve_n_workers` should check for
        the ``behavioral`` forced-serial rule -- ``self.test.netlist.simulator``
        when :attr:`test` has one, else ``None`` (no forcing)."""
        netlist = getattr(self.test, 'netlist', None)
        if netlist is not None and not netlist._simulator_explicit:
            return self.test.module.simulator
        return getattr(netlist, 'simulator', None)

    def _evaluate_points(self, points: List[Dict], corner: str, resolved: int, *,
                         admission=None) -> List[Dict]:
        """Prepare every point in *points* in the parent, simulate them
        through the shared executor (serially in-process for
        ``resolved<=1``, across a pool otherwise), and evaluate each
        result in the parent, in submission order.

        Assumes ``self.test`` is a ``ModuleTestbench`` —
        callers must check that themselves (:meth:`sweep` does).
        """
        test = self.test
        pending = []
        entries = []
        for i, pt in enumerate(points):
            record_id = len(self._history) + i
            record = {
                'id': record_id, 'params': dict(pt), 'applied_params': None,
                'corner': corner, 'status': None, 'metrics': None,
                'feasible': None, 'error': None, 'error_type': None,
                'timestamp': time.time(), 'constraints': self._effective_constraints(),
            }
            prepared = structure = preparation_error = None
            try:
                self.space.apply(pt)
                record['applied_params'] = self._applied_params()
            except (KeyError, ValueError) as exc:
                record.update(status='parameter_error', error=str(exc),
                              error_type=type(exc).__name__)
            if record['status'] is None:
                if admission is not None:
                    self._check_scalar_admission(test, corner, admission['tests'][0])
                try:
                    prepared = test._prepare_single_run(
                        corner=corner, run_label=f'point_{record_id}',
                        **({'use_cache': False} if self._measurement_connection is not None else {}))
                    if self._measurement_connection is not None:
                        with self._measurement_scope(record, test) as measurement:
                            spec = prepared if isinstance(prepared, _RunSpec) else None
                            structure = measurement[2](test, spec)
                        if isinstance(prepared, _RunSpec):
                            prepared = replace(prepared, measurement_cleanup=not self._measurement_keep_waveforms)
                    if isinstance(prepared, _RunSpec):
                        if resolved > 1:
                            prepared = pickle.loads(pickle.dumps(prepared))
                        pending.append((i, prepared))
                except Exception as exc:
                    if self._measurement_connection is not None and isinstance(exc, DatabaseError):
                        raise
                    preparation_error = exc
                    self._record_run_error(record, exc)
            # Even a rejected point retains the last successfully applied
            # full sample, not the last point later prepared in this batch.
            entries.append((record, prepared, self._applied_params(), structure, preparation_error))

        tasks = [RunTask(fn=_run_design_point, run_dir=spec.tb_dir, args=(spec,),
                         simulator=spec.netlist.simulator)
                 for _, spec in pending]
        outcomes = dict(zip((i for i, _ in pending),
                            run_tasks(tasks, n_workers=resolved))) if tasks else {}
        records = []
        for i, (record, prepared, applied, structure, error) in enumerate(entries):
            report = outcome = None
            self.space.apply(applied)
            if record['status'] is None:
                try:
                    outcome = _planned_outcome(outcomes[i], prepared) if i in outcomes else None
                    report = test._consume_run_outcome(outcome) if outcome is not None else prepared
                except Exception as exc:
                    error = exc
                    self._record_run_error(record, exc)
                    if i in outcomes:
                        worker_outcome = outcomes[i]
                        if worker_outcome.error is not None:
                            record['error_type'] = 'WorkerError'
                        elif not isinstance(exc, SimulationError) and worker_outcome.value.error is not None:
                            record['error_type'] = worker_outcome.value.error_type
                else:
                    self._record_from_result(record, report)
            if self._measurement_connection is not None:
                key = test._default_corner() if corner is None else corner
                spec = prepared if isinstance(prepared, _RunSpec) else None
                with self._measurement_scope(record, test) as measurement:
                    if record['status'] != 'parameter_error':
                        measurement[3](test, key, spec, outcome, report, error, None, structure)
            records.append(record)
        return records

    @staticmethod
    def _record_run_error(record, exc):
        status = ('simulation_failure' if isinstance(exc, SimulationError) else
                  'netlist_error' if isinstance(exc, CircuitError) else
                  'unexpected_error')
        record.update(status=status, error=str(exc),
                      error_type=('SimulationError' if isinstance(exc, SimulationError)
                                  else type(exc).__name__))

    def _record_from_result(self, record: Dict, result: Any) -> Dict:
        """Fill in *record*'s status/metrics/feasible from a run's
        ``SpecReport`` (or legacy ``{'metrics': {...}}`` dict) -- the same
        classification :meth:`evaluate` applies after ``test.run()``
        returns.
        """
        metrics = (result.metrics if isinstance(result, SpecReport)
                  else result['metrics'])
        return self._record_from_metrics(record, metrics)

    def _record_from_metrics(self, record, metrics):
        failed = {k: v for k, v in metrics.items()
                 if isinstance(v, str) and v.startswith('Error:')}
        if failed:
            record.update(status='metric_error', metrics=metrics,
                         error='; '.join(f"{k}: {v}" for k, v in failed.items()),
                         error_type='MetricExtractionError')
        else:
            record.update(status='success', metrics=metrics,
                         feasible=self._check_feasible(
                             metrics, record['applied_params'], record['constraints']))
        return record

    @staticmethod
    def _detach_report(row, report):
        row['checks'] = [
            {field: deepcopy(getattr(check, field)) for field in
             ('name', 'spec_key', 'owner_path', 'metric_name', 'op',
              'target', 'value', 'passed')}
            for check in report.results
        ]
        row['rawfile_path'] = getattr(report, 'rawfile_path', None)

    def _record_collection(self, record, target, result, failure, *, alpha=None, missing_reason=None, observed_keys=None,
                           known_failures=None, extracted_rows=None):
        if target is not None and 'settings' in target:
            self._record_monte_carlo(record, target, result, failure, alpha=alpha,
                                     missing_reason=missing_reason, observed_keys=observed_keys,
                                     known_failures=known_failures, extracted_rows=extracted_rows)
            return
        planned = {run['key']: run for run in target['inventory']} if target else {}
        reports = result.reports if result is not None else {}
        failed = result.failed if result is not None else getattr(failure, 'failed', None)
        unknown = failure is not None and getattr(failure, 'failed', None) is None
        failed = {**(known_failures or {}), **(failed or {})}
        actual = {run['key']: run for run in (result._run_inventory or ())} if result is not None else {}
        evidence = reports.keys() | failed.keys()
        unexpected = [key for key in dict.fromkeys((*actual, *reports, *failed))
                      if key not in planned]
        missing = []
        rows = []
        for key in (*planned, *unexpected):
            metadata = actual.get(key, planned.get(key, {}))
            row = {field: deepcopy(metadata.get(field)) for field in
                   ('corner', 'temperature', 'supply', 'supply_source')}
            row.update(key=key, variables=deepcopy(metadata.get('variables', [])),
                       metrics=None, checks=[], feasible=None, status='missing',
                       error=None, error_type=None, rawfile_path=None)
            if key in failed:
                row.update(status='failed', error=failed[key])
            elif key in reports:
                report = reports[key]
                extracted = self._record_from_result(
                    {'applied_params': record['applied_params'],
                     'constraints': record['constraints']}, report)
                row.update({field: deepcopy(extracted.get(field)) for field in
                            ('status', 'metrics', 'feasible', 'error', 'error_type')})
                self._detach_report(row, report)
            elif key in planned:
                reason = 'no_result'
                outside_request = record['corner'] is not None and str(record['corner']) != row['corner']
                if missing_reason is not None and (observed_keys is None
                                                    or (key not in observed_keys and not outside_request)):
                    reason = missing_reason
                elif unknown and (observed_keys is None or key in observed_keys):
                    reason = 'run_aborted_without_collection'
                elif outside_request:
                    reason = 'corner_not_selected'
                missing.append(dict(key=key, reason=reason))
            rows.append(row)
        complete = target is not None and not missing and not unexpected
        matching_inventory = all(
            returned.get(field, [] if field in ('groups', 'variables') else None) == value
            for key, returned in actual.items() if key in planned
            for field, value in planned[key].items()
        )
        corner = record['corner']
        selected_target = corner is None or any(
            str(corner) == run['corner'] for run in planned.values())
        metric_errors = [row for row in rows if row['status'] == 'metric_error']
        record.update(
            conditions=rows,
            coverage=dict(planned=len(planned) if target is not None else None,
                          executed=None if unknown else len(planned.keys() & evidence),
                          failed=None if unknown else len(failed),
                          skipped=None if unknown else len(missing), complete=complete,
                          missing=missing, unexpected_keys=unexpected),
            verification=dict(kind='deterministic', target=target,
                              complete=(complete and selected_target and matching_inventory
                                        and not failed and not metric_errors and failure is None)),
        )
        if failure is not None:
            record['error_type'] = type(failure).__name__
        elif failed:
            record.update(status='simulation_failure',
                          error='; '.join(f'{key!r}: {error}' for key, error in failed.items()),
                          error_type='SimulationError')
        elif metric_errors:
            record.update(status='metric_error',
                          error='; '.join(f"{row['key']!r}: {row['error']}" for row in metric_errors),
                          error_type='MetricExtractionError')
        elif record['status'] is None:
            record.update(status='success',
                          feasible=False if any(row['feasible'] is False for row in rows)
                          else True if target is not None and not missing else None)

    @staticmethod
    def _mc_real(value):
        return (isinstance(value, Real) and not isinstance(value, bool)
                and value == value)

    @staticmethod
    def _mc_checks(limits, target=None):
        checks = []
        spec_ids = target['spec_ids'] if target is not None else {}
        for limit in limits:
            if limit['value_source'] != 'metric':
                continue
            comparisons = ([(limit['op'], limit['target'])] if 'op' in limit else
                           [('>=', limit['min']), ('<=', limit['max'])])
            owner_path = target['owner_path'] if target is not None else None
            for op, threshold in comparisons:
                if threshold is not None:
                    checks.append(dict(limit, id=len(checks), op=op, target=threshold,
                                       spec_key=spec_ids.get(limit.get('spec_name')),
                                       owner_path=owner_path))
        return checks

    def _mc_point_evidence(self, rows, limits, target, *, alpha=None):
        checks = self._mc_checks(limits, target)
        settings = target['settings']
        yield_limit = next((limit for limit in limits if limit['value_source'] == 'yield'), None)
        ops = {'>': operator.gt, '>=': operator.ge, '<': operator.lt,
               '<=': operator.le, '==': operator.eq}
        points = {}
        for row in rows:
            if not row.get('planned', True):
                continue
            group = points.setdefault(row['point'], [])
            cells = {'run.key': row['key'], 'run.status': {
                'missing': 'UNAVAILABLE', 'success': 'PASS',
            }.get(row['status'], 'FAIL')}
            for check in checks:
                value = (row['metrics'] or {}).get(check['name'])
                passed = (row['status'] == 'success' and self._mc_real(value)
                          and ops[check['op']](value, check['target']))
                result = SpecResult(
                    check.get('spec_name', check['name']), check['name'], check['op'],
                    check['target'], value, passed, check['spec_key'], check['owner_path'])
                cells[f"check.{check['id']}"] = CornerResults._check_cell(result)
            group.append(cells)
        output = []
        for key, cells in points.items():
            counts = _joint_check_counts(cells, [check['id'] for check in checks])
            trials = counts['trials']
            successes = counts['successes']
            fraction = successes / trials if trials else None
            marginal = [
                sum(cell['run.status'] == 'PASS' and cell[f"check.{check['id']}"] == 'PASS'
                    for cell in cells) for check in checks
            ]
            confidence = yield_limit.get('confidence') if yield_limit else None
            lower = upper = None
            if counts['missing'] or not trials:
                decision = 'unavailable'
            elif yield_limit is None:
                floor = settings['min_yield']
                passed = (successes == trials if floor is None else
                          bool(checks) and all(count / trials >= floor for count in marginal))
                decision = 'pass' if passed else 'fail'
            elif confidence is not None:
                if alpha is not None:
                    if yield_limit['min'] is not None:
                        lower = clopper_pearson_bound(successes, trials, alpha=alpha, side='lower')
                    if yield_limit['max'] is not None:
                        upper = clopper_pearson_bound(successes, trials, alpha=alpha, side='upper')
                passed = ((yield_limit['min'] is None or lower is not None and lower >= yield_limit['min'])
                          and (yield_limit['max'] is None or upper is not None and upper <= yield_limit['max']))
                decision = 'pass' if passed else 'inconclusive'
            else:
                passed = ((yield_limit['min'] is None or fraction >= yield_limit['min'])
                          and (yield_limit['max'] is None or fraction <= yield_limit['max']))
                decision = 'pass' if passed else 'fail'
            output.append(dict(
                key=key, **counts, planned=len(cells), marginal=marginal,
                fraction=fraction if checks else None, lower=lower, upper=upper,
                limits=deepcopy(yield_limit), confidence=confidence, decision=decision))
        return output, checks, yield_limit, {
            cell['run.key']: cell for cells in points.values() for cell in cells
        }

    def _record_monte_carlo(self, record, target, result, failure, *, alpha, missing_reason, observed_keys=None,
                            known_failures=None, extracted_rows=None):
        planned = {run['key']: run for run in target['inventory']}
        samples = {sample['key']: sample for sample in target['samples']}
        reports = result.reports if result is not None else {}
        failures = result.failed if result is not None else getattr(failure, 'failed', None)
        unknown = failure is not None and getattr(failure, 'failed', None) is None
        failures = {**(known_failures or {}), **(failures or {})}
        actual = list(result._run_inventory or ()) if result is not None else []
        seeds = {key: fail.seed for key, fail in failures.items()}
        if result is not None:
            seeds.update(result.seeds)
        evidence = reports.keys() | failures.keys()
        actual_keys = [run['key'] for run in actual]
        unexpected = [key for key in dict.fromkeys((*actual_keys, *reports, *failures, *seeds))
                      if key not in planned]
        mismatch = []
        if len(planned) != len(target['inventory']) or len(set(actual_keys)) != len(actual_keys):
            mismatch.append('duplicate sample keys')
        streams = [(sample['key'][0], sample['seed'] if sample['base_seed'] is None else
                    (sample['base_seed'], sample['key'][1])) for sample in target['samples']]
        if len(set(streams)) != len(streams):
            mismatch.append('duplicate sample streams')
        if reports.keys() & failures.keys():
            mismatch.append('conflicting report and failure keys')
        if any((report.owner_path is not None and report.owner_path != target['owner_path'])
               or (report.report_key is not None and report.report_key != target['report_key'])
               for report in reports.values()):
            mismatch.append('report placement differs from the captured plan')
        if result is not None and asdict(result.settings) != target['settings']:
            mismatch.append('settings differ from the captured plan')
        if not evidence <= seeds.keys() or any(
                seeds[key] != samples[key]['seed'] for key in seeds.keys() & samples.keys()):
            mismatch.append('sample seeds differ from the captured plan')
        if any(seeds[key] != failures[key].seed for key in failures.keys() & seeds.keys()):
            mismatch.append('failure seeds differ from the returned seeds')
        requested = {key for key, run in planned.items()
                     if record['corner'] is None or str(record['corner']) == run['corner']}
        if observed_keys is not None:
            requested.intersection_update(observed_keys)
        if result is not None and ((not unknown and set(actual_keys) != requested) or set(actual_keys) != set(seeds) or any(
                run.get(field, [] if field in ('groups', 'variables') else None) != value
                for run in actual if run['key'] in planned
                for field, value in planned[run['key']].items())):
            mismatch.append('sample inventory differs from the captured plan')

        rows = []
        missing = []
        observed_inventory = {run['key']: run for run in actual}
        for key in (*planned, *unexpected):
            row = deepcopy(planned.get(key, observed_inventory.get(key, {})))
            sample = samples.get(key, {})
            report = reports.get(key)
            point, sample_index = key if isinstance(key, tuple) and len(key) == 2 else (None, None)
            row.update(key=key, point=point, sample_index=sample_index, planned=key in planned,
                       seed=seeds.get(key, sample.get('seed') if observed_keys is None else None),
                       base_seed=sample.get('base_seed') if observed_keys is None or key in evidence else None,
                       metrics=None, checks=[], feasible=None, status='missing',
                       error=None, error_type=None, rawfile_path=None)
            if key in failures:
                row.update(status='failed', error=failures[key].error)
            elif report is not None:
                fields = extracted_rows.get(key) if extracted_rows is not None else None
                if fields is None:
                    extracted = self._record_from_result(
                        {'constraints': [], 'applied_params': {}}, report)
                    fields = {field: deepcopy(extracted.get(field))
                              for field in ('status', 'metrics', 'error', 'error_type')}
                    self._detach_report(fields, report)
                    if extracted_rows is not None:
                        extracted_rows[key] = fields
                row.update(deepcopy(fields))
            elif key in planned:
                reason = 'run_aborted_without_collection' if unknown else 'no_result'
                outside_request = record['corner'] is not None and str(record['corner']) != row['corner']
                if outside_request and (not unknown or observed_keys is not None):
                    reason = 'corner_not_selected'
                if missing_reason is not None and (observed_keys is None
                                                    or (key not in observed_keys and not outside_request)):
                    reason = missing_reason
                missing.append(dict(key=key, reason=reason))
            rows.append(row)
        complete = bool(planned) and not missing and not unexpected and not mismatch
        has_usable_report = any(row['status'] == 'success' for row in rows if row['planned'])
        points, checks, override, cells = self._mc_point_evidence(
            rows, record['constraints'], target,
            alpha=alpha if not mismatch and not unexpected and has_usable_report else None)
        for row in rows:
            row['effective_checks'] = deepcopy(cells.get(row['key'], {}))
        point_coverage = []
        for point in points:
            point_rows = [row for row in rows if row['point'] == point['key'] and row['planned']]
            point_coverage.append(dict(
                key=point['key'], planned=point['planned'],
                executed=None if unknown else point['trials'],
                failed=None if unknown else sum(row['status'] in ('failed', 'metric_error')
                                                for row in point_rows),
                skipped=None if unknown else len(point['missing']),
                complete=not point['missing'] and not mismatch,
                missing=[item for item in missing if item['key'][0] == point['key']],
                unexpected_keys=[row['key'] for row in rows
                                 if not row['planned'] and row['point'] == point['key']],
            ))
        record.update(
            conditions=rows,
            coverage=dict(planned=len(planned), executed=None if unknown else len(planned.keys() & evidence),
                          failed=None if unknown else sum(row['status'] in ('failed', 'metric_error')
                                                          for row in rows),
                          skipped=None if unknown else len(missing), complete=complete,
                          missing=missing, unexpected_keys=unexpected, points=point_coverage),
            verification=dict(kind='monte_carlo', target=target, complete=complete,
                              mismatches=mismatch, confidence=None, monte_carlo=[
                                  dict(test=None, settings=deepcopy(target['settings']),
                                       original_min_yield=target['settings']['min_yield'],
                                       override=deepcopy(override), checks=checks, points=points)]),
        )
        variable_limits = [lim for lim in record['constraints'] if lim['value_source'] == 'variable']
        hard_pass = self._check_feasible({}, record['applied_params'], variable_limits)
        decisions = {point['decision'] for point in points}
        if failure is None and (missing_reason is None or observed_keys):
            if has_usable_report:
                record['status'] = 'success'
            else:
                record.update(status='metric_error', error_type='MetricExtractionError',
                              error='No planned Monte Carlo sample produced usable metrics')
        if not hard_pass or 'fail' in decisions:
            record['feasible'] = False
        elif complete and record['status'] == 'success' and decisions == {'pass'}:
            record['feasible'] = True

    def _mc_objective_readings(self, rows, points, name, source, config):
        statistic = config.get('statistic', 'worst')
        scores = []
        for point in points:
            key = point['key']
            group = [row for row in rows if row['point'] == key]
            value = sample = None
            if source == 'yield':
                value = point['fraction']
            else:
                readings = [(row['metrics'] or {}).get(name) if row['status'] == 'success'
                            else None for row in group]
                usable = all(self._mc_real(value) and
                             (statistic == 'worst' or math.isfinite(value)) for value in readings)
                if readings and usable:
                    if statistic == 'worst':
                        worst = min if config['maximize'] else max
                        index = worst(range(len(readings)), key=readings.__getitem__)
                        value, sample = readings[index], group[index]['key']
                    else:
                        real = [int(value) if isinstance(value, Integral) else float(value)
                                for value in readings]
                        if statistic == 'mean':
                            value = mean(real)
                        elif statistic == 'percentile':
                            percentile = config['percentile']
                            if math.isinf(float(max(real)) - float(min(real))):
                                ordered = sorted(real)
                                h = (percentile / 100) * (len(ordered) - 1)
                                index = int(h)
                                fraction = h - index
                                a = float(ordered[index])
                                if fraction == 0:
                                    value = a
                                else:
                                    b = float(ordered[index + 1])
                                    if math.isinf(b - a):
                                        value = (1 - fraction) * a + fraction * b
                            if value is None:
                                value = float(np.percentile(real, percentile))
                        elif len(real) > 1:
                            sign = -1 if config['maximize'] else 1
                            value = mean(real) + sign * config['sigma'] * stdev(real)
                        if value is not None and not math.isfinite(value):
                            value = None
            scores.append(dict(key=key, sample_keys=[row['key'] for row in group],
                               planned=point['planned'], trials=point['trials'],
                               value=value, sample=sample, reason=None if value is not None
                               else 'Required sample evidence is unavailable'))
        return scores

    def _reduce_objectives(self, record):
        params = self._record_params(record) or {}
        suite = self._suite is not None
        coverage = record['coverage']
        unexpected = {
            (item['test'], item['key']) if suite else (None, item)
            for item in coverage['unexpected_keys']
        }
        scalar_tests = {item['test'] for item in record['verification']['target']
                        if item['kind'] == 'scalar'} if suite else set()
        mc_tests = {entry['test']: entry for entry in record['verification'].get('monte_carlo', ())}
        objectives = []
        for key, config in self._objectives.items():
            alias, source, name = key if suite else (None, self._objective_sources[key], key)
            reduction = config['reduction']
            value = condition = reason = None
            keys = []
            by_condition = None
            if source == 'variable':
                value = self._value(name, source, {}, params)
                if self._unavailable(value):
                    value = None
                    reason = f'No usable applied value for Variable {name!r}'
            else:
                rows = [row for row in record['conditions']
                        if row.get('test') == alias and (alias, row['key']) not in unexpected]
                keys = [row['key'] for row in rows]
                scalar = alias in scalar_tests
                if alias in mc_tests:
                    by_condition = self._mc_objective_readings(
                        rows, mc_tests[alias]['points'], name, source, config)
                    readings = [(point['key'], point['value']) for point in by_condition]
                    keys = [point['key'] for point in by_condition]
                else:
                    readings = [
                        (row['key'], self._value(name, source, row['metrics'], params)
                         if row['status'] == 'success' else None)
                        for row in rows
                    ]
                invalid = [key for key, reading in readings if self._unavailable(reading)
                           or (reduction == 'mean' and not scalar and reading in (-math.inf, math.inf))]
                if invalid or not readings:
                    reason = (f'Metric {name!r} has no usable {reduction} value at {invalid!r}'
                              if readings else f'No declared condition evidence for metric {name!r}')
                elif reduction == 'mean' and not scalar:
                    value = mean(int(reading) if isinstance(reading, Integral) else float(reading)
                                 for _, reading in readings)
                else:
                    worst = min if config['maximize'] else max
                    condition, value = worst(readings, key=operator.itemgetter(1))
            objective = dict(name=name, source=source, minimize=not config['maximize'],
                             reduction=reduction, weight=config['weight'], value=value,
                             condition=condition, conditions=keys, reason=reason)
            if by_condition is not None:
                objective.update(statistic=config.get('statistic', 'worst'),
                                 percentile=config.get('percentile'), sigma=config.get('sigma'),
                                 by_condition=by_condition)
            if suite:
                objective.update(test=alias,
                                 conditions=[dict(test=alias, key=key) for key in keys])
                if source != 'variable' and value is not None and reduction == 'worst':
                    objective['condition'] = dict(test=alias, key=condition)
                if source == 'metric' and reason is not None:
                    objective['reason'] = f"Test {alias!r}: {reason}"
            objectives.append(objective)
        return objectives

    @staticmethod
    def _unavailable(value):
        return value is None or isinstance(value, str) or value != value

    # ------------------------------------------------------------------
    # Feasibility
    # ------------------------------------------------------------------

    def feasible(self, metrics: Dict[str, Any],
                 params: Optional[Dict[str, Any]] = None) -> bool:
        """Check current effective limits; pass sample params for variable limits.

        Missing values and NaN fail. Spec operators preserve strictness;
        explicit min/max bounds are inclusive. Suites take a mapping from all
        aliases to one metric mapping each. This checks one observation per
        test, without certifying the full condition plans.
        """
        if 'yield' in self._constraint_sources.values():
            raise ValueError('Yield feasibility requires campaign evidence from evaluate() or sweep()')
        if self._suite is None:
            return self._check_feasible(metrics, params)
        missing = [alias for alias in self._suite if alias not in metrics]
        unexpected = [alias for alias in metrics if alias not in self._suite]
        if missing or unexpected:
            raise ValueError(f"Expected suite observations; missing {missing!r}, unexpected {unexpected!r}")
        limits = self._effective_constraints()
        return self._suite_limits_pass(
            (dict(test=alias, metrics=metrics[alias]) for alias in self._suite), params, limits)

    def _suite_limits_pass(self, rows, params, limits):
        return all(self._check_feasible(row['metrics'], params, [
            limit for limit in limits if limit['test'] == row['test']
        ]) for row in rows) and self._check_feasible({}, params, [
            limit for limit in limits if limit['test'] is None
        ])

    def _check_feasible(self, metrics, params=None, constraints=None):
        ops = {'>': operator.gt, '>=': operator.ge, '<': operator.lt,
               '<=': operator.le, '==': operator.eq}
        if constraints is None:
            constraints = self._effective_constraints()
        for limit in constraints:
            val = self._value(limit['name'], limit['value_source'], metrics, params or {})
            if val is None or isinstance(val, str) or val != val:
                return False
            if 'op' in limit:
                if not ops[limit['op']](val, limit['target']):
                    return False
            else:
                if limit['min'] is not None and val < limit['min']:
                    return False
                if limit['max'] is not None and val > limit['max']:
                    return False
        return True

    # ------------------------------------------------------------------
    # History accessors
    # ------------------------------------------------------------------

    @property
    def history(self) -> List[Dict]:
        """All evaluation records in chronological order."""
        return self._history

    @property
    def successes(self) -> List[Dict]:
        """Records with ``status == 'success'``."""
        return [r for r in self._history if r['status'] == 'success']

    @property
    def failures(self) -> List[Dict]:
        """Records with any non-success status."""
        return [r for r in self._history if r['status'] != 'success']

    @staticmethod
    def _target_compatibility(target):
        if isinstance(target, list):
            return [dict(item, target=Optimizer._target_compatibility(item['target'])) for item in target]
        if target is None or 'settings' not in target:
            return target
        return dict(report_key=target['report_key'], owner_path=target['owner_path'],
                    inventory=target['inventory'], backend=target['backend'],
                    declaration=target['law'],
                    law={field: target['settings'][field] for field in ('n', 'variation')})

    def _compatible_certificate(self, record, certificate):
        if certificate is None or certificate['invalidated'] is not None:
            return False
        key = certificate['call_index'], certificate['candidate_index']
        stored = self._mc_certificates.get(key)
        if stored is None or stored[0] != id(record) or stored[2] != certificate or not stored[3]:
            return False
        if self._mc_allocations[key[0] - 1].get('invalidated') is not None:
            return False
        handles = tuple(self._suite.items()) if self._suite is not None else ((None, self.test),)
        try:
            contract, bindings = self._confidence_contract(handles)
        except (CircuitError, TypeError, ValueError):
            return False
        return (contract == certificate['contract']
                and self._same_bindings(bindings, stored[1]))

    def _current_mc_evidence(self, record, limits, target):
        verification = record['verification']
        certificate = verification.get('confidence')
        if certificate is not None and certificate['invalidated'] is not None:
            return None
        current_targets = ({item['test']: item['target'] for item in target}
                           if self._suite is not None else {None: target})
        updated = []
        for evidence in verification['monte_carlo']:
            alias = evidence['test']
            member_limits = [limit for limit in limits if limit.get('test') == alias]
            rows = [row for row in record['conditions'] if row.get('test') == alias]
            points, checks, override, _ = self._mc_point_evidence(
                rows, member_limits, current_targets[alias])
            if override is not None and override.get('confidence') is not None:
                certificate = verification.get('confidence')
                if not self._compatible_certificate(record, certificate):
                    return None
                key = certificate['call_index'], certificate['candidate_index']
                points = self._mc_certificates[key][4][alias]
            if not points or any(point['decision'] != 'pass' for point in points):
                return None
            updated.append(dict(evidence, points=points, checks=checks, override=override))
        ordinary = [row for row in record['conditions'] if 'point' not in row]
        if not self._check_feasible({}, self._record_params(record), [
                limit for limit in limits if limit['value_source'] == 'variable']):
            return None
        if any(not self._check_feasible(row['metrics'], self._record_params(record), [
                limit for limit in limits if limit.get('test') == row.get('test')
                and limit['value_source'] == 'metric']) for row in ordinary):
            return None
        return dict(record, verification=dict(verification, monte_carlo=updated))

    def _rankable(self):
        if not self._objectives:
            return
        limits = self._effective_constraints()
        candidates = self.successes
        target = None
        collection = False
        if self._suite is None and candidates:
            try:
                collection, _ = self._preflight(None)
            except (CircuitError, TypeError, ValueError):
                return
        if collection and any(record.get('verification', {}).get('complete')
                              for record in candidates):
            try:
                target = self._collection_target()
            except (CircuitError, ValueError):
                # A currently invalid target cannot be certified by old evidence.
                pass
        suite_targets = {}
        for record in candidates:
            params = self._record_params(record)
            if 'verification' in record:
                verification = record['verification']
                if not verification['complete']:
                    continue
                if self._suite is not None:
                    request = record['corner']
                    if request is None:
                        request = self._recorded_suite_request(verification['target'])
                    if request not in suite_targets:
                        try:
                            suite_targets[request] = self._suite_target(
                                self._suite_preflight(request, None))
                        except (CircuitError, ValueError):
                            suite_targets[request] = None
                    current_target = suite_targets[request]
                else:
                    current_target = target
                if self._target_compatibility(verification['target']) != self._target_compatibility(current_target):
                    continue
                if verification.get('monte_carlo'):
                    current = self._current_mc_evidence(record, limits, current_target)
                    if current is None:
                        continue
                else:
                    current = record
                    if self._suite is not None:
                        if not self._suite_limits_pass(record['conditions'], params, limits):
                            continue
                    elif not all(self._check_feasible(row['metrics'], params, limits)
                                 for row in record['conditions']):
                        continue
                values = [objective['value'] for objective in self._reduce_objectives(current)]
            else:
                if collection:
                    continue
                metrics = record['metrics']
                if not self._check_feasible(metrics, params, limits):
                    continue
                values = (self._value(name, self._objective_sources[name], metrics, params)
                          for name in self._objectives)
            readings = []
            for value in values:
                if self._unavailable(value):
                    break
                readings.append(value)
            else:
                yield record, readings

    @property
    def best(self) -> Optional[Dict]:
        """First eligible record with the lowest weighted linear score.

        Divide each signed objective by the objective count, then multiply by
        its weight and sum in declaration order. If finite inputs overflow
        during this calculation, sum exactly before converting the final score
        to float. A final score outside the finite float range raises ValueError.
        Eligibility uses current declarations and complete collection evidence.
        """
        winner = min(self._rankable(), key=lambda pair: self._weighted_score(pair[1]), default=None)
        return winner[0] if winner is not None else None

    def _weighted_score(self, values):
        total = 0.0
        count = len(self._objectives)
        try:
            with np.errstate(over='ignore', invalid='ignore'):
                for value, config in zip(values, self._objectives.values()):
                    signed = -value if config['maximize'] else value
                    total += (signed / count) * config['weight']
        except OverflowError:
            if any(not -math.inf < value < math.inf for value in values):
                raise
        else:
            if -math.inf < total < math.inf or any(
                    not -math.inf < value < math.inf for value in values):
                return total

        exact = Fraction(0)
        for value, config in zip(values, self._objectives.values()):
            if isinstance(value, Integral):
                term = Fraction(int(value))
            elif isinstance(value, np.floating):
                term = Fraction(*value.as_integer_ratio())
            else:
                term = Fraction(value)
            term *= Fraction(config['weight'])
            exact += -term if config['maximize'] else term
        try:
            return float(exact / count)
        except OverflowError as exc:
            raise ValueError(
                'Optimizer: weighted objective score is outside the finite numeric range. '
                'Rescale objective values or weights.') from exc

    def _dominates(self, left, right):
        strict = False
        for a, b, config in zip(left, right, self._objectives.values()):
            if config['maximize']:
                a, b = b, a
            if a > b:
                return False
            strict |= bool(a < b)
        return strict

    @property
    def pareto(self) -> List[Dict]:
        """Eligible nondominated records in history order, including ties."""
        candidates = list(self._rankable())
        return [record for record, values in candidates
                if not any(self._dominates(other, values) for _, other in candidates)]

    def summary(self) -> Dict[str, Any]:
        """Return a summary dict of the optimization run so far.

        ``'objectives'`` lists the declared objectives in declaration order
        (the order :attr:`best` uses). Each entry includes ``name``, ``goal``
        (``'minimize'`` or ``'maximize'``), ``value_source`` (``'metric'``,
        ``'variable'`` or ``'yield'``), ``reduction`` and ``weight``. Suite
        entries include ``test``. Yield objectives also provide ``statistic``
        and the applicable ``percentile`` or ``sigma`` fields.
        """
        total    = len(self._history)
        by_status: Dict[str, int] = {}
        for r in self._history:
            by_status[r['status']] = by_status.get(r['status'], 0) + 1
        return {
            'total_evaluations': total,
            'by_status':         by_status,
            'feasible_count':    sum(1 for r in self.successes if r.get('feasible')),
            'best':              self.best,
            'objectives':        [
                {'name': name if self._suite is None else name[2],
                 **({'test': name[0]} if self._suite is not None else {}),
                 'goal': 'maximize' if cfg['maximize'] else 'minimize',
                 'value_source': self._objective_sources[name],
                 'reduction': cfg['reduction'], 'weight': cfg['weight'],
                 **{field: cfg[field] for field in ('statistic', 'percentile', 'sigma')
                    if field in cfg}}
                for name, cfg in self._objectives.items()
            ],
            'constraints':       self._effective_constraints(),
            **({'confidence_allocations': deepcopy(self._mc_allocations)} if self._mc_allocations else {}),
        }


_measurement_pending = WeakKeyDictionary()


def _finish_measurement_waveforms(cleanup, *, protected=(), connection=None):
    if not cleanup:
        return
    from silk.db import _optimizer_measurements as measurements
    from silk.simulation.generation import _delete_waveforms

    grouped = {}
    for optimizer, reference, row_id in cleanup:
        if reference not in protected:
            grouped.setdefault(reference, {}).setdefault(optimizer, []).append(row_id)
    first_error = None
    for reference, stores in grouped.items():
        with ExitStack() as stack:
            writers = {}
            for optimizer in stores:
                writers[optimizer] = connection if connection is not None else stack.enter_context(
                    closing(measurements.open_search(
                        optimizer._measurement_path, identity=optimizer._measurement_identity,
                        search_id=optimizer._measurement_search_id)))
            try:
                status, error = _delete_waveforms(reference), None
            except Exception as exc:
                status, error = 'error', str(exc)
                if first_error is None:
                    first_error = exc
            for optimizer, ids in stores.items():
                measurements.set_waveform_status(writers[optimizer], ids, status=status, error=error)
    if first_error is not None:
        raise DatabaseError(f'Optimizer waveform cleanup failed: {first_error}') from first_error


def query_results(db_path, *, optimizer=None, after_id=0, limit=1000):
    """Read a page of measurements, optionally checking the supplied circuit.

    Parameters
    ----------
    db_path : str or os.PathLike
        Path to an Optimizer measurement database.
    optimizer : Optimizer or None, optional
        If supplied, check each row against a detached copy of this
        Optimizer's circuit and bindings without running a simulation.
    after_id : int, optional
        Exclusive lower bound on row IDs. Must be nonnegative. Default is 0.
    limit : int, optional
        Maximum rows to return, from 1 through 10000. Default is 1000.

    Returns
    -------
    list of dict
        Stored run rows, including failures, in increasing ID order.
        An empty list indicates there are no rows after ``after_id``.

    Raises
    ------
    TypeError
        If ``optimizer`` has the wrong type or either paging argument is
        not an integer. Boolean values are rejected.
    ValueError
        If a paging argument is out of range.
    DatabaseError
        If the database cannot be opened or its data cannot be read.
    DatabaseCompatibilityError
        If the database format, layout or stored structure is incompatible.
    UnsupportedSchemaVersionError
        If the measurement schema version is unsupported.
    UnsupportedFingerprintSchemeError
        If a stored structure uses an unsupported fingerprint scheme.
    EvidenceMismatchError
        If stored evidence fails validation or a row cannot be verified
        against the supplied Optimizer.

    Examples
    --------
    Read the first page from an existing measurement database::

        from silk.optimize import query_results

        rows = query_results('sizing.sqlite', limit=100)
        if rows:
            next_page = query_results('sizing.sqlite', after_id=rows[-1]['id'],
                                      limit=100)
    """
    from silk.db._optimizer_measurements import read_runs

    if optimizer is not None and not isinstance(optimizer, Optimizer):
        raise TypeError('optimizer must be an Optimizer or None.')
    validate = partial(_check_measurement_row, optimizer) if optimizer is not None else None
    return read_runs(db_path, after_id=after_id, limit=limit, validate=validate)


def export_results(db_path, output_file, *, format='json', optimizer=None):
    """Export measurements to a new JSON or CSV file with optional circuit checks.

    Parameters
    ----------
    db_path : str or os.PathLike
        Path to an Optimizer measurement database.
    output_file : str or os.PathLike
        Destination path in an existing directory. The file must be new.
    format : {'json', 'csv'}, optional
        JSON includes search metadata and all run rows. CSV includes all
        run rows with strict JSON in the ``metrics_json`` and ``checks_json``
        cells. Default is 'json'.
    optimizer : Optimizer or None, optional
        If supplied, check each row against a detached copy of this
        Optimizer's circuit and bindings without running a simulation.

    Returns
    -------
    None
        Writes the export, including failed rows, to ``output_file``.

    Raises
    ------
    TypeError
        If ``optimizer`` or ``output_file`` has the wrong type.
    ValueError
        If ``format`` is unsupported.
    FileExistsError
        If the destination already exists when checked.
    DatabaseError
        If the database cannot be read or the export cannot be written
        or published.
    DatabaseCompatibilityError
        If the database format, layout or stored structure is incompatible.
    UnsupportedSchemaVersionError
        If the measurement schema version is unsupported.
    UnsupportedFingerprintSchemeError
        If a stored structure uses an unsupported fingerprint scheme.
    EvidenceMismatchError
        If stored evidence fails validation or a row cannot be verified
        against the supplied Optimizer.

    Examples
    --------
    Export all rows from an existing measurement database::

        from silk.optimize import export_results

        export_results('sizing.sqlite', 'sizing.csv', format='csv')
    """
    from silk.db._optimizer_measurements import export_runs

    if optimizer is not None and not isinstance(optimizer, Optimizer):
        raise TypeError('optimizer must be an Optimizer or None.')
    validate = partial(_check_measurement_row, optimizer) if optimizer is not None else None
    return export_runs(db_path, output_file, format=format, validate=validate)


def _measurement_leaf_fields(module):
    """Yield authored parameter fields without refreshing the live circuit graph."""
    from silk.sources.waveforms import _Waveform

    yield 'behavioral', module._behavioral_params
    yield 'parameters', getattr(module, 'parameters', None)
    manager = module._element_mgr
    devices = list(manager.elem_dict.items()) + list(module.passives_dict.items())
    for name, entry in devices:
        device = entry.get('device', entry) if isinstance(entry, dict) else entry
        for parameter, value in getattr(device, 'params', {}).items():
            yield f'{name}.{parameter}', value
        for parameter, value in getattr(device, 'param_list', {}).items():
            yield f'{name}.{parameter}', value.value
        if not hasattr(device, 'params') and not hasattr(device, 'param_list'):
            yield f'{name}.parameters', getattr(device, 'parameters', None)
        if not hasattr(device, 'params') and name in module.passives_dict:
            yield f'{name}.value', getattr(device, 'value', None)
    for name, source in module.sig_sources_dict.items():
        if isinstance(source, dict):
            yield name, source
            continue
        for parameter in getattr(type(source), '_param_names', ()):
            yield f'{name}.{parameter}', getattr(source, parameter, None)
        for parameter, value in vars(source).items():
            if isinstance(value, _Waveform):
                yield f'{name}.{parameter}', vars(value)



def _measurement_starting_projection(test):
    """Use the same assembled root as preparation, with its configured scalar rail."""
    from silk.db._deck_check import _emission_view
    from silk.simulation._replay import apply_effective_settings
    from silk.simulation.conditions import prepare_supply

    if test.netlist is None:
        return test.module
    view = _emission_view(test.netlist)
    if not test._has_condition_grid():
        apply_effective_settings(test, view)
        if view._supply_voltage is not None:
            try:
                prepare_supply(view)
            except SimulationConfigurationError:
                # The native preparation path will record this refusal against
                # the requested point. The initial circuit can still be bound.
                pass
    return view


def _measurement_variable_links(test, space, root, assembled):
    """Record each authored parameter field bound to a managed Variable."""
    roles = {}
    links = {}
    for owner, variables in (
        ('design', space._vars.items()),
        ('condition', ((var.name, var) for var, _ in test._variable_lists)),
    ):
        for name, var in variables:
            role = f'{owner}.{name}'
            roles.setdefault(id(var), []).append(role)
            links[role] = []
    for prefix, graph in (('root', root), ('bench', assembled)):
        for instance in graph.iter_instances(include_self=True):
            path = f'{prefix}.{instance.path}' if instance.path else prefix
            for field, value in _measurement_leaf_fields(instance.module):
                for index, var in enumerate(_leaf_variables(value)):
                    for role in roles.get(id(var), ()):
                        links[role].append(f'{path}.{field}[{index}]')
    return {role: sorted(fields) for role, fields in links.items()}


def _measurement_bindings(optimizer):
    """Freeze starting circuit identities, test placements, and bound design paths."""
    from silk.db.structure_tracker import snapshot_structure

    structures, bindings, paths = {}, [], set()
    placement_snapshots = {}
    for alias, handle in (optimizer._suite or {None: optimizer.test}).items():
        if not optimizer._native_run(handle):
            raise TypeError('db_path requires a native ModuleTestbench execution path.')
        test = authored_test(handle)
        entry = handle._entry() if isinstance(handle, SelectedTestbench) else None
        root = entry._root_ref() if entry is not None else test.module
        scope = execution_scope(entry) if entry is not None else nullcontext()
        with scope:
            assembled = _measurement_starting_projection(test)
            scheme, digest, payload = snapshot_structure(assembled)
            structures[scheme, digest] = (scheme, digest, payload)
            info = dict(test=alias, test_name=test.test_name, owner_path=test.owner_path,
                        report_key=test.report_key, starting_structure_scheme=scheme,
                        starting_structure_hash=digest,
                        variable_bindings=_measurement_variable_links(test, optimizer.space,
                                                                       root, assembled))
        if entry is not None:
            if id(root) not in placement_snapshots:
                placement_snapshots[id(root)] = snapshot_structure(root)
            scheme, digest, payload = placement_snapshots[id(root)]
            structures[scheme, digest] = (scheme, digest, payload)
            info.update(placement_structure_scheme=scheme, placement_structure_hash=digest)
        bindings.append(info)
        for graph in (root, test.module, test.netlist):
            if graph is not None:
                paths.update(path for instance in graph.iter_instances(include_self=True)
                             if (path := instance.module._db_path) is not None)
    return bindings, structures.values(), paths


def _detach_measurement_bindings(root, test, space):
    """Keep copied circuit links while replacing Variables' normal sharing semantics."""
    from silk.circuit.modules import Module

    if test.netlist is None:
        raise EvidenceMismatchError('Optimizer test has no assembled circuit')
    # iter_instances refreshes definition registries in place. The live
    # graph must stay untouched while collecting objects for the copy memo.
    modules = {}
    pending = [root, test.netlist]
    while pending:
        module = pending.pop()
        if id(module) in modules:
            continue
        modules[id(module)] = module
        manager = module._element_mgr
        for entry in (*manager.elem_dict.values(), *manager.module_dict.values()):
            child = entry.get('device', entry) if isinstance(entry, dict) else entry
            if isinstance(child, Module):
                pending.append(child)

    variables = {id(var): var for var in space._vars.values()}
    variables.update({id(var): var for var, _ in test._variable_lists})
    memo = {}
    mutable = [root, test, space, space._vars]
    omit = {'_tracker', '_raw', 'simResultsAll', '_placement_reader', '_behavioral_t'}
    for module in modules.values():
        for name in omit:
            value = vars(module).get(name)
            if value is not None:
                memo[id(value)] = None
        manager = module._element_mgr
        mutable.extend((module, manager, manager.elem_dict, manager.net_dict,
                        manager.module_dict, module.sig_sources_dict, module.passives_dict,
                        *manager.net_dict.values(), *module.sig_sources_dict.values(),
                        *module.passives_dict.values()))
        for net in manager.net_dict.values():
            if net.voltage is not None:
                memo[id(net.voltage)] = None
        for entry in manager.elem_dict.values():
            mutable.append(entry)
            if isinstance(entry, dict):
                mutable.append(entry['device'])
                pins = entry.get('pin_list')
                if pins:
                    mutable.extend((pins, *pins.values()))
        for _, value in _measurement_leaf_fields(module):
            variables.update((id(var), var) for var in _leaf_variables(value))
        for bench in module._tests.values():
            if bench is not test:
                # Preserve registry names for placement report-key qualification
                # without copying unrelated benches and their retained evidence.
                stub = object.__new__(type(bench))
                stub.__dict__['_metrics'] = []
                memo[id(bench)] = stub
    for name in ('_cache', '_sweep_table', '_metric_values', '_metrics', '_specs'):
        value = vars(test).get(name)
        if isinstance(value, (dict, list)):
            memo[id(value)] = type(value)()
    if vars(test).get('_mc_samples') is not None:
        memo[id(vars(test)['_mc_samples'])] = None
    for var in variables.values():
        memo[id(var)] = object.__new__(type(var))
    for var in variables.values():
        memo[id(var)].__dict__.update(deepcopy(vars(var), memo))

    detached = deepcopy((root, test, space), memo)
    if any(memo.get(id(item)) is None or memo[id(item)] is item
           for item in mutable if item is not None):
        raise EvidenceMismatchError('Optimizer circuit contains an undetached mutable object')
    # Preserve each role's identity links and refuse copy hooks that bypassed
    # the shared memo, even if they produced identical starting values.
    for module in modules.values():
        original = dict(_measurement_leaf_fields(module))
        copied = dict(_measurement_leaf_fields(memo[id(module)]))
        for field, value in original.items():
            before = [memo[id(var)] for var in _leaf_variables(value)]
            after = list(_leaf_variables(copied[field]))
            if len(before) != len(after) or any(a is not b for a, b in zip(before, after)):
                raise EvidenceMismatchError(f'Could not detach variable binding {field!r}')
    return detached


def _check_measurement_row(optimizer, metadata, row, load_structure):
    from silk.circuit.module_test import _configure_conditions, _planned_conditions
    from silk.exceptions import DatabaseCompatibilityError
    from silk.db.identity import describe_structure_difference
    from silk.db.structure_tracker import snapshot_structure
    from silk.circuit.modules_testbench import _walk_test_entries, _test_report_keys
    from silk.circuit.test_placement import ExecutionSelection, TestEvidence, _active
    from dataclasses import replace

    prefix = f"Stored run {row['id']} does not match the supplied circuit"
    if row['structure_hash'] is None:
        raise EvidenceMismatchError(f'{prefix}: run has no provable circuit fingerprint')
    alias, name, owner = row['test'], row['test_name'], row['owner_path']
    handle = optimizer.test if alias is None and optimizer._suite is None else (
        (optimizer._suite or {}).get(alias))
    if not optimizer._native_run(handle) or authored_test(handle).test_name != name:
        raise EvidenceMismatchError(f'{prefix}: missing test {alias or name!r}')
    binding = next((item for item in metadata['bindings']
                    if (item['test'], item['test_name'], item['owner_path']) == (alias, name, owner)), None)
    if binding is None:
        raise EvidenceMismatchError(f'{prefix}: missing starting binding for placement {owner!r}')
    changed_variables = optimizer.space._vars.keys() ^ set(metadata['variable_names'])
    if changed_variables:
        raise EvidenceMismatchError(f'{prefix}: changed design variable {min(changed_variables)!r}')

    def compare(circuit, scheme, digest):
        stored = load_structure(scheme, digest)
        current_scheme, current_digest, current = snapshot_structure(circuit)
        if (current_scheme, current_digest) != (scheme, digest):
            detail = describe_structure_difference(stored, current)
            raise EvidenceMismatchError(f'{prefix}: {detail}')

    original_test = authored_test(handle)
    original_root = handle._root() if isinstance(handle, SelectedTestbench) else original_test.module
    if original_root is None:
        raise EvidenceMismatchError(f'{prefix}: missing circuit root for placement {owner!r}')
    try:
        root, test, space = _detach_measurement_bindings(original_root, original_test, optimizer.space)
    except Exception as exc:
        detail = str(exc) if isinstance(exc, EvidenceMismatchError) else type(exc).__name__
        raise EvidenceMismatchError(f'{prefix}: cannot detach the circuit ({detail})') from exc

    selection = None
    if isinstance(handle, SelectedTestbench):
        entries = [entry for entry, _, _ in _walk_test_entries(root, recursive=True)]
        report_keys = _test_report_keys([(entry.report_key, entry.owner_path) for entry in entries])
        for entry, report_key in zip(entries, report_keys):
            if entry.test is test and entry.owner_path == owner and handle._owner_path == owner:
                entry = replace(entry, report_key=report_key)
                selection = ExecutionSelection(entry, TestEvidence())
                break
        if selection is None:
            raise EvidenceMismatchError(f'{prefix}: missing placement {owner!r} for {name!r}')

    token = _active.set((*_active.get(), selection)) if selection is not None else None
    try:
        if test.owner_path != owner or test.report_key != binding['report_key']:
            raise EvidenceMismatchError(f'{prefix}: changed placement {owner!r} for {name!r}')
        def restore(point):
            changed = space._vars.keys() ^ point.keys()
            if changed:
                raise EvidenceMismatchError(f'{prefix}: changed applied design variable {min(changed)!r}')
            for variable, value in point.items():
                # These values were already applied and can have exact scalar
                # types or an unset starting value. Do not project them again.
                space._vars[variable]._value = value

        restore(metadata['starting_params'])
        if selection is not None:
            compare(root, binding['placement_structure_scheme'], binding['placement_structure_hash'])
        starting = _measurement_starting_projection(test)
        actual = _measurement_variable_links(test, space, root, starting)
        expected = binding['variable_bindings']
        for role in sorted(expected.keys() | actual.keys()):
            if expected.get(role) != actual.get(role):
                raise EvidenceMismatchError(f'{prefix}: changed variable binding {role}')
        compare(starting, binding['starting_structure_scheme'], binding['starting_structure_hash'])
        restore(row['applied_params'])

        key = row['key'][0] if row['sample_index'] is not None else row['key']
        corner = key[0] if isinstance(key, tuple) else key
        plan = test._plan_runs(corner=corner, _deterministic=True, _allocate_output=False)
        planned = next((run for run in plan or () if run.key == key), None)
        if (plan is not None and planned is None) or (plan is None and isinstance(key, tuple)):
            raise EvidenceMismatchError(f'{prefix}: stored condition is missing from test {name!r}')
        if planned is not None and planned.supply_source != row['requested_conditions']['supply_source']:
            raise EvidenceMismatchError(f'{prefix}: changed supply source for test {name!r}')
        applied = {var.name: value for var, value in planned.variable_values} if planned else {}
        if dict(row['variables']) != applied:
            raise EvidenceMismatchError(f'{prefix}: changed condition variable bindings for {name!r}')
        with _planned_conditions(test, planned):
            _configure_conditions(test, test.netlist)
            compare(test.netlist, row['structure_scheme'], row['structure_hash'])
    except (EvidenceMismatchError, DatabaseCompatibilityError):
        raise
    except (CircuitError, SimulationError, ValueError, TypeError, KeyError) as exc:
        raise EvidenceMismatchError(
            f'{prefix}: cannot reconstruct the condition for test {name!r} ({type(exc).__name__})'
        ) from exc
    finally:
        if token is not None:
            _active.reset(token)
