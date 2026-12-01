"""
Tests for Optimizer — evaluation harness for circuit optimization.

All tests use mocked ModuleTestbench.run() so no ngspice is needed.
The mock lets each test control exactly what the simulation returns
(success with metrics, SimulationError, CircuitError, bad metric, etc.)
"""

from copy import deepcopy
from unittest.mock import Mock
import time
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from silk.circuit.variable import Variable
from silk.circuit.spec_report import SpecReport
from silk.optimize.parameter_space import VariableSpace
from silk.optimize.optimizer import Optimizer
from silk.exceptions import CircuitError, SimulationError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def space():
    """Two-variable bounded space."""
    w = Variable('w', value=1.0, bounds=(0.5, 20.0))
    l = Variable('l', value=0.15, bounds=(0.15, 1.0))
    return VariableSpace([w, l])


def _make_mock_test(return_value=None, side_effect=None):
    """Return a stub whose .run() either returns a value or raises."""
    class MockTest:
        def run(self, corner='tt'):
            if side_effect is not None:
                raise side_effect
            return return_value
    return MockTest()


def _success_test(gain=45.0, power=300.0):
    return _make_mock_test({'metrics': {'gain_dB': gain, 'power_uW': power}})


# ---------------------------------------------------------------------------
# Constructor and configuration
# ---------------------------------------------------------------------------

class TestCircuitOptimizerConfig:

    def test_construction(self, space):
        test = _success_test()
        opt = Optimizer(test, space)
        assert opt.space is space
        assert opt.test is test
        assert opt.history == []

    def test_add_objective_returns_self(self, space):
        opt = Optimizer(_success_test(), space)
        result = opt.add_objective('gain_dB', minimize=False)
        assert result is opt

    def test_add_constraint_returns_self(self, space):
        opt = Optimizer(_success_test(), space)
        result = opt.add_constraint('power_uW', max=500.0)
        assert result is opt

    def test_objectives_stored(self, space):
        opt = Optimizer(_success_test(), space)
        opt.add_objective('gain_dB', minimize=False)
        opt.add_objective('power_uW', minimize=True)
        assert 'gain_dB' in opt._objectives
        assert opt._objectives['gain_dB']['minimize'] is False
        assert opt._objectives['power_uW']['minimize'] is True

    def test_constraints_stored(self, space):
        opt = Optimizer(_success_test(), space)
        opt.add_constraint('gain_dB', min=40.0)
        opt.add_constraint('power_uW', max=500.0)
        assert opt._constraints['gain_dB']['min'] == 40.0
        assert opt._constraints['power_uW']['max'] == 500.0

    def test_chaining(self, space):
        opt = (Optimizer(_success_test(), space)
               .add_objective('gain_dB', minimize=False)
               .add_constraint('power_uW', max=500.0))
        assert 'gain_dB' in opt._objectives
        assert 'power_uW' in opt._constraints


# ---------------------------------------------------------------------------
# evaluate() — success path
# ---------------------------------------------------------------------------

class TestEvaluateSuccess:

    def test_returns_dict_with_required_keys(self, space):
        opt = Optimizer(_success_test(), space)
        rec = opt.evaluate({'w': 2.0, 'l': 0.3})
        for key in ('id', 'params', 'corner', 'status', 'metrics',
                    'feasible', 'error', 'error_type', 'timestamp'):
            assert key in rec, f"Missing key '{key}'"

    def test_success_status(self, space):
        opt = Optimizer(_success_test(), space)
        rec = opt.evaluate({'w': 2.0, 'l': 0.3})
        assert rec['status'] == 'success'

    def test_metrics_populated(self, space):
        opt = Optimizer(_success_test(gain=48.0, power=250.0), space)
        rec = opt.evaluate({'w': 2.0, 'l': 0.3})
        assert rec['metrics']['gain_dB'] == 48.0
        assert rec['metrics']['power_uW'] == 250.0

    def test_error_fields_none_on_success(self, space):
        opt = Optimizer(_success_test(), space)
        rec = opt.evaluate({'w': 2.0, 'l': 0.3})
        assert rec['error'] is None
        assert rec['error_type'] is None

    def test_id_increments(self, space):
        opt = Optimizer(_success_test(), space)
        r0 = opt.evaluate({'w': 1.0, 'l': 0.15})
        r1 = opt.evaluate({'w': 2.0, 'l': 0.3})
        assert r0['id'] == 0
        assert r1['id'] == 1

    def test_params_copied(self, space):
        opt = Optimizer(_success_test(), space)
        pt = {'w': 3.0, 'l': 0.5}
        rec = opt.evaluate(pt)
        assert rec['params'] == pt
        # Mutating the original should not affect the record
        pt['w'] = 999.0
        assert rec['params']['w'] == 3.0

    def test_added_to_history(self, space):
        opt = Optimizer(_success_test(), space)
        opt.evaluate({'w': 2.0, 'l': 0.3})
        assert len(opt.history) == 1

    def test_timestamp_is_recent(self, space):
        opt = Optimizer(_success_test(), space)
        before = time.time()
        rec = opt.evaluate({'w': 2.0, 'l': 0.3})
        after = time.time()
        assert before <= rec['timestamp'] <= after

    def test_corner_forwarded(self, space):
        received = {}
        class MockTest:
            def run(self, corner='tt'):
                received['corner'] = corner
                return {'metrics': {'gain_dB': 45.0}}
        opt = Optimizer(MockTest(), space)
        opt.evaluate({'w': 2.0, 'l': 0.3}, corner='ss')
        assert received['corner'] == 'ss'


# ---------------------------------------------------------------------------
# evaluate() — feasibility
# ---------------------------------------------------------------------------

class TestEvaluateFeasibility:

    def test_feasible_when_no_constraints(self, space):
        opt = Optimizer(_success_test(), space)
        rec = opt.evaluate({'w': 2.0, 'l': 0.3})
        assert rec['feasible'] is True

    def test_feasible_true_when_constraint_met(self, space):
        opt = Optimizer(_success_test(gain=48.0, power=250.0), space)
        opt.add_constraint('gain_dB', min=40.0)
        opt.add_constraint('power_uW', max=500.0)
        rec = opt.evaluate({'w': 2.0, 'l': 0.3})
        assert rec['feasible'] is True

    def test_feasible_false_when_constraint_violated(self, space):
        opt = Optimizer(_success_test(gain=35.0, power=250.0), space)
        opt.add_constraint('gain_dB', min=40.0)
        rec = opt.evaluate({'w': 2.0, 'l': 0.3})
        assert rec['feasible'] is False

    def test_feasible_false_when_max_exceeded(self, space):
        opt = Optimizer(_success_test(power=800.0), space)
        opt.add_constraint('power_uW', max=500.0)
        rec = opt.evaluate({'w': 2.0, 'l': 0.3})
        assert rec['feasible'] is False

    def test_feasible_none_on_failure(self, space):
        opt = Optimizer(
            _make_mock_test(side_effect=SimulationError('ngspice failed')),
            space
        )
        rec = opt.evaluate({'w': 2.0, 'l': 0.3})
        assert rec['feasible'] is None


# ---------------------------------------------------------------------------
# evaluate() — failure paths
# ---------------------------------------------------------------------------

class TestEvaluateFailures:

    def test_simulation_failure_status(self, space):
        opt = Optimizer(
            _make_mock_test(side_effect=SimulationError('ngspice exit 1')),
            space
        )
        rec = opt.evaluate({'w': 2.0, 'l': 0.3})
        assert rec['status'] == 'simulation_failure'
        assert rec['error_type'] == 'SimulationError'
        assert 'ngspice exit 1' in rec['error']

    def test_netlist_error_status(self, space):
        opt = Optimizer(
            _make_mock_test(side_effect=CircuitError('bad net')),
            space
        )
        rec = opt.evaluate({'w': 2.0, 'l': 0.3})
        assert rec['status'] == 'netlist_error'
        assert rec['error_type'] == 'CircuitError'

    def test_parameter_error_unknown_variable(self, space):
        opt = Optimizer(_success_test(), space)
        rec = opt.evaluate({'unknown_var': 1.0})
        assert rec['status'] == 'parameter_error'
        assert rec['error_type'] in ('KeyError', 'ValueError')

    def test_metric_error_status(self, space):
        """ModuleTestbench stores 'Error: ...' strings for failed extractors."""
        bad_metrics = {'metrics': {'gain_dB': 'Error: signal not found', 'power_uW': 200.0}}
        opt = Optimizer(_make_mock_test(bad_metrics), space)
        rec = opt.evaluate({'w': 2.0, 'l': 0.3})
        assert rec['status'] == 'metric_error'
        assert rec['error_type'] == 'MetricExtractionError'
        assert 'gain_dB' in rec['error']

    def test_unexpected_error_status(self, space):
        opt = Optimizer(
            _make_mock_test(side_effect=RuntimeError('unexpected')),
            space
        )
        rec = opt.evaluate({'w': 2.0, 'l': 0.3})
        assert rec['status'] == 'unexpected_error'
        assert rec['error_type'] == 'RuntimeError'

    def test_failure_still_logged_to_history(self, space):
        opt = Optimizer(
            _make_mock_test(side_effect=SimulationError('fail')),
            space
        )
        opt.evaluate({'w': 2.0, 'l': 0.3})
        assert len(opt.history) == 1
        assert opt.history[0]['status'] == 'simulation_failure'

    def test_different_failures_have_distinct_status_tags(self, space):
        """Different error types produce different status values."""
        statuses = set()
        for exc in [SimulationError('sim'), CircuitError('netlist'),
                    RuntimeError('other')]:
            opt = Optimizer(_make_mock_test(side_effect=exc), space)
            rec = opt.evaluate({'w': 2.0, 'l': 0.3})
            statuses.add(rec['status'])
        assert len(statuses) == 3, f"Expected 3 distinct statuses, got: {statuses}"


# ---------------------------------------------------------------------------
# Real SpecReport results and the legacy dictionary contract
# ---------------------------------------------------------------------------

class TestReportResults:

    @pytest.mark.parametrize(
        ('gain', 'minimum', 'spec_target', 'feasible'),
        [(45.0, None, 50.0, True), (45.0, 40.0, 50.0, True),
         (35.0, 40.0, 30.0, False)],
    )
    def test_report_matches_legacy_dict(
        self, space, gain, minimum, spec_target, feasible
    ):
        report = SpecReport('ac', 'amp', {'gain_dB': gain})
        report.check('design gain', 'gain_dB', '>', spec_target)
        assert report.passed == (gain > spec_target)
        records = []
        for result in (report, {'metrics': dict(report.metrics)}):
            opt = Optimizer(_make_mock_test(result), space)
            opt.add_objective('gain_dB', maximize=True)
            if minimum is not None:
                opt.add_constraint('gain_dB', min=minimum)
            rec = opt.evaluate({'w': 2.0, 'l': 0.3})
            assert rec['status'] == 'success'
            assert rec['metrics'] == {'gain_dB': gain}
            assert rec['feasible'] is feasible
            assert opt.history == [rec]
            assert opt.successes == [rec]
            assert opt.failures == []
            assert opt.best is (rec if feasible else None)
            records.append({k: v for k, v in rec.items() if k != 'timestamp'})
        assert records[0] == records[1]

    def test_applies_and_runs_once_without_mutating_report(self, monkeypatch):
        from silk.db.context import build_characterization_context

        width = Variable('w', value=1.0, bounds=(0.5, 20.0))
        space = VariableSpace([width])
        apply = Mock(wraps=space.apply)
        monkeypatch.setattr(space, 'apply', apply)
        context = build_characterization_context(
            owner_path='$/amp', test_name='ac', parameters={'load': 1e-12},
            corner='ss', temperature=85.0, voltage=1.62,
        )
        report = SpecReport(
            'ac', 'amp', {'gain_dB': 45.0}, owner_path='$/amp',
            parameters={'load': 1e-12}, characterization_context=context,
            corner='ss',
        )
        report.check('gain', 'gain_dB', '>', 40.0,
                     spec_key='gain', owner_path='$/amp')
        report.storage = {'metrics_stored': 1, 'cached': False}
        original_state = deepcopy(vars(report))
        original_metrics = report.metrics

        def run(*, corner):
            assert width.value == 2.0
            return report

        test = Mock(run=Mock(side_effect=run))
        opt = Optimizer(test, space)
        rec = opt.evaluate({'w': 2.0}, corner='ss')

        assert rec['status'] == 'success'
        assert rec['corner'] == 'ss'
        apply.assert_called_once_with({'w': 2.0})
        test.run.assert_called_once_with(corner='ss')
        assert opt.history == [rec]
        assert vars(report) == original_state
        assert report.metrics is original_metrics
        assert report.characterization_context is context

    @pytest.mark.parametrize('report_result', [True, False])
    def test_extractor_error_is_logged_once(self, space, report_result):
        metrics = {'gain_dB': 'Error: signal not found', 'power_uW': 200.0}
        result = (SpecReport('ac', 'amp', metrics) if report_result
                  else {'metrics': metrics})
        test = Mock(run=Mock(return_value=result))
        opt = Optimizer(test, space)
        opt.add_objective('power_uW', minimize=True)
        rec = opt.evaluate({'w': 2.0, 'l': 0.3}, corner='ff')

        assert rec['status'] == 'metric_error'
        assert rec['metrics'] == metrics
        assert rec['feasible'] is None
        assert rec['error_type'] == 'MetricExtractionError'
        assert rec['error'] == 'gain_dB: Error: signal not found'
        assert opt.history == opt.failures == [rec]
        assert opt.best is None
        test.run.assert_called_once_with(corner='ff')

    @pytest.mark.parametrize('result', [None, object(), [], 'unsupported', {}])
    def test_unsupported_result_is_logged_as_unexpected_error(self, space, result):
        test = Mock(run=Mock(return_value=result))
        opt = Optimizer(test, space)
        rec = opt.evaluate({'w': 2.0, 'l': 0.3})

        assert rec['status'] == 'unexpected_error'
        assert rec['metrics'] is None
        assert rec['feasible'] is None
        assert rec['error_type'] in ('TypeError', 'KeyError')
        assert rec['error']
        assert opt.history == opt.failures == [rec]
        assert opt.best is None
        test.run.assert_called_once_with(corner='tt')


# ---------------------------------------------------------------------------
# sweep()
# ---------------------------------------------------------------------------

class TestSweep:

    def test_sweep_returns_n_records(self, space):
        opt = Optimizer(_success_test(), space)
        records = opt.sweep(n=5, method='random')
        assert len(records) == 5

    def test_sweep_appends_to_history(self, space):
        opt = Optimizer(_success_test(), space)
        opt.sweep(n=4, method='random')
        assert len(opt.history) == 4

    def test_sweep_continues_through_failures(self, space):
        """All 5 points are evaluated even when all fail."""
        opt = Optimizer(
            _make_mock_test(side_effect=SimulationError('fail')),
            space
        )
        records = opt.sweep(n=5, method='random')
        assert len(records) == 5
        assert all(r['status'] == 'simulation_failure' for r in records)

    def test_sweep_max_failures_stops_early(self, space):
        """sweep stops after max_failures failures."""
        opt = Optimizer(
            _make_mock_test(side_effect=SimulationError('fail')),
            space
        )
        records = opt.sweep(n=10, method='random', max_failures=3)
        assert len(records) == 3
        assert all(r['status'] == 'simulation_failure' for r in records)

    def test_sweep_max_failures_none_runs_all(self, space):
        """max_failures=None (default) runs all points regardless of failures."""
        opt = Optimizer(
            _make_mock_test(side_effect=SimulationError('fail')),
            space
        )
        records = opt.sweep(n=8, method='random', max_failures=None)
        assert len(records) == 8

    def test_sweep_mixed_results_counted_correctly(self, space):
        """max_failures only counts failures, not successes."""
        call_count = {'n': 0}
        class AlternatingTest:
            def run(self, corner='tt'):
                call_count['n'] += 1
                if call_count['n'] % 2 == 0:
                    raise SimulationError('fail')
                return {'metrics': {'gain_dB': 45.0}}

        opt = Optimizer(AlternatingTest(), space)
        # max_failures=2: should stop after 2 failures (at calls 2 and 4)
        records = opt.sweep(n=10, method='random', max_failures=2)
        failures = [r for r in records if r['status'] != 'success']
        assert len(failures) == 2

    def test_sweep_returns_subset_of_history(self, space):
        """Records returned by sweep are in history."""
        opt = Optimizer(_success_test(), space)
        opt.evaluate({'w': 1.0, 'l': 0.15})  # pre-existing
        sweep_records = opt.sweep(n=3, method='random')
        assert len(opt.history) == 4
        for r in sweep_records:
            assert r in opt.history


# ---------------------------------------------------------------------------
# History accessors and summary
# ---------------------------------------------------------------------------

class TestHistoryAccessors:

    def _populated_opt(self, space):
        call_count = {'n': 0}
        class MixedTest:
            def run(self, corner='tt'):
                call_count['n'] += 1
                if call_count['n'] == 2:
                    raise SimulationError('fail')
                return {'metrics': {'gain_dB': 45.0, 'power_uW': 200.0}}
        opt = Optimizer(MixedTest(), space)
        opt.add_constraint('gain_dB', min=40.0)
        opt.sweep(n=4, method='random')
        return opt

    def test_successes_property(self, space):
        opt = self._populated_opt(space)
        assert all(r['status'] == 'success' for r in opt.successes)

    def test_failures_property(self, space):
        opt = self._populated_opt(space)
        assert all(r['status'] != 'success' for r in opt.failures)

    def test_successes_and_failures_partition_history(self, space):
        opt = self._populated_opt(space)
        assert len(opt.successes) + len(opt.failures) == len(opt.history)

    def test_summary_keys(self, space):
        opt = self._populated_opt(space)
        s = opt.summary()
        assert 'total_evaluations' in s
        assert 'by_status' in s
        assert 'feasible_count' in s
        assert 'best' in s

    def test_summary_total_correct(self, space):
        opt = self._populated_opt(space)
        assert opt.summary()['total_evaluations'] == 4

    def test_summary_by_status_counts(self, space):
        opt = self._populated_opt(space)
        s = opt.summary()
        assert s['by_status'].get('success', 0) == 3
        assert s['by_status'].get('simulation_failure', 0) == 1


# ---------------------------------------------------------------------------
# best property
# ---------------------------------------------------------------------------

class TestBestProperty:

    def test_best_none_with_no_objectives(self, space):
        opt = Optimizer(_success_test(), space)
        opt.sweep(n=3, method='random')
        assert opt.best is None

    def test_best_none_with_no_successes(self, space):
        opt = Optimizer(
            _make_mock_test(side_effect=SimulationError('fail')), space
        )
        opt.add_objective('gain_dB', minimize=False)
        opt.sweep(n=3, method='random')
        assert opt.best is None

    def test_best_maximize_selects_highest(self, space):
        results = iter([
            {'metrics': {'gain_dB': 40.0}},
            {'metrics': {'gain_dB': 55.0}},
            {'metrics': {'gain_dB': 48.0}},
        ])
        class SeqTest:
            def run(self, corner='tt'):
                return next(results)
        opt = Optimizer(SeqTest(), space)
        opt.add_objective('gain_dB', minimize=False)
        opt.sweep(n=3, method='random')
        assert opt.best['metrics']['gain_dB'] == 55.0

    def test_best_minimize_selects_lowest(self, space):
        results = iter([
            {'metrics': {'power_uW': 300.0}},
            {'metrics': {'power_uW': 150.0}},
            {'metrics': {'power_uW': 250.0}},
        ])
        class SeqTest:
            def run(self, corner='tt'):
                return next(results)
        opt = Optimizer(SeqTest(), space)
        opt.add_objective('power_uW', minimize=True)
        opt.sweep(n=3, method='random')
        assert opt.best['metrics']['power_uW'] == 150.0

    def test_best_only_from_feasible(self, space):
        """best ignores infeasible successes."""
        results = iter([
            {'metrics': {'gain_dB': 60.0, 'power_uW': 800.0}},  # infeasible
            {'metrics': {'gain_dB': 48.0, 'power_uW': 200.0}},  # feasible
        ])
        class SeqTest:
            def run(self, corner='tt'):
                return next(results)
        opt = Optimizer(SeqTest(), space)
        opt.add_objective('gain_dB', minimize=False)
        opt.add_constraint('power_uW', max=500.0)
        opt.sweep(n=2, method='random')
        assert opt.best['metrics']['gain_dB'] == 48.0


# ---------------------------------------------------------------------------
# summary()['objectives'], history and VariableSpace.variables()
# ---------------------------------------------------------------------------

class TestObservation:

    def test_summary_objectives_in_declaration_order(self, space):
        opt = Optimizer(_success_test(), space)
        opt.add_objective('power_uW', minimize=True)
        opt.add_objective('gain_dB', minimize=False)
        assert opt.summary()['objectives'] == [
            {'name': 'power_uW', 'goal': 'minimize', 'value_source': 'metric',
             'reduction': 'worst', 'weight': 1.0},
            {'name': 'gain_dB', 'goal': 'maximize', 'value_source': 'metric',
             'reduction': 'worst', 'weight': 1.0},
        ]

    def test_summary_objectives_empty_by_default(self, space):
        opt = Optimizer(_success_test(), space)
        assert opt.summary()['objectives'] == []

    def test_history_records_have_core_keys(self, space):
        opt = Optimizer(_success_test(), space)
        opt.sweep(n=2, method='random')
        assert len(opt.history) == 2
        for rec in opt.history:
            for k in ('id', 'params', 'corner', 'status', 'metrics', 'feasible'):
                assert k in rec

    def test_space_variables_expose_bounds(self, space):
        got = space.variables()
        assert list(got) == space.names
        assert got['w'].bounds == (0.5, 20.0)

    def test_space_variables_is_new_dict_with_same_objects(self, space):
        got = space.variables()
        got.clear()
        again = space.variables()
        assert list(again) == space.names
        assert all(again[n] is space._vars[n] for n in space.names)

    def test_space_variables_accepted_by_add_objective_and_constraint(self, space):
        opt = Optimizer(_success_test(), space)
        var = space.variables()['w']
        opt.add_objective(var).add_constraint(var, max=10.0)
        assert opt.summary()['objectives'][0]['value_source'] == 'variable'

    def test_space_key_may_differ_from_variable_name(self):
        from silk.circuit.variable import Variable
        var = Variable('real_name', bounds=(1, 2))
        sp = VariableSpace({'key': var})
        assert sp.variables() == {'key': var}
        assert sp.variables()['key'] is var

    def test_successes_exclude_failures(self, space):
        call_count = {'n': 0}
        class MixedTest:
            def run(self, corner='tt'):
                call_count['n'] += 1
                if call_count['n'] == 2:
                    raise SimulationError('fail')
                return {'metrics': {'gain_dB': 45.0}}
        opt = Optimizer(MixedTest(), space)
        opt.add_objective('gain_dB', minimize=False)
        opt.sweep(n=4, method='random')
        assert len(opt.successes) == 3  # 4 total - 1 failure


# ---------------------------------------------------------------------------
# Public export
# ---------------------------------------------------------------------------

class TestPublicExport:

    def test_importable_from_package(self):
        from silk.optimize import Optimizer as CO
        assert CO is Optimizer

    def test_importable_from_core(self):
        from silk.optimize.optimizer import Optimizer as CO
        assert CO is Optimizer


def test_weighted_best_and_unweighted_pareto(space):
    opt = Optimizer(_success_test(10, 8), space)
    opt.add_objective('gain_dB', maximize=True)
    opt.add_objective('power_uW')
    a = opt.evaluate({})
    opt.test = _success_test(8, 2)
    b = opt.evaluate({})
    assert opt.best is b
    opt.add_objective('gain_dB', maximize=True, weight=4)
    assert opt.best is a
    assert opt.pareto[0] is a
    assert opt.pareto[1] is b


def test_evaluate_custom_workers(space):
    opt = Optimizer(_success_test(), space)
    assert opt.evaluate({}, n_workers=1)['corner'] == 'tt'
    assert opt.evaluate({}, corner=None, n_workers=1)['corner'] is None
    with pytest.raises(TypeError, match='cannot be split'):
        opt.evaluate({'w': 2}, n_workers=2)
    assert space._vars['w'].value == 1


def test_pareto_without_objectives(space):
    opt = Optimizer(_success_test(), space)
    opt.evaluate({})
    assert opt.pareto == []


@pytest.mark.parametrize('weight', [
    True, '4', 1j, 0, -1, float('nan'), float('inf'), 10**400,
])
def test_invalid_objective_weight_preserves_declaration(space, weight):
    opt = Optimizer(_success_test(), space).add_objective('gain_dB')
    declaration = opt.summary()['objectives']
    with pytest.raises(ValueError, match="'gain_dB' weight"):
        opt.add_objective('gain_dB', maximize=True, weight=weight)
    assert opt.summary()['objectives'] == declaration


def test_pareto_keeps_equal_vectors_and_excludes_dominated_records(space):
    import numpy as np

    opt = Optimizer(_success_test(10, 2), space)
    opt.add_objective('gain_dB', maximize=True, weight=np.int64(2))
    opt.add_objective('power_uW', weight=np.float32(1.5))
    first = opt.evaluate({})
    tied = opt.evaluate({})
    opt.test = _success_test(9, 2)
    opt.evaluate({})
    assert opt.best is first
    assert opt.pareto == [first, tied]
    assert opt.pareto[1] is tied
    with pytest.raises(ValueError, match="'gain_dB' reduction"):
        opt.add_objective('gain_dB', reduction='median')
    opt.add_objective('gain_dB', maximize=True, reduction='mean')
    assert [item['name'] for item in opt.summary()['objectives']] == ['gain_dB', 'power_uW']


@pytest.mark.parametrize(('mapping', 'error'), [
    ({}, ValueError), ({' ': None}, ValueError),
    ({1: None}, TypeError), ({'native': object()}, TypeError),
])
def test_suite_mapping_admission(space, mapping, error):
    with pytest.raises(error):
        Optimizer(mapping, space)


def test_suite_qualifies_targets_and_copies_entries(space, monkeypatch):
    from silk.circuit.module_test import ModuleTestbench

    def run(test, *, corner, n_workers, run_label):
        calls.append((test, corner, n_workers, run_label))
        return SpecReport('test', 'dut', {'w': 6}, corner=corner)

    monkeypatch.setattr(ModuleTestbench, 'run', run)
    bench = object.__new__(ModuleTestbench)
    bench._run_declarations = lambda: (None, None)
    bench._condition_axes = lambda: {}
    bench._has_condition_grid = lambda: False
    bench._effective_simulator = lambda: 'ngspice'
    bench.netlist = None
    bench.test_name = 'test'
    bench.module = Mock(module_name='dut')
    mapping = {'a/b': bench}
    opt = Optimizer(mapping, space)
    mapping.clear()
    calls = []
    with pytest.raises(ValueError, match='a/b'):
        opt.add_objective('w')
    opt.add_objective('w', test='a/b').add_objective(space._vars['w'])
    record = opt.evaluate({'w': 2, 'l': 0.3})
    assert calls == [(bench, 'tt', 1, 'point_0_test_0')]
    assert record['metrics'] is None
    assert record['verification']['complete']
    assert [(obj['test'], obj['value']) for obj in record['objectives']] == [
        ('a/b', 6), (None, 2)]
    assert opt.best is record


def test_suite_additive_plans_and_weighted_ranking(tmp_path, monkeypatch, space):
    from silk.circuit.spec_report import CornerResults
    from tests.test_run_split import _replacement_bench

    left = _replacement_bench(tmp_path / 'left')
    right = _replacement_bench(tmp_path / 'right')
    left.set_temperatures([10, 20, 30])
    right.set_temperatures([20, 30])
    calls = []
    original_apply = space.apply

    def apply(point):
        calls.append(('apply', point['w']))
        original_apply(point)

    def simulate(alias):
        def run_plan(planned, **kwargs):
            w = space._vars['w'].value
            calls.extend((alias, run.key) for run in planned)
            baseline = (1 if w == 1 else 4) if alias == 'a.b' else (8 if w == 1 else 4)
            reports = {}
            for run in planned:
                loss = baseline + (run.temperature - 30) / 10
                reports[run.key] = SpecReport('op', 'amp', {
                    'gain': 10, 'loss': loss, 'b.loss': loss, 'diagnostic': run.temperature})
            return CornerResults(reports)

        return run_plan

    monkeypatch.setattr(space, 'apply', apply)
    monkeypatch.setattr(left, '_run_plan', simulate('a.b'))
    monkeypatch.setattr(right, '_run_plan', simulate('a'))
    opt = Optimizer({'a.b': left, 'a': right}, space)
    opt.add_objective('loss', test='a.b').add_objective('b.loss', test='a')
    opt.add_objective('diagnostic', test='a.b', reduction='mean')
    opt.add_objective('diagnostic', test='a', maximize=True)
    p = opt.evaluate({'w': 1})
    frozen = deepcopy(p)
    q = opt.evaluate({'w': 2})
    assert p == frozen
    assert [row['test'] for row in p['conditions']] == ['a.b'] * 3 + ['a'] * 2
    assert calls == [('apply', 1), *[(r['test'], r['key']) for r in p['conditions']],
                     ('apply', 2), *[(r['test'], r['key']) for r in q['conditions']]]
    assert p['coverage']['executed'] == q['coverage']['executed'] == 5
    assert [o['value'] for o in p['objectives']] == [1, 8, 20, 20]
    assert p['objectives'][0]['condition'] == {'test': 'a.b', 'key': p['conditions'][2]['key']}
    assert p['objectives'][3]['condition'] == {'test': 'a', 'key': p['conditions'][3]['key']}
    assert opt.best is q and opt.pareto == [p, q]
    opt.add_objective('loss', test='a.b', weight=3)
    assert opt.best is p and opt.pareto == [p, q]
    assert [item['test'] for item in opt.summary()['objectives']] == ['a.b', 'a', 'a.b', 'a']
    assert opt.summary()['total_evaluations'] == 2
    tie = opt.evaluate({'w': 2})
    assert opt.best is p and opt.pareto == [p, q, tie]
    right.set_temperatures([20])
    assert opt.best is None and opt.pareto == []


def test_preview_counts_suite_and_refuses_before_applying(tmp_path, space, monkeypatch):
    from tests.test_run_split import _replacement_bench

    left = _replacement_bench(tmp_path / 'left')
    right = _replacement_bench(tmp_path / 'right')
    left.set_temperatures([10, 20])
    right.set_temperatures([10, 20, 30])
    optimizer = Optimizer({'left': left, 'right': right}, space)
    before = set(tmp_path.rglob('*'))
    monkeypatch.setattr(space, 'apply', Mock(side_effect=AssertionError('applied')))
    budget = optimizer.preview(2, max_runs=9)
    assert budget['candidates'] == 2
    assert budget['runs'] == budget['required_runs'] == 10
    assert budget['fits'] is False
    assert [test['runs_per_candidate'] for test in budget['tests']] == [2, 3]
    with pytest.raises(ValueError, match='10 required'):
        optimizer.sweep(2, max_runs=9)
    assert set(tmp_path.rglob('*')) == before
    assert optimizer.history == []


def test_worst_first_dispatches_by_history_and_collects_canonically(tmp_path, space, monkeypatch):
    from tests.test_run_split import _replacement_bench

    bench = _replacement_bench(tmp_path)
    bench.set_temperatures([10, 20, 30])
    optimizer = Optimizer(bench, space)
    optimizer.add_objective('loss')
    dispatched = []

    def prepare(planned, **kwargs):
        dispatched.extend(run.temperature for run in planned)
        return ({run.key: SpecReport('op', 'amp', {'loss': run.temperature})
                 for run in planned}, {})

    monkeypatch.setattr(bench, '_prepare_plan', prepare)
    initial = optimizer.evaluate({'w': 1})
    assert dispatched == [10, 20, 30]
    dispatched.clear()
    record = optimizer.evaluate({'w': 2}, sampling='worst_first', max_runs=3)
    assert dispatched == [30, 10, 20]
    assert [row['key'] for row in record['conditions']] == [
        row['key'] for row in initial['conditions']]
    order, = record['scheduling']['orders']
    assert order['ordered'] == [order['canonical'][2], *order['canonical'][:2]]
    assert order['submitted'] == []  # The prepared reports are cache hits.
    assert record['verification']['complete']


@pytest.mark.parametrize('options', [
    {'sampling': 'unknown'}, {'sampling': True}, {'sampling': lambda: None},
    {'max_runs': True}, {'max_runs': 1.0}, {'max_runs': -1}, {'max_runs': '1'},
])
def test_optimizer_cost_options_reject_before_sampling(space, monkeypatch, options):
    optimizer = Optimizer(Mock(), space)
    sampler = Mock(side_effect=AssertionError('sampled'))
    monkeypatch.setattr(space, 'sample', sampler)
    error_type = TypeError if callable(options.get('sampling')) else ValueError
    with pytest.raises(error_type):
        optimizer.preview(**options)
    with pytest.raises(error_type):
        optimizer.sweep(1, **options)
    with pytest.raises(error_type):
        optimizer.evaluate({'w': 1}, **options)
    assert not sampler.called and not optimizer.history


def test_optimizer_preview_uses_actual_custom_sampler_size(space, monkeypatch):
    from silk.exceptions import NotSupportedError

    bench = Mock()
    bench.run.return_value = {'metrics': {'gain': 2}}
    opt = Optimizer(bench, space)
    sample = Mock(return_value=[{'w': 1}, {'w': 2}])
    monkeypatch.setattr(space, 'sample', sample)
    cost = opt.preview(n=7, max_runs=2)
    assert cost['candidates'] == 2
    assert cost['runs'] is cost['required_runs'] is cost['fits'] is None
    assert cost['tests'][0]['kind'] == 'custom'
    assert cost['tests'][0]['run_keys'] is None
    with pytest.raises(NotSupportedError, match='physical run count cannot be bounded'):
        opt.sweep(7, max_runs=2)
    assert sample.call_count == 2 and not bench.run.called
    records = opt.sweep(7)
    assert sample.call_count == 3 and len(records) == 2
    assert all(len(record) == 11 for record in records)

    sample.return_value = []
    cost = opt.preview(n=7, max_runs=0)
    assert cost['required_runs'] == 0 and cost['fits'] is True
    assert opt.sweep(7, max_runs=0) == []


def test_optimizer_budget_rejects_later_changed_inventory(tmp_path, space, monkeypatch):
    from silk.exceptions import SimulationConfigurationError
    from tests.test_run_split import _replacement_bench

    bench = _replacement_bench(tmp_path)
    bench.set_temperatures([10, 20])
    optimizer = Optimizer(bench, space)
    apply = space.apply
    dispatched = []

    def change_after_apply(point):
        apply(point)
        if point['w'] == 2:
            bench.set_temperatures([10, 30])

    def prepare(planned, **kwargs):
        dispatched.append([run.temperature for run in planned])
        return ({run.key: SpecReport('op', 'amp', {'loss': run.temperature})
                 for run in planned}, {})

    monkeypatch.setattr(space, 'sample', lambda *args, **kwargs: [{'w': 1}, {'w': 2}])
    monkeypatch.setattr(space, 'apply', change_after_apply)
    monkeypatch.setattr(bench, '_prepare_plan', prepare)
    with pytest.raises(SimulationConfigurationError, match='inventory.*changed'):
        optimizer.sweep(2, max_runs=4)
    assert dispatched == [[10, 20]]
    record, = optimizer.history
    assert record['verification']['complete']
    assert record['scheduling']['budget']['call_required_runs'] == 4


def test_optimizer_prioritizes_failure_then_extrema_then_slack(tmp_path, space, monkeypatch):
    from tests.test_run_split import _replacement_bench

    bench = _replacement_bench(tmp_path)
    bench.set_temperatures([10, 20, 30, 40])
    optimizer = Optimizer(bench, space)
    optimizer.add_objective('quality', maximize=True).add_objective('delay')
    optimizer.add_constraint('margin', min=0)
    metrics = {10: (10, 2, 3), 20: (8, 2, 5), 30: (10, 4, 2)}
    dispatched = []

    def prepare(planned, **kwargs):
        reports, failures = {}, {}
        for run in planned:
            dispatched.append(run.temperature)
            if run.temperature == 40:
                failures[run.key] = 'simulator failed'
                continue
            quality, delay, margin = metrics[run.temperature]
            reports[run.key] = SpecReport(
                'op', 'amp', {'gain': 10, 'quality': quality, 'delay': delay, 'margin': margin})
        return reports, failures

    monkeypatch.setattr(bench, '_prepare_plan', prepare)
    optimizer.evaluate({'w': 1})
    assert dispatched == [10, 20, 30, 40]
    dispatched.clear()
    record = optimizer.evaluate({'w': 2}, sampling='worst_first')
    assert dispatched == [40, 30, 20, 10]
    assert record['coverage']['executed'] == 4
    assert record['coverage']['failed'] == 1
    assert optimizer.best is None and optimizer.pareto == []
    dispatched.clear()
    optimizer.add_constraint('margin', min=1)
    optimizer.evaluate({'w': 3}, sampling='worst_first')
    assert dispatched == [10, 20, 30, 40]


def test_preview_uses_categorical_and_grouped_grid_cardinality(tmp_path):
    from tests.test_run_split import _replacement_bench

    bench = _replacement_bench(tmp_path)
    category = Variable('category', 'a', var_type='categorical', categories=['a', 'b'])
    width = Variable('width', 1, bounds=(1, 2))
    plain = Optimizer(bench, VariableSpace([category, width]))
    grouped = Optimizer(bench, VariableSpace([category, width], groups=[[category, width]]))
    single = plain.preview(1, method='grid', corner='ff')
    assert single['candidates'] == single['required_runs'] == 2
    assert single['tests'][0]['condition_keys'] == ['ff']
    assert plain.preview(2, method='grid')['required_runs'] == 4
    assert grouped.preview(2, method='grid')['required_runs'] == 2
    assert plain.preview(0, max_runs=0)['fits'] is True
    single['tests'][0]['condition_keys'].append('ss')
    assert plain.preview(1, method='grid', corner='ff')['tests'][0]['condition_keys'] == ['ff']


def test_preview_counts_declarations_after_custom_sampling(tmp_path, space, monkeypatch):
    from tests.test_run_split import _replacement_bench

    bench = _replacement_bench(tmp_path)
    optimizer = Optimizer(bench, space)

    def declare_grid(*args, **kwargs):
        bench.set_temperatures([10, 20])
        return [{'w': 2}]

    sampler = Mock(side_effect=declare_grid)
    monkeypatch.setattr(space, 'sample', sampler)
    monkeypatch.setattr(space, 'apply', Mock(side_effect=AssertionError('applied')))
    assert optimizer.preview(max_runs=1)['required_runs'] == 2
    bench.set_temperatures(None)
    with pytest.raises(ValueError, match='2 required'):
        optimizer.sweep(1, max_runs=1)
    assert sampler.call_count == 2 and not optimizer.history


def test_suite_learns_distinct_alias_orders_and_keeps_canonical_ties(
        tmp_path, space, monkeypatch):
    from tests.test_run_split import _replacement_bench

    left = _replacement_bench(tmp_path / 'left').set_temperatures([10, 20])
    right = _replacement_bench(tmp_path / 'right').set_temperatures([10, 20])
    optimizer = Optimizer({'a.b': left, 'a': right}, space)
    optimizer.add_objective('loss', test='a.b').add_objective('b.loss', test='a')
    dispatched = []

    def register(bench, alias, metric, initial_sign):
        def prepare(planned, **kwargs):
            design = space._vars['w'].value
            sign = initial_sign if design == 1 else -initial_sign
            dispatched.append((alias, [run.temperature for run in planned]))
            return ({run.key: SpecReport('op', 'amp', {'gain': 10, metric: sign * run.temperature})
                     for run in planned}, {})
        monkeypatch.setattr(bench, '_prepare_plan', prepare)

    register(left, 'a.b', 'loss', 1)
    register(right, 'a', 'b.loss', -1)
    optimizer.evaluate({'w': 1})
    assert dispatched == [('a.b', [10, 20]), ('a', [10, 20])]
    dispatched.clear()
    record = optimizer.evaluate({'w': 2}, sampling='worst_first')
    assert dispatched == [('a.b', [20, 10]), ('a', [10, 20])]
    assert [(row['test'], row['temperature']) for row in record['conditions']] == [
        ('a.b', 10), ('a.b', 20), ('a', 10), ('a', 20)]
    dispatched.clear()
    optimizer.evaluate({'w': 3}, sampling='worst_first')
    assert dispatched == [('a.b', [10, 20]), ('a', [10, 20])]


def test_optimizer_order_does_not_escape_into_nested_or_later_runs(tmp_path, space, monkeypatch):
    from silk.exceptions import SimulationError
    from tests.test_run_split import _replacement_bench

    bench = _replacement_bench(tmp_path).set_temperatures([10, 20])
    optimizer = Optimizer(bench, space).add_objective('loss')
    orders = []
    nested = abort = False

    def prepare(planned, **kwargs):
        nonlocal nested
        orders.append([run.temperature for run in planned])
        if nested:
            nested = False
            bench.run()
        if abort:
            raise SimulationError('no outcome evidence')
        return ({run.key: SpecReport('op', 'amp', {'gain': 10, 'loss': run.temperature})
                 for run in planned}, {})

    monkeypatch.setattr(bench, '_prepare_plan', prepare)
    optimizer.evaluate({'w': 1})
    nested = True
    optimizer.evaluate({'w': 2}, sampling='worst_first')
    assert orders == [[10, 20], [20, 10], [10, 20]]
    abort = True
    failed = optimizer.evaluate({'w': 3}, sampling='worst_first')
    assert failed['scheduling']['orders'][0]['submitted'] is None
    assert failed['scheduling']['orders'][0]['rerun'] is None
    abort = False
    bench.run()
    assert orders[-2:] == [[20, 10], [10, 20]]


@pytest.mark.parametrize(('readings', 'limit', 'expected_order'), [
    ((float('inf'), float('inf')), float('inf'), [10, 20]),
    ((10**350 + 1, 10**350), 0.5, [20, 10]),
])
def test_optimizer_orders_only_comparable_slack(
        tmp_path, space, monkeypatch, readings, limit, expected_order):
    import numpy as np
    from tests.test_run_split import _replacement_bench

    bench = _replacement_bench(tmp_path).set_temperatures([10, 20])
    bound = np.float64(limit) if limit == float('inf') else limit
    optimizer = Optimizer(bench, space).add_constraint('margin', min=bound)
    dispatched = []
    observations = dict(zip([10, 20], readings))

    def prepare(planned, **kwargs):
        dispatched.extend(run.temperature for run in planned)
        return ({run.key: SpecReport(
            'op', 'amp', {'gain': 10, 'margin': observations[run.temperature]})
                 for run in planned}, {})

    monkeypatch.setattr(bench, '_prepare_plan', prepare)
    with np.errstate(invalid='raise', over='raise'):
        optimizer.evaluate({'w': 1})
        dispatched.clear()
        record = optimizer.evaluate({'w': 2}, sampling='worst_first')
    assert dispatched == expected_order
    assert record['feasible'] is True


@pytest.mark.parametrize(('missing', 'expected_order'), [
    (False, [20, 10]),
    (True, [10, 20]),
])
@pytest.mark.parametrize('design_rejected', [False, True])
def test_worst_first_distinguishes_nan_failure_from_missing_evidence(
        tmp_path, space, monkeypatch, missing, expected_order, design_rejected):
    from tests.test_run_split import _replacement_bench

    bench = _replacement_bench(tmp_path).set_temperatures([10, 20])
    opt = Optimizer(bench, space).add_constraint('loss', min=0).add_objective('loss')
    if design_rejected:
        opt.add_constraint(space._vars['w'], min=3)
    dispatched = []

    def prepare(planned, **kwargs):
        dispatched.extend(run.temperature for run in planned)
        return ({
            run.key: SpecReport('op', 'amp', {
                'gain': 10, 'loss': 1 if run.temperature == 10 else float('nan'),
            })
            for run in planned if not (missing and run.temperature == 20)
        }, {})

    monkeypatch.setattr(bench, '_prepare_plan', prepare)
    initial = opt.evaluate({'w': 1})
    row = initial['conditions'][1]
    assert row['status'] == ('missing' if missing else 'success')
    assert row['feasible'] is (None if missing else False)

    dispatched.clear()
    opt.evaluate({'w': 2}, sampling='worst_first')
    assert dispatched == expected_order


def test_explore_completes_survivor_and_can_screen_full_winner(tmp_path, space, monkeypatch):
    from tests.test_run_split import _replacement_bench

    bench = _replacement_bench(tmp_path).set_temperatures([10, 20])
    opt = Optimizer(bench, space).add_objective('loss', maximize=False)
    points = [{'w': 1}, {'w': 2}]
    monkeypatch.setattr(space, 'sample', lambda *args, **kwargs: points)
    keys = opt.preview(2)['tests'][0]['condition_keys']
    visited = []

    def prepare(planned, **kwargs):
        w = space._vars['w'].value
        readings = {(1, 10): 1, (1, 20): 9, (2, 10): 2, (2, 20): 3}
        visited.extend((w, run.temperature) for run in planned)
        return ({run.key: SpecReport('op', 'amp', {'gain': 10, 'loss': readings[w, run.temperature]})
                 for run in planned}, {})

    monkeypatch.setattr(bench, '_prepare_plan', prepare)
    options = dict(sampling='explore', screen=keys[:1], n_conditions=1, keep=1)
    assert opt.preview(2, **options)['required_runs'] == 3
    with pytest.raises(ValueError, match='max_runs'):
        opt.sweep(2, max_runs=2, **options)
    assert visited == []
    winner, screened = opt.sweep(2, max_runs=3, **options)
    assert visited == [(1, 10), (2, 10), (1, 20)]
    assert winner['objectives'][0]['value'] == 9
    assert screened['status'] == 'screened'
    assert screened['coverage']['executed'] == 1
    assert screened['error_type'] is None
    assert screened in opt.history and screened in opt.failures
    assert opt.pareto == [winner]
    assert opt.best['params'] == {'w': 1}
    opt.sweep(2)
    assert opt.best['params'] == {'w': 2}


@pytest.mark.parametrize('invalid', [None, 'duplicate', 'wrong_type', 'live_mutation', 'history_mutation', 'quota'])
def test_exploration_strategy_validates_batch_and_isolates_inputs(
        tmp_path, space, monkeypatch, invalid):
    from tests.test_run_split import _replacement_bench

    bench = _replacement_bench(tmp_path).set_temperatures([10, 20, 30])
    opt = Optimizer(bench, space).add_objective('loss', maximize=True)
    monkeypatch.setattr(space, 'sample', lambda *args, **kwargs: [{'w': 1}, {'w': 2}])
    keys = opt.preview(2)['tests'][0]['condition_keys']
    visited, callbacks = [], []

    def prepare(planned, **kwargs):
        w = space._vars['w'].value
        visited.extend((w, run.temperature) for run in planned)
        return ({run.key: SpecReport('op', 'amp', {'gain': 10, 'loss': w})
                 for run in planned}, {})

    monkeypatch.setattr(bench, '_prepare_plan', prepare)

    def strategy(history, remaining, *, budget, seed):
        callbacks.append((budget.copy(), seed))
        if len(callbacks) > 1:
            return None
        assert visited == [(1, 10), (2, 10)]
        assert history[0]['conditions'][0]['metrics']['gain'] == 10
        assert budget['completion_reserve'] == 2
        history[0]['conditions'][0]['metrics']['gain'] = -1
        remaining[0]['point']['w'] = 99
        budget['remaining_runs'] = -1
        if invalid == 'duplicate':
            return [remaining[0]['work_key']] * 2
        if invalid == 'wrong_type':
            return iter(remaining)
        if invalid == 'live_mutation':
            bench.set_temperatures([10, 20, 40])
        if invalid == 'history_mutation':
            opt.history[0]['params']['w'] = 99
        if invalid == 'quota':
            return [row['work_key'] for row in remaining[:2]]
        return [remaining[-1]['work_key'], remaining[0]['work_key']]

    options = dict(sampling=strategy, screen=keys[:1], n_conditions=2, keep=1)
    cost = opt.preview(2, **options)
    assert cost['exploration']['initial_keys'] is None
    assert cost['required_runs'] == 5
    assert callbacks == []
    if invalid:
        error = TypeError if invalid == 'wrong_type' else ValueError
        with pytest.raises(error, match='Optimizer sampling strategy:'):
            opt.sweep(2, max_runs=5, **options)
        assert visited == [(1, 10), (2, 10)]
        assert len(opt.history) == 2
        assert opt.history[0]['params'] == {'w': 1}
        assert all(r['scheduling']['selection']['role'] == 'interrupted' for r in opt.history)
    else:
        first, second = opt.sweep(2, max_runs=5, **options)
        assert visited == [(1, 10), (2, 10), (2, 30), (1, 20), (2, 20)]
        assert first['conditions'][0]['metrics']['gain'] == 10
        assert first['params'] == {'w': 1}
        assert second['verification']['complete']
        assert opt.best is second


def test_exploration_preview_matches_large_monte_carlo_bound(tmp_path, space, monkeypatch):
    from tests.test_run_split import _replacement_bench

    bench = _replacement_bench(tmp_path).set_temperatures(list(range(45)))
    opt = Optimizer(bench, space)
    monkeypatch.setattr(space, 'sample', lambda *args, **kwargs: [{'w': i} for i in range(20)])
    canonical = opt.preview(20)['tests'][0]['condition_keys']
    inventory = [(point, index) for point in canonical for index in range(200)]
    # Exercise the budget with an explicit planner inventory and no simulations.
    monkeypatch.setattr(bench, '_plan_runs', lambda **kwargs: None)
    monkeypatch.setattr('silk.optimize.optimizer._optimizer_plan_inventory',
                        lambda *args: ('monte_carlo', inventory, len(inventory)))
    cost = opt.preview(20, sampling='explore', n_conditions=9)
    assert cost['runs'] == cost['retry_reserve'] == 57_600
    assert cost['exploration']['full_runs'] == 180_000
    assert opt.preview(20, sampling='explore', n_conditions=9, keep=5)['runs'] == 72_000
    assert opt.preview(20, sampling='explore', n_conditions=9, keep=25)['runs'] == 180_000
    assert opt.preview(20, sampling='explore', n_conditions=9) == cost


def test_exploration_suite_reservations_and_worst_first_screen(tmp_path, space, monkeypatch):
    from tests.test_run_split import _replacement_bench

    left = _replacement_bench(tmp_path / 'left').set_temperatures([10, 20])
    right = _replacement_bench(tmp_path / 'right').set_temperatures([30, 40, 50])
    opt = Optimizer({'left': left, 'right': right}, space)
    monkeypatch.setattr(space, 'sample', lambda *args, **kwargs: [{'w': i} for i in (1, 2, 3, 4)])
    keys = opt.preview(4)['tests'][1]['condition_keys']
    cost = opt.preview(4, sampling='explore', n_conditions=1, keep=2, screen=[('right', keys[2])])
    assert cost['required_runs'] == 14
    visits = []

    def prepare(planned, **kwargs):
        visits.extend(run.temperature for run in planned)
        return ({run.key: SpecReport('op', 'amp', {'gain': 10}) for run in planned}, {})

    for bench in (left, right):
        monkeypatch.setattr(bench, '_prepare_plan', prepare)
    record = opt.evaluate({'w': 1}, sampling='worst_first', screen=[('right', keys[2])])
    assert visits == [10, 20, 50, 30, 40]
    assert [row['temperature'] for row in record['conditions']] == [10, 20, 30, 40, 50]


def test_scalar_exploration_uses_effective_corner_without_changing_history_shape(
        tmp_path, space, monkeypatch):
    from tests.test_run_split import _replacement_bench

    bench = _replacement_bench(tmp_path)
    opt = Optimizer(bench, space).add_objective('loss')
    monkeypatch.setattr(bench, '_default_corner', lambda: 'ss')
    requests = []

    def prepare(corner, **kwargs):
        requests.append(corner)
        return SpecReport('op', 'amp', {'gain': 10, 'loss': 1})

    monkeypatch.setattr(bench, '_prepare_run', prepare)
    declared = opt.preview(sampling='explore', screen=['tt'])
    assert declared['tests'][0]['condition_keys'] == ['tt']
    explicit = opt.preview(corner=None, sampling='explore', screen=['ss'])
    assert explicit['tests'][0]['condition_keys'] == ['ss']
    with pytest.raises(ValueError, match='unknown screen'):
        opt.preview(corner=None, sampling='explore', screen=['tt'])

    def stop(history, remaining, *, budget, seed):
        assert all(row['work_key'][1:] == (None, 'ss') for row in remaining)
        return []

    full = opt.evaluate({'w': 1})
    first, unvisited = opt.sweep(2, corner=None, sampling=stop, keep=1)
    assert requests == ['tt', None]
    assert first.keys() == unvisited.keys() == full.keys()
    assert first['status'] == 'success'
    assert unvisited['status'] == 'screened'
    assert unvisited['metrics'] is unvisited['feasible'] is unvisited['applied_params'] is None


@pytest.mark.parametrize('failure_limit', [None, 1])
def test_exploration_preserves_failed_rows_and_stops_only_on_execution_errors(
        tmp_path, space, monkeypatch, failure_limit):
    from silk.exceptions import SimulationError
    from tests.test_run_split import _replacement_bench

    bench = _replacement_bench(tmp_path).set_temperatures([10, 20])
    opt = Optimizer(bench, space).add_objective('loss')
    monkeypatch.setattr(space, 'sample', lambda *args, **kwargs: [{'w': 1}, {'w': 2}])
    screen = opt.preview()['tests'][0]['condition_keys'][:1]
    visits = []

    def prepare(planned, **kwargs):
        w = space._vars['w'].value
        run, = planned
        visits.append((w, run.temperature))
        if w == 1:
            if run.temperature == 10:
                return {}, {run.key: 'known failure'}
            raise SimulationError('unknown abort')
        return {run.key: SpecReport('op', 'amp', {'gain': 10, 'loss': 1})}, {}

    monkeypatch.setattr(bench, '_prepare_plan', prepare)

    def strategy(history, remaining, *, budget, seed):
        return [remaining[0]['work_key']]

    first, second = opt.sweep(2, sampling=strategy, screen=screen,
                              keep=1, max_failures=failure_limit)
    assert first['status'] == 'simulation_failure'
    assert first['conditions'][0]['error'] == 'known failure'
    if failure_limit:
        assert visits == [(1, 10)]
        assert second['status'] == 'screened'
        assert second['coverage']['missing'][0]['reason'] == 'max_failures'
    else:
        assert visits == [(1, 10), (2, 10), (1, 20), (2, 20)]
        assert first['coverage']['executed'] is None
        assert second['verification']['complete']


@pytest.mark.parametrize('refuse_candidate', [1, 2])
def test_exploration_first_prelaunch_refusal_rolls_back_and_late_refusal_retains_slots(
        tmp_path, space, monkeypatch, refuse_candidate):
    from silk.exceptions import SimulationConfigurationError
    from tests.test_run_split import _replacement_bench

    bench = _replacement_bench(tmp_path).set_temperatures([10, 20])
    opt = Optimizer(bench, space)
    monkeypatch.setattr(space, 'sample', lambda *args, **kwargs: [{'w': 1}, {'w': 2}])
    apply = space.apply
    visited = []

    def changing_apply(point):
        apply(point)
        if point['w'] == refuse_candidate:
            bench.set_temperatures([10, 30])

    def prepare(planned, **kwargs):
        visited.extend(run.temperature for run in planned)
        return ({run.key: SpecReport('op', 'amp', {'gain': 10}) for run in planned}, {})

    monkeypatch.setattr(space, 'apply', changing_apply)
    monkeypatch.setattr(bench, '_prepare_plan', prepare)
    screen = opt.preview()['tests'][0]['condition_keys'][:1]
    with pytest.raises(SimulationConfigurationError, match='inventory.*changed'):
        opt.sweep(2, sampling='explore', n_conditions=1, screen=screen)
    if refuse_candidate == 1:
        assert visited == []
        assert opt.history == []
    else:
        assert visited == [10]
        assert [record['id'] for record in opt.history] == [0, 1]
        assert [record['coverage']['executed'] for record in opt.history] == [1, 0]
        assert opt.history[1]['scheduling']['selection']['prelaunch_error']


def test_exploration_keeps_three_variable_lhs_and_shares_previewed_subset(tmp_path, monkeypatch):
    from tests.test_run_split import _replacement_bench

    bench = _replacement_bench(tmp_path).set_temperatures([5, 10, 20, 30])
    space = VariableSpace([Variable(name, value=1, bounds=(1, 2)) for name in ('a', 'b', 'c')])
    opt = Optimizer(bench, space)
    calls = []
    visited = []
    sample = space._sample

    def counted(*args, **kwargs):
        calls.append(kwargs['seed'])
        return sample(*args, **kwargs)

    def prepare(planned, **kwargs):
        visited.extend((space._vars['a'].value, run.key) for run in planned)
        return ({run.key: SpecReport('op', 'amp', {'gain': 10}) for run in planned}, {})

    monkeypatch.setattr(space, '_sample', counted)
    monkeypatch.setattr(bench, '_prepare_plan', prepare)
    full = opt.sweep(4, seed=51)
    seed_options = dict(seed=51, sampling='explore', n_conditions=2)
    cost = opt.preview(4, **seed_options)
    visited.clear()
    explored = opt.sweep(4, **seed_options)
    assert calls == [51, 51, 51]
    assert [row['params'] for row in explored] == [row['params'] for row in full]
    assert visited[:8] == [(record['params']['a'], key) for record in explored
                           for key in cost['exploration']['initial_keys'][None]]
    assert sum(record['verification']['complete'] for record in explored) == 3
    assert [record['id'] for record in explored if record['status'] == 'screened'] == [7]


def test_exploration_promotes_pareto_front_by_weight_and_does_not_replace_failure(
        tmp_path, monkeypatch):
    from tests.test_run_split import _replacement_bench

    bench = _replacement_bench(tmp_path).set_temperatures([10, 20])
    space = VariableSpace([Variable('w', value=1, bounds=(1, 6), resolution=1)])
    opt = Optimizer(bench, space).add_objective('first').add_objective('second')
    readings = {1: (0, 6), 2: (4, 1), 3: (6, 0), 4: (4, 4), 5: (5, 5)}
    points = [{'w': value + 0.2} for value in readings]
    monkeypatch.setattr(space, 'sample', lambda *args, **kwargs: points)
    apply = space.apply
    applied = []

    def counted(point):
        applied.append(dict(point))
        apply(point)

    def prepare(planned, **kwargs):
        w = space._vars['w'].value
        first, second = readings[w]
        return ({
            run.key: SpecReport('op', 'amp', {
                'gain': -10 if run.temperature == 20 and w == 2 else 10,
                'first': first, 'second': second,
            })
            for run in planned
        }, {})

    monkeypatch.setattr(space, 'apply', counted)
    monkeypatch.setattr(bench, '_prepare_plan', prepare)
    screen = opt.preview()['tests'][0]['condition_keys'][:1]
    records = opt.sweep(5, sampling='explore', n_conditions=1, screen=screen, keep=2, max_runs=7)
    assert applied == [*points, {'w': 1}, {'w': 2}]
    assert records[0]['scheduling']['selection']['survivors'] == [1, 0]
    assert records[0]['feasible'] is True and records[1]['feasible'] is False
    assert [record['status'] for record in records[2:]] == ['screened'] * 3
    assert opt.pareto == [records[0]]


def test_strategy_snapshot_preserves_decimal_design_values(tmp_path, space, monkeypatch):
    from decimal import Decimal

    from tests.test_run_split import _replacement_bench

    bench = _replacement_bench(tmp_path)
    opt = Optimizer(bench, space)
    monkeypatch.setattr(bench, '_prepare_run', lambda *args, **kwargs: SpecReport(
        'op', 'amp', {'gain': 10}))
    value = Decimal('1.25')
    point = {'w': value}

    def strategy(history, remaining, *, budget, seed):
        for snapshot in (history[-1]['params'], remaining[0]['point']):
            assert type(snapshot['w']) is Decimal
            assert snapshot['w'] == value
            snapshot['w'] = Decimal('2.75')
        return None

    record = opt.evaluate(point, sampling=strategy, n_conditions=1)
    assert type(record['params']['w']) is Decimal
    assert record['params'] == point == {'w': value}


def test_fixed_look_optimizer_public_keywords_and_mode_refusals(tmp_path, space):
    from inspect import Parameter, signature
    from tests.test_run_split import _replacement_bench

    bench = _replacement_bench(tmp_path)
    opt = Optimizer(bench, space)
    for name in ('evaluate', 'preview', 'sweep'):
        parameter = list(signature(getattr(Optimizer, name)).parameters.values())[-1]
        assert (parameter.name, parameter.kind, parameter.default) == (
            'sample_counts', Parameter.KEYWORD_ONLY, None)
    with pytest.raises(ValueError, match='sample_counts'):
        opt.preview(sampling='explore', sample_counts=(2,))
    bench.set_monte_carlo(2)
    for mode in ('full', 'worst_first'):
        with pytest.raises(ValueError, match='sample_counts'):
            opt.evaluate({'w': 1}, sampling=mode, sample_counts=(2,))
    assert not opt.history and not list(tmp_path.rglob('*.cir'))


def test_fixed_look_mixed_suite_counts_and_unequal_caps(tmp_path, space, monkeypatch, pdk):
    from silk.simulation.variation import Normal
    from tests._variation_bench import chip
    from tests.test_run_split import _replacement_bench

    _, mc = chip(pdk, tmp_path / 'mc', {'offset': Normal(0, .001)}, n=1)
    level = Variable('level', value=0)
    mc.netlist.sig_sources_dict['input'].dc = level
    mc.set_variable_values(level, [1, 2]).set_monte_carlo(6)
    deterministic = _replacement_bench(tmp_path / 'det').set_temperatures([30, 40, 50])
    scalar = _replacement_bench(tmp_path / 'scalar')
    _, other = chip(pdk, tmp_path / 'other', {'offset': Normal(0, .001)}, n=1)
    other.set_monte_carlo(7)
    opt = Optimizer({'mc': mc, 'det': deterministic, 'scalar': scalar}, space)
    monkeypatch.setattr(space, 'sample', lambda *a, **kw: [{'w': 1}] * 5)
    options = dict(sampling='explore', n_conditions=1, keep=2, sample_counts=(2, 4, 6))
    cost = opt.preview(5, **options)
    assert cost['exploration']['active_caps'] == (5, 3, 2)
    assert cost['exploration']['new_runs'] == (20, 6, 4)
    assert cost['exploration']['completion_runs'] == 16
    assert cost['required_runs'] == 46
    with pytest.raises(ValueError, match='46 required'):
        opt.sweep(5, max_runs=45, **options)
    unequal = Optimizer({'mc': mc, 'other': other}, space)
    with pytest.raises(ValueError, match=r"'mc': 6, 'other': 7"):
        unequal.evaluate({'w': 1}, **{key: value for key, value in options.items() if key != 'keep'})
    assert not opt.history and not unequal.history

    def deterministic_results(planned, **kwargs):
        return ({run.key: SpecReport('op', 'amp', {'gain': 10}) for run in planned}, {})

    monkeypatch.setattr(deterministic, '_prepare_plan', deterministic_results)
    monkeypatch.setattr(scalar, '_prepare_run', lambda *a, **kw: SpecReport('op', 'amp', {'gain': 10}))
    records = opt.sweep(5, max_runs=46, **options)
    assert sum(record['coverage']['executed'] for record in records) == 46
    assert [record['coverage']['executed'] for record in records] == [16, 16, 6, 4, 4]
    for record in records:
        orders = {order['test']: order for order in record['scheduling']['orders']}
        assert len(orders['scalar']['ordered']) == 1
        assert len(set(orders['det']['ordered'])) == (3 if record['verification']['complete'] else 1)


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('numpy_scalars', [False, True])
@pytest.mark.filterwarnings('error')
def test_weighted_overflow_preserves_best_and_survivor_order(space, reverse, numpy_scalars):
    from fractions import Fraction

    import numpy as np

    readings = [[2, 2, -30, -30, 3], [2, 2, -10, -10, 1]]
    names = ['a', 'b', 'c', 'd', 'e']
    weights = [1, 1, 1e308, 1e308, 1]
    opt = Optimizer(_make_mock_test(), space)
    for name, weight in zip(names, weights):
        opt.add_objective(name, maximize=name == 'd', weight=weight)
    states = []
    for values in readings[::(-1 if reverse else 1)]:
        expected = sum(sign * Fraction(value) * Fraction(weight)
                       for sign, value, weight in zip([1, 1, 1, -1, 1], values, weights)) / 5
        if numpy_scalars:
            values = [np.int64(values[0]), np.float32(values[1]), np.float64(values[2]),
                      np.float64(values[3]), np.int64(values[4])]
        opt.test = _make_mock_test({'metrics': dict(zip(names, values))})
        record = opt.evaluate({})
        states.append(dict(record=record, values=values, observed_feasible=True))
        assert opt._weighted_score(values) == float(expected)
    winner = states[0 if reverse else 1]
    assert opt.best is winner['record']
    assert opt._promote(states, 1) == [winner]
    assert opt.pareto == [state['record'] for state in states]


def test_weighted_overflow_of_partial_sum_and_final_score(space):
    from fractions import Fraction

    names = ['a', 'b', 'c']
    weight = 1e308
    readings = [3, 3, -3]
    opt = Optimizer(_make_mock_test({'metrics': dict(zip(names, readings))}), space)
    for name in names:
        opt.add_objective(name, weight=weight)
    assert opt._weighted_score(readings) == float(Fraction(weight) * sum(readings) / 3)
    huge = 10**400
    assert opt._weighted_score([huge, -huge, 3]) == weight
    opt.test = _make_mock_test({'metrics': dict.fromkeys(names, 3)})
    opt.evaluate({})
    snapshot = deepcopy(opt.history)
    with pytest.raises(ValueError, match='outside the finite numeric range.*Rescale'):
        _ = opt.best
    assert opt.history == snapshot


@pytest.mark.parametrize('value', [0, 1, 'yes'])
def test_archive_waveforms_requires_bool(space, value):
    with pytest.raises(TypeError, match='archive_waveforms'):
        Optimizer(_success_test(), space, archive_waveforms=value)


def test_archive_waveforms_requires_destination(space):
    with pytest.raises(ValueError, match='requires db_path'):
        Optimizer(_success_test(), space, archive_waveforms=False)


def test_measurement_database_requires_native_test(space, tmp_path):
    path = tmp_path / 'measurements.sqlite'
    with pytest.raises(TypeError, match='native'):
        Optimizer(_success_test(), space, db_path=path)
    assert not path.exists()


@pytest.fixture
def measurement_bench(tmp_path):
    from tests.circuit.test_selected_testbench import leaf

    module, bench = leaf(tmp_path)
    module.simulator = 'behavioral'
    try:
        yield module, bench
    finally:
        module.close()


def test_measurement_database_read_export_and_reuse(measurement_bench, space, tmp_path):
    import csv
    import json
    import numpy as np

    from silk.exceptions import DatabaseError
    from silk.optimize import export_results, query_results

    _, bench = measurement_bench
    bench.add_metric('complex', lambda _: complex(float('nan'), float('inf')))
    bench.add_metric('nan', lambda _: float('nan'))
    literal = {'status': 'complex', 're': 2, 'im': 3}
    bench.add_metric('literal', lambda _: literal)
    bench.add_spec('minimum level', 'level', '>', 1.0)
    path = tmp_path / 'measurements.sqlite'
    opt = Optimizer(bench, space, db_path=path, archive_waveforms=True)
    opt.preview()
    assert not path.exists()
    first = opt.evaluate({'w': np.float32(2)})
    second = opt.evaluate({'w': 3})
    row, = query_results(path, limit=1, optimizer=opt)
    assert row['candidate_id'] == first['id']
    assert row['waveform_status'] == 'kept'
    assert row['status'] == 'success' and row['checks'][0]['passed'] is False
    assert list(tmp_path.rglob('*.raw'))
    assert row['launched'] is True
    assert np.isnan(row['metrics']['complex'].real)
    assert np.isposinf(row['metrics']['complex'].imag)
    assert np.isnan(row['metrics']['nan'])
    assert row['metrics']['literal'] == literal
    assert type(row['params']['w']) is np.float32
    following, = query_results(path, after_id=row['id'], limit=1)
    assert following['candidate_id'] == second['id']
    assert query_results(path, after_id=following['id']) == []
    assert space._vars['w'].value == 3

    opt.evaluate({'w': -1})
    output = tmp_path / 'measurements.json'
    export_results(path, output)
    data = json.loads(output.read_text())
    assert data['format'] == 'silk.optimizer-measurements'
    assert data['schema_version'] == 1
    assert [row['status'] for row in data['rows']] == ['success', 'success', 'parameter_error']
    assert data['rows'][0]['metrics']['nan'] == {'value': None, 'status': 'unavailable'}
    assert data['rows'][0]['metrics']['literal'] == {'status': 'literal', 'value': literal}
    with pytest.raises(FileExistsError):
        export_results(path, output)
    output_csv = tmp_path / 'measurements.csv'
    export_results(path, output_csv, format='csv')
    with output_csv.open() as stream:
        rows = list(csv.DictReader(stream))
    assert json.loads(rows[0]['metrics_json']) == data['rows'][0]['metrics']
    assert json.loads(rows[0]['checks_json']) == data['rows'][0]['checks']
    assert rows[-1]['status'] == 'parameter_error'

    with pytest.raises(DatabaseError, match='File exists'):
        Optimizer(bench, space, db_path=path).evaluate({'w': 4})
    assert len(query_results(path)) == 3


def test_measurement_database_deletes_behavioral_waveform(measurement_bench, space, tmp_path):
    from silk.optimize import query_results

    _, bench = measurement_bench
    path = tmp_path / 'measurements.sqlite'
    opt = Optimizer(bench, space, db_path=path)
    result = opt.evaluate({'w': 2})
    row, = query_results(path)
    assert row['status'] == 'success'
    assert row['metrics'] == result['metrics']
    assert row['waveform_status'] == 'deleted'
    assert not list(tmp_path.rglob('*.raw'))


def test_measurement_database_bad_point_is_inspectable(measurement_bench, space, tmp_path):
    from silk.exceptions import EvidenceMismatchError
    from silk.optimize import query_results

    _, bench = measurement_bench
    path = tmp_path / 'measurements.sqlite'
    opt = Optimizer(bench, space, db_path=path)
    result = opt.evaluate({'w': -1})
    row, = query_results(path)
    assert row['status'] == result['status'] == 'parameter_error'
    assert row['launched'] is False
    assert row['structure_hash'] is None
    assert row['structure_error']
    assert row['waveform_status'] == 'absent'
    with pytest.raises(EvidenceMismatchError, match='run 1'):
        query_results(path, optimizer=opt)


def test_measurement_database_storage_failure_keeps_behavioral_waveform(
        measurement_bench, space, tmp_path):
    from silk.exceptions import DatabaseError
    from silk.optimize import query_results

    _, bench = measurement_bench
    bench.add_metric('bad', lambda _: object())
    path = tmp_path / 'measurements.sqlite'
    opt = Optimizer(bench, space, db_path=path)
    with pytest.raises(DatabaseError, match=r'metrics\.bad'):
        opt.evaluate({'w': 2})
    assert list(tmp_path.rglob('*.raw'))
    assert query_results(path) == []


def test_measurement_database_fixed_looks_reuse_rows(space, pdk, tmp_path):
    from silk.optimize import query_results
    from silk.simulation.variation import Normal
    from tests._variation_bench import chip

    module, bench = chip(pdk, tmp_path, {'offset': Normal(0, .001)}, n=1)
    try:
        bench.set_monte_carlo(4, seed=184)
        opt = Optimizer(bench, space, db_path=tmp_path / 'measurements.sqlite')
        opt.add_objective('y0', maximize=True)
        record = opt.evaluate({'w': 2}, sampling='explore', sample_counts=(2, 4))
        rows = query_results(tmp_path / 'measurements.sqlite', optimizer=opt)
        assert len(rows) == 4
        assert [row['sample_index'] for row in rows] == [0, 1, 2, 3]
        assert all(row['key'][1] == row['sample_index'] for row in rows)
        assert all(row['base_seed'] == 184 and row['variation'] == 'mismatch' for row in rows)
        assert all(row['waveform_status'] == 'deleted' for row in rows)
        assert opt.best is record
    finally:
        module.close()


def test_measurement_destination_refuses_symlink_and_uncreated_design_alias(
        measurement_bench, space, tmp_path):
    from silk.exceptions import DatabaseError

    module, bench = measurement_bench
    design = tmp_path / 'design.sqlite'
    module._db_path = design
    with pytest.raises(DatabaseError, match='aliases a design database'):
        Optimizer(bench, space, db_path=design).evaluate({'w': 2})
    assert not design.exists()
    link = tmp_path / 'link.sqlite'
    link.symlink_to(tmp_path / 'missing.sqlite')
    with pytest.raises(DatabaseError, match='File exists'):
        Optimizer(bench, space, db_path=link).evaluate({'w': 2})
    assert link.is_symlink() and not link.exists()


def test_measurement_database_rejects_incompatible_format_version_and_scheme(
        measurement_bench, space, tmp_path):
    import json
    import sqlite3

    from silk.exceptions import (
        DatabaseCompatibilityError, UnsupportedFingerprintSchemeError, UnsupportedSchemaVersionError,
    )
    from silk.optimize import query_results

    _, bench = measurement_bench
    path = tmp_path / 'measurements.sqlite'
    Optimizer(bench, space, db_path=path).evaluate({'w': -1})
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE search SET format_id='silk.db'")
    with pytest.raises(DatabaseCompatibilityError, match='measurement database'):
        query_results(path)
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE search SET format_id='silk.optimizer-measurements', schema_version=2")
    with pytest.raises(UnsupportedSchemaVersionError, match='2'):
        query_results(path)
    with sqlite3.connect(path) as connection:
        metadata = json.loads(connection.execute('SELECT metadata FROM search').fetchone()[0])
        metadata['bindings'][0]['starting_structure_scheme'] = 'unknown'
        connection.execute('UPDATE search SET schema_version=1, metadata=?', (json.dumps(metadata),))
    with pytest.raises(UnsupportedFingerprintSchemeError, match='unknown'):
        query_results(path)


@pytest.mark.parametrize('value', ['decimal', 'fraction'])
def test_measurement_database_round_trips_exact_design_inputs(value, measurement_bench, space, tmp_path):
    from decimal import Decimal
    from fractions import Fraction
    from silk.optimize import query_results

    _, bench = measurement_bench
    point = {'w': Decimal('2.125') if value == 'decimal' else Fraction(17, 8)}
    path = tmp_path / 'measurements.sqlite'
    opt = Optimizer(bench, space, db_path=path)
    result = opt.evaluate(point)
    row, = query_results(path, optimizer=opt)
    assert row['status'] == 'success'
    assert row['params'] == point
    assert type(row['params']['w']) is type(point['w'])
    assert type(row['applied_params']['w']) is type(result['applied_params']['w'])


@pytest.mark.parametrize('archive_waveforms', [None, True])
def test_no_destination_preserves_native_output_policy(measurement_bench, space, tmp_path, archive_waveforms):
    _, bench = measurement_bench
    opt = Optimizer(bench, space, archive_waveforms=archive_waveforms)
    record = opt.evaluate({'w': 2})
    assert record['status'] == 'success'
    assert record['metrics'] == {'level': 0.5}
    assert list(tmp_path.rglob('*.raw'))
    assert not list(tmp_path.rglob('*.sqlite'))


def test_measurement_database_keeps_committed_rows_across_interruption(
        measurement_bench, space, tmp_path, monkeypatch):
    from silk.db import _optimizer_measurements
    from silk.optimize import query_results

    _, bench = measurement_bench
    path = tmp_path / 'measurements.sqlite'
    opt = Optimizer(bench, space, db_path=path)
    store = _optimizer_measurements.store_run

    def interrupt(connection, row, *, structure):
        if row['params']['w'] == 3:
            raise KeyboardInterrupt()
        return store(connection, row, structure=structure)

    monkeypatch.setattr(_optimizer_measurements, 'store_run', interrupt)
    first = opt.evaluate({'w': 2})
    with pytest.raises(KeyboardInterrupt):
        opt.evaluate({'w': 3})
    row, = query_results(path)
    assert row['candidate_id'] == first['id']
    assert row['waveform_status'] == 'deleted'
    assert len(list(tmp_path.rglob('*.raw'))) == 1

    second = opt.evaluate({'w': 4})
    assert [row['candidate_id'] for row in query_results(path)] == [first['id'], second['id']]


def test_measurement_database_keeps_finished_batch_outcomes_after_configuration_failure(
        measurement_bench, space, tmp_path, monkeypatch):
    from silk.circuit.module_test import ModuleTestbench
    from silk.exceptions import SimulationConfigurationError
    from silk.optimize import query_results

    _, bench = measurement_bench
    bench.set_corners(['tt', 'ss'])
    simulate = ModuleTestbench._simulate_run

    def simulate_one(spec):
        if spec.corner_str == 'ss':
            raise SimulationConfigurationError('refused second corner')
        return simulate(spec)

    monkeypatch.setattr(ModuleTestbench, '_simulate_run', staticmethod(simulate_one))
    path = tmp_path / 'measurements.sqlite'
    opt = Optimizer(bench, space, db_path=path)
    opt.evaluate({'w': 2})
    rows = query_results(path)
    assert [(row['key'], row['status'], row['waveform_status']) for row in rows] == [
        ('tt', 'success', 'deleted'), ('ss', 'simulation_failure', 'absent'),
    ]


@pytest.mark.parametrize('method', ['evaluate', 'sweep'])
def test_measurement_database_uses_prepared_supply_and_fresh_metrics(
        measurement_bench, tmp_path, method):
    from silk import Variable, VariableSpace
    from silk.optimize import query_results

    _, bench = measurement_bench
    rail = Variable('rail', value=0.5, bounds=(0.5, 0.75))
    bench.netlist.sig_sources_dict['rail'].dc = rail
    bench.set_supply_voltage(0.625, source='rail')
    bias = Variable('bias', value=0.5, bounds=(0.5, 0.75))
    bench._cache_enabled = True
    bench.add_metric('bias', lambda _: bias.value)
    path = tmp_path / 'measurements.sqlite'
    opt = Optimizer(bench, VariableSpace([bias]), db_path=path, archive_waveforms=True)
    if method == 'evaluate':
        opt.evaluate({'bias': 0.5})
        opt.evaluate({'bias': 0.75})
    else:
        opt.sweep(2, method='grid')
    rows = query_results(path)
    assert [row['metrics']['bias'] for row in rows] == [0.5, 0.75]
    assert all(row['requested_conditions']['supply'] == 0.625 for row in rows)
    assert all(row['requested_conditions']['supply_source'] == 'rail' for row in rows)


def test_measurement_candidate_association_after_committed_interruption(
        measurement_bench, space, tmp_path, monkeypatch):
    from silk.optimize import query_results

    _, bench = measurement_bench
    path = tmp_path / 'measurements.sqlite'
    opt = Optimizer(bench, space, db_path=path)
    run_member = opt._run_member

    def interrupt(*args, **kwargs):
        run_member(*args, **kwargs)
        raise KeyboardInterrupt()

    with monkeypatch.context() as patch:
        patch.setattr(opt, '_run_member', interrupt)
        with pytest.raises(KeyboardInterrupt):
            opt.evaluate({'w': 2})
    assert not opt.history
    assert query_results(path)[0]['candidate_id'] == 0
    record = opt.evaluate({'w': 3})
    assert record['id'] == 0
    assert record['measurement_candidate_id'] == 1
    assert query_results(path)[1]['candidate_id'] == record['measurement_candidate_id']
