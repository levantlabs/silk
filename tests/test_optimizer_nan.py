"""NaN measurement policy at the optimizer consumer, without a simulator."""

from unittest.mock import Mock, call

import numpy as np
import pytest

from silk.circuit.variable import Variable
from silk.circuit.spec_report import SpecReport
from silk.exceptions import SimulationConfigurationError
from silk.metrics.ac import q_from_peak
from silk.optimize.optimizer import Optimizer
from silk.optimize.parameter_space import VariableSpace
from silk.signals.base import Signal


@pytest.fixture(params=['spec_report', 'legacy_dict'])
def result_factory(request):
    def make(metrics):
        if request.param == 'spec_report':
            return SpecReport('ac', 'amp', metrics)
        return {'metrics': metrics}
    return make


@pytest.fixture
def make_optimizer(result_factory):
    def make(*measurements):
        results = [result_factory(metrics) for metrics in measurements]
        test = Mock(run=Mock(side_effect=results))
        width = Variable('w', value=1.0, bounds=(1.0, 3.0))
        return Optimizer(test, VariableSpace([width]))
    return make


@pytest.fixture(params=[float, np.float32, np.float64],
                ids=['python_float', 'numpy_float32', 'numpy_float64'])
def nan(request):
    return request.param('nan')


@pytest.mark.parametrize('bounds', [
    {'min': 1.0}, {'max': 10.0}, {'min': 1.0, 'max': 10.0}, {},
])
def test_nan_constraint_is_infeasible(make_optimizer, nan, bounds):
    opt = make_optimizer({'q': nan, 'power': 2.0})
    opt.add_constraint('power', max=3.0)
    opt.add_constraint('q', **bounds)

    assert opt.feasible({'q': nan, 'power': 2.0}) is False
    record = opt.evaluate({'w': 1.0}, corner='ss')

    assert record['feasible'] is False
    assert record['status'] == 'success'
    assert record['metrics']['q'] is nan
    assert record['metrics']['power'] == 2.0
    assert record['error'] is record['error_type'] is None
    assert set(record) == {
        'id', 'params', 'corner', 'status', 'metrics', 'feasible',
        'error', 'error_type', 'timestamp', 'constraints', 'applied_params',
    }
    assert record['id'] == 0
    assert record['params'] == {'w': 1.0}
    assert record['corner'] == 'ss'
    assert isinstance(record['timestamp'], float)
    assert opt.history == opt.successes == [record]
    assert opt.failures == []
    opt.test.run.assert_called_once_with(corner='ss')


@pytest.mark.parametrize('nan_first', [True, False])
@pytest.mark.parametrize('constrained', [True, False])
@pytest.mark.parametrize('maximize', [True, False])
def test_nan_objective_cannot_be_best(
    make_optimizer, nan, nan_first, constrained, maximize,
):
    measurements = [{'q': nan, 'power': 2.0}, {'q': 2.0, 'power': 2.0}]
    if not nan_first:
        measurements.reverse()
    opt = make_optimizer(*measurements)
    opt.add_objective('q', maximize=maximize, minimize=not maximize)
    if constrained:
        opt.add_constraint('power', max=3.0)

    records = opt.sweep(n=2, method='grid', corner='ff', max_failures=1)

    assert len(records) == len(opt.history) == 2
    assert all(r['status'] == 'success' and r['feasible'] is True
               for r in records)
    valid = records[1 if nan_first else 0]
    undefined = records[0 if nan_first else 1]
    assert undefined['metrics']['q'] is nan
    assert opt.best is valid
    assert opt.summary()['best'] is valid
    assert opt.summary()['feasible_count'] == 2
    assert opt.failures == []
    assert opt.test.run.call_args_list == [call(corner='ff')] * 2


@pytest.mark.parametrize('constrained', [True, False])
@pytest.mark.parametrize('multi_objective', [True, False])
def test_all_nan_candidates_have_no_best(
    make_optimizer, constrained, multi_objective,
):
    opt = make_optimizer({'q': float('nan'), 'power': 2.0},
                         {'q': np.float64('nan'), 'power': 1.0})
    opt.add_objective('q', maximize=True)
    if multi_objective:
        opt.add_objective('power', minimize=True)
    if constrained:
        opt.add_constraint('q', min=1.0, max=10.0)

    records = opt.sweep(n=2, method='grid', max_failures=1)

    assert opt.history == opt.successes == records
    assert len(records) == 2
    assert all(np.isnan(r['metrics']['q']) for r in records)
    assert all(r['feasible'] is (not constrained) for r in records)
    assert opt.best is None
    summary = opt.summary()
    assert summary == {
        'total_evaluations': 2, 'by_status': {'success': 2},
        'feasible_count': 0 if constrained else 2, 'best': None,
        'objectives': ([{'name': 'q', 'goal': 'maximize', 'value_source': 'metric',
                             'reduction': 'worst', 'weight': 1.0}]
                       + ([{'name': 'power', 'goal': 'minimize',
                            'value_source': 'metric', 'reduction': 'worst',
                                'weight': 1.0}] if multi_objective else [])),
        'constraints': ([{'name': 'q', 'value_source': 'metric',
                          'min': 1.0, 'max': 10.0,
                          'source': 'explicit constraint', 'overrides': []}]
                        if constrained else []),
    }


@pytest.mark.parametrize('reverse', [True, False])
def test_any_nan_objective_excludes_multi_objective_candidate(
    make_optimizer, reverse,
):
    measurements = [
        {'q': float('nan'), 'power': -100.0},
        {'q': 100.0, 'power': np.float64('nan')},
        {'q': 2.0, 'power': 1.0},
        {'q': 4.0, 'power': 2.0},
    ]
    if reverse:
        measurements.reverse()
    opt = make_optimizer(*measurements)
    opt.add_objective('q', maximize=True)
    opt.add_objective('power', minimize=True)

    records = opt.sweep(n=4, method='grid')

    assert len(records) == 4
    assert all(r['feasible'] is True for r in records)
    assert opt.best['metrics'] == {'q': 4.0, 'power': 2.0}


def test_unrelated_nan_and_failed_report_spec_do_not_gate_best(
    result_factory, nan,
):
    result = result_factory({'q': 2.0, 'diagnostic': nan})
    if isinstance(result, SpecReport):
        result.check('diagnostic measurable', 'diagnostic', '>', 0.0)
        assert result.passed is False
    space = VariableSpace([Variable('w', value=1.0, bounds=(1.0, 3.0))])
    opt = Optimizer(Mock(run=Mock(return_value=result)), space)
    opt.add_objective('q', maximize=True)
    opt.add_constraint('q', min=1.0, max=10.0)

    record = opt.evaluate({'w': 1.0})

    assert record['status'] == 'success'
    assert record['feasible'] is True
    assert record['metrics']['diagnostic'] is nan
    assert opt.best is record


@pytest.mark.parametrize('reverse', [True, False])
def test_q_from_peak_sweep_preserves_undefined_response(make_optimizer, reverse):
    frequencies = np.array([1.0, 1.5, 2.0, 2.5, 3.0])
    responses = [np.zeros(5), np.array([0.0, 0.8, 1.0, 0.8, 0.0])]
    measurements = [
        {'q': q_from_peak(Signal('h', 'voltage', 'frequency', 'V',
                                frequencies, response))}
        for response in responses
    ]
    assert np.isnan(measurements[0]['q'])
    assert measurements[1]['q'] == 2.0
    if reverse:
        measurements.reverse()
    opt = make_optimizer(*measurements)
    opt.add_constraint('q', min=1.0, max=10.0)
    opt.add_objective('q', maximize=True)

    records = opt.sweep(n=2, method='grid', max_failures=1)

    assert opt.history == opt.successes == records
    assert len(records) == 2
    assert [r['id'] for r in records] == [0, 1]
    assert [r['params'] for r in records] == [{'w': 1.0}, {'w': 3.0}]
    for record, measurement in zip(records, measurements):
        assert record['metrics']['q'] is measurement['q']
        assert record['feasible'] is opt.feasible(measurement)
        assert record['feasible'] is (not np.isnan(measurement['q']))
    valid = records[0 if reverse else 1]
    assert opt.best is valid
    assert opt.summary()['feasible_count'] == 1


@pytest.mark.parametrize(('value', 'bounds', 'feasible'), [
    (1.0, {'min': 1.0}, True),
    (10.0, {'max': 10.0}, True),
    (1.0, {'min': 1.0, 'max': 10.0}, True),
    (10.0, {'min': 1.0, 'max': 10.0}, True),
    (0.5, {'min': 1.0, 'max': 10.0}, False),
    (10.5, {'min': 1.0, 'max': 10.0}, False),
    (float('inf'), {'min': 1.0}, True),
    (float('-inf'), {'max': 10.0}, True),
    (float('inf'), {'max': 10.0}, False),
    (float('-inf'), {'min': 1.0}, False),
    (float('inf'), {'max': float('inf')}, True),
    (float('-inf'), {'min': float('-inf')}, True),
])
def test_constraint_boundaries_and_infinity_are_unchanged(
    make_optimizer, value, bounds, feasible,
):
    opt = make_optimizer({'q': value})
    opt.add_constraint('q', **bounds)

    assert opt.feasible({'q': value}) is feasible
    assert opt.evaluate({'w': 1.0})['feasible'] is feasible


@pytest.mark.parametrize('maximize', [True, False])
@pytest.mark.parametrize('values', [
    [2.0, 1.0, 3.0, 3.0, 1.0],
    [2.0, float('inf'), float('-inf')],
    [float('inf'), float('inf')],
    [float('-inf'), float('-inf')],
])
def test_finite_and_infinite_ranking_preserves_first_tie(
    make_optimizer, maximize, values,
):
    opt = make_optimizer(*({'q': value} for value in values))
    opt.add_objective('q', maximize=maximize, minimize=not maximize)

    records = opt.sweep(n=len(values), method='grid')

    best_value = max(values) if maximize else min(values)
    assert opt.best is records[values.index(best_value)]


@pytest.mark.parametrize('value', [1+2j, np.complex128(1+2j)])
def test_complex_optimizer_consumers_require_projection(make_optimizer, value):
    opt = make_optimizer({'q': value})
    opt.add_constraint('q', min=0)
    with pytest.raises(ValueError, match=r'q.*complex.*\.real.*abs'):
        opt.feasible({'q': value})
    unconstrained = make_optimizer({'q': value})
    unconstrained.add_objective('q', minimize=True)
    unconstrained.evaluate({'w': 1.0})
    with pytest.raises(ValueError, match=r'q.*complex.*\.real.*abs'):
        _ = unconstrained.best


@pytest.mark.parametrize('missing', [{}, {'q': None}, {'q': 'unmeasured'}])
@pytest.mark.parametrize('multi_objective', [False, True])
def test_incomplete_objectives_have_no_best(make_optimizer, missing, multi_objective):
    measurements = [dict(missing, power=1.0), dict(missing, power=2.0)]
    opt = make_optimizer(*measurements).add_objective('q', maximize=True)
    if multi_objective:
        opt.add_objective('power', minimize=True)
    records = [opt.evaluate({'w': width}) for width in (1.0, 2.0)]

    assert opt.best is None
    assert opt.summary()['best'] is None
    assert opt.history == opt.successes == records
    assert opt.failures == []
    assert [r['metrics'] for r in records] == measurements
    assert all(r['feasible'] is True and r['status'] == 'success'
               and r['error'] is r['error_type'] is None for r in records)
    assert opt.summary()['feasible_count'] == 2


@pytest.mark.parametrize('missing', [{}, {'q': None}, {'q': 'unmeasured'}])
@pytest.mark.parametrize('incomplete_first', [True, False])
@pytest.mark.parametrize('maximize,measured', [
    (True, float('-inf')), (False, float('inf')),
    (True, 39.8), (False, 39.8),
])
def test_measured_objective_beats_incomplete_in_either_order(
    make_optimizer, missing, incomplete_first, maximize, measured,
):
    measurements = [missing, {'q': measured}]
    if not incomplete_first:
        measurements.reverse()
    opt = make_optimizer(*measurements)
    opt.add_objective('q', maximize=maximize, minimize=not maximize)
    records = [opt.evaluate({'w': width}) for width in (1.0, 2.0)]
    valid = records[1 if incomplete_first else 0]

    assert opt.best is valid
    assert opt.summary()['best'] is valid
    assert all(r['feasible'] is True for r in records)
    assert [r['metrics'] for r in records] == measurements


def test_objective_added_after_evaluation_excludes_earlier_incomplete_records(
    make_optimizer,
):
    opt = make_optimizer({'q': 100.0}, {'q': None, 'power': -100.0},
                         {'q': 4.0, 'power': 2.0}, {'q': 2.0, 'power': 1.0})
    opt.add_objective('q', maximize=True)
    early = opt.evaluate({'w': 1.0})
    assert opt.best is early
    opt.add_objective('power', minimize=True)
    assert opt.best is None
    records = [opt.evaluate({'w': width}) for width in (1.5, 2.0, 3.0)]

    assert opt.best is records[1]
    assert opt.history == [early, *records]
    assert all(r['feasible'] is True for r in opt.history)


@pytest.mark.parametrize('mixed', [False, True])
@pytest.mark.parametrize('legacy', [False, True])
def test_variable_objectives_use_recorded_values_with_missing_samples(
    make_optimizer, mixed, legacy,
):
    opt = make_optimizer(*([{'q': 0.0}] * 3 if mixed else [{}] * 3))
    width = opt.space._vars['w']
    opt.add_objective(width, maximize=True)
    if mixed:
        opt.add_objective('q', minimize=True)
    records = [opt.evaluate({'w': value}) for value in (1.0, 2.0, 3.0)]
    # Exercise persisted histories lacking a declared sample, including the
    # legacy params-only protocol. The live variable must not fill the gap.
    for record in records:
        if legacy:
            del record['applied_params']
        else:
            record['params']['w'] = 100.0
    records[2]['params' if legacy else 'applied_params'].clear()
    width.value = 1.0

    assert opt.best is records[1]
    assert all(r['feasible'] is True for r in records)


@pytest.mark.parametrize('constrained', [False, True])
def test_below_target_measurement_and_error_classification_stay_unchanged(
    make_optimizer, constrained,
):
    opt = make_optimizer({}, {'q': 39.8}, {'q': 'Error: extraction failed'})
    opt.add_objective('q', maximize=True)
    if constrained:
        opt.add_constraint('q', min=40.0)
    missing, measured, failed = [
        opt.evaluate({'w': value}) for value in (1.0, 2.0, 3.0)
    ]

    assert opt.best is (None if constrained else measured)
    assert missing['status'] == measured['status'] == 'success'
    assert missing['feasible'] is measured['feasible'] is (not constrained)
    assert measured['metrics'] == {'q': 39.8}
    assert failed['status'] == 'metric_error'
    assert failed['error_type'] == 'MetricExtractionError'
    assert opt.failures == [failed]
    assert opt.history == [missing, measured, failed]


@pytest.mark.parametrize('sample', [{}, {'w': None}, {'w': 'unmeasured'}])
@pytest.mark.parametrize('legacy', [False, True])
def test_incomplete_recorded_variable_objective_has_no_best(
    make_optimizer, sample, legacy,
):
    opt = make_optimizer({})
    width = opt.space._vars['w']
    opt.add_objective(width)
    record = opt.evaluate({'w': 2.0})
    if legacy:
        del record['applied_params']
        record['params'] = sample
    else:
        record['applied_params'] = sample
    width.value = 3.0

    assert opt.best is None
    assert record['metrics'] == {}
    assert record['status'] == 'success'
    assert record['feasible'] is True


@pytest.mark.parametrize('mixed_first', [False, True])
def test_mixed_infinity_score_keeps_first_scalar_record(make_optimizer, mixed_first):
    finite = {'gain': 1, 'power': 1}
    mixed = {'gain': float('inf'), 'power': float('inf')}
    measurements = [mixed, finite] if mixed_first else [finite, mixed]
    opt = make_optimizer(*measurements).add_objective('gain', maximize=True).add_objective('power')
    records = opt.sweep(2, method='grid')
    assert opt.best is records[0]
    assert opt.pareto == records


@pytest.fixture
def collection_optimizer(tmp_path, monkeypatch):
    from silk.circuit.spec_report import CornerResults
    from tests.test_run_split import _replacement_bench

    def make(metrics, failures=None, abort=None):
        tb = _replacement_bench(tmp_path)
        tb.set_corners(['tt', 'ss'])

        def run_plan(planned, **kwargs):
            if abort is not None:
                raise abort
            reports = {key: SpecReport('op', 'amp', {'gain': 10, **values}) for key, values in metrics.items()}
            return CornerResults(reports, failed=failures)

        monkeypatch.setattr(tb, '_run_plan', run_plan)
        return Optimizer(tb, VariableSpace([Variable('x', value=1, bounds=(1, 2))]))

    return make


@pytest.mark.parametrize('reduction', ['worst', 'mean'])
@pytest.mark.parametrize('invalid', [float('nan'), None, 'unavailable', float('inf'), {}])
def test_collection_missing_and_nonfinite_objectives(collection_optimizer, reduction, invalid):
    metric = invalid if isinstance(invalid, dict) else {'reading': invalid}
    opt = collection_optimizer({'tt': {'reading': 3, 'diagnostic': float('nan')}, 'ss': metric})
    opt.add_objective('reading', reduction=reduction)
    record = opt.evaluate({})
    assert record['verification']['complete']
    assert record['feasible']
    objective, = record['objectives']
    if invalid == float('inf') and reduction == 'worst':
        assert objective['value'] == float('inf')
        assert objective['condition'] == 'ss'
        assert opt.best is record
    else:
        assert objective['value'] is None
        assert 'ss' in objective['reason']
        assert opt.best is None
        assert opt.pareto == []


def test_collection_complex_objective_requires_projection(collection_optimizer):
    opt = collection_optimizer({'tt': {'reading': 1j}, 'ss': {'reading': 2}}).add_objective('reading')
    with pytest.raises(ValueError, match='result.real or abs'):
        opt.evaluate({})


@pytest.mark.parametrize('kind', ['partial', 'all', 'missing', 'extra', 'aborted', 'extractor'])
def test_incomplete_collection_cannot_rank(collection_optimizer, kind):
    from silk.exceptions import SimulationError, SimulationConfigurationError

    metrics = {'tt': {'reading': 1}}
    failures = None
    abort = None
    if kind == 'partial':
        failures = {'ss': 'recorded failure'}
    elif kind == 'all':
        abort = SimulationError('all failed', failed={'tt': 'first error', 'ss': 'second error'})
    elif kind == 'extra':
        metrics.update(ss={'reading': 2}, ff={'reading': 3})
    elif kind == 'aborted':
        abort = SimulationConfigurationError('late configuration error')
    elif kind == 'extractor':
        metrics['ss'] = {'reading': 'Error: measurement failed'}
    opt = collection_optimizer(metrics, failures, abort).add_objective('reading', reduction='mean')
    record = opt.evaluate({})
    assert not record['verification']['complete']
    assert record['metrics'] is None
    assert opt.best is None
    assert opt.pareto == []
    rows = record['conditions']
    assert [row['key'] for row in rows[:2]] == ['tt', 'ss']
    if kind == 'extra':
        assert record['coverage']['unexpected_keys'] == ['ff']
        assert rows[-1]['metrics'] == {'gain': 10, 'reading': 3}
    else:
        assert record['objectives'][0]['value'] is None
    if kind in ('partial', 'all'):
        assert record['status'] == 'simulation_failure'
        assert record['coverage']['complete']
        assert record['coverage']['executed'] == 2
        assert rows[1]['error'] == (failures or abort.failed)['ss']
    elif kind == 'missing':
        assert record['status'] == 'success'
        assert record['feasible'] is None
        assert record['coverage']['missing'] == [{'key': 'ss', 'reason': 'no_result'}]
    elif kind == 'aborted':
        assert record['error_type'] == 'SimulationConfigurationError'
        assert all(record['coverage'][key] is None for key in ('executed', 'failed', 'skipped'))
        assert all(item['reason'] == 'run_aborted_without_collection'
                   for item in record['coverage']['missing'])
    elif kind == 'extractor':
        assert record['status'] == 'metric_error'
        assert rows[1]['error_type'] == 'MetricExtractionError'


def test_same_keys_with_different_coordinates_cannot_verify(collection_optimizer, monkeypatch):
    from silk.circuit.spec_report import CornerResults

    opt = collection_optimizer({}).add_objective('gain')
    reports = {key: SpecReport('op', 'amp', {'gain': 10}) for key in ('tt', 'ss')}

    def run_plan(planned, **kwargs):
        inventory = [dict(key=run.key, corner=run.corner, temperature=120.0,
                          supply=run.supply, supply_source=run.supply_source)
                     for run in planned]
        return CornerResults(reports, run_inventory=inventory)

    monkeypatch.setattr(opt.test, '_run_plan', run_plan)
    record = opt.evaluate({})
    assert record['coverage']['complete']
    assert not record['verification']['complete']
    assert record['conditions'][0]['temperature'] == 120.0
    assert opt.best is None


@pytest.mark.parametrize('kind', ['partial', 'all', 'missing', 'extra', 'aborted', 'extractor'])
def test_suite_retains_later_evidence_after_member_failure(
        collection_optimizer, monkeypatch, kind):
    from silk.exceptions import SimulationError

    metrics = {'tt': {'reading': 1}}
    failures = abort = None
    if kind == 'partial':
        failures = {'ss': 'recorded failure'}
    elif kind == 'all':
        abort = SimulationError('all failed', failed={'tt': 'first error', 'ss': 'second error'})
    elif kind == 'extra':
        metrics.update(ss={'reading': 2}, extra={'reading': 3})
    elif kind == 'aborted':
        abort = SimulationConfigurationError('late setup error')
    elif kind == 'extractor':
        metrics['ss'] = {'reading': 'Error: extraction failed'}
    collection = collection_optimizer(metrics, failures, abort)
    later = collection_optimizer({'tt': {}, 'ss': {}}).test
    later.set_corners(None)
    # The native method drives the scalar attempt. It accepts a cached report.
    monkeypatch.setattr(later, '_prepare_run', lambda *args, **kwargs:
                        SpecReport('op', 'amp', {'gain': 10, 'reading': 99, 'diagnostic': float('nan')}))
    opt = (Optimizer({'collection': collection.test, 'later': later}, collection.space)
           .add_objective('reading', test='collection'))
    rec = opt.evaluate({})
    assert rec['metrics'] is None
    assert rec['conditions'][-1]['test'] == 'later'
    assert rec['conditions'][-1]['metrics']['reading'] == 99
    assert rec['conditions'][-1]['key'] is None
    assert rec['verification']['tests'][1]['complete']
    assert not rec['verification']['complete']
    assert opt.best is None and opt.pareto == []
    assert rec['status'] == {
        'partial': 'simulation_failure', 'all': 'simulation_failure',
        'missing': 'success', 'extra': 'success', 'aborted': 'simulation_failure',
        'extractor': 'metric_error',
    }[kind]
    assert rec['feasible'] is None or kind == 'extra'
    if kind == 'missing':
        assert rec['objectives'][0]['value'] is None
        assert rec['coverage']['missing'] == [
            {'test': 'collection', 'key': 'ss', 'reason': 'no_result'}]
    elif kind == 'aborted':
        assert rec['coverage']['executed'] is None
    elif kind == 'extra':
        assert rec['coverage']['unexpected_keys'] == [{'test': 'collection', 'key': 'extra'}]


@pytest.mark.parametrize('failure', [
    SimulationConfigurationError('planner'), ValueError('planner'), UserWarning('planner'),
])
def test_suite_snapshots_all_targets_before_running(
        collection_optimizer, monkeypatch, failure):
    first = collection_optimizer({'tt': {}, 'ss': {}})
    second = collection_optimizer({'tt': {}, 'ss': {}})

    def refuse(**kwargs):
        raise failure

    def unexpected(*args, **kwargs):
        pytest.fail('a member ran before all targets were captured')

    monkeypatch.setattr(first.test, '_run_plan', unexpected)
    monkeypatch.setattr(second.test, '_plan_runs', refuse)
    opt = Optimizer({'first': first.test, 'second': second.test}, first.space)
    with pytest.raises(type(failure)) as caught:
        opt.evaluate({'x': 2})
    assert caught.value is failure
    assert opt.history == []
    assert first.space._vars['x'].value == 2


def test_suite_scalar_numeric_policy_and_logged_failures(collection_optimizer, monkeypatch):
    from silk.exceptions import CircuitError

    first = collection_optimizer({}).test
    second = collection_optimizer({}).test
    for test in (first, second):
        test.set_corners(None)

    def prepare_failure(*args, **kwargs):
        raise CircuitError('cannot prepare')

    def synthetic_prepare(metrics):
        return lambda *args, **kwargs: SpecReport('op', 'amp', {'gain': 10, **metrics})

    monkeypatch.setattr(first, '_prepare_run', prepare_failure)
    monkeypatch.setattr(second, '_prepare_run', synthetic_prepare({'reading': float('inf')}))
    space = VariableSpace([Variable('x', value=1, bounds=(1, 2))])
    opt = Optimizer({'first': first, 'second': second}, space)
    opt.add_objective('reading', reduction='mean', test='second')
    failed = opt.evaluate({})
    assert failed['status'] == 'netlist_error'
    assert failed['error_type'] == 'CircuitError'
    assert "'first'" in failed['error']
    assert failed['conditions'][1]['metrics']['reading'] == float('inf')
    rejected = opt.evaluate({'x': 0})
    assert rejected['status'] == 'parameter_error'
    assert rejected['conditions'] == rejected['verification']['tests'] == []
    assert rejected['coverage']['planned'] is None
    assert opt.best is None

    monkeypatch.setattr(first, '_prepare_run', synthetic_prepare({}))
    success = opt.evaluate({})
    assert success['objectives'][0]['value'] == float('inf')
    assert success['objectives'][0]['condition'] is None
    assert opt.best is success
    opt.add_objective('reading', test='first')
    assert opt.best is None and opt.pareto == []
    assert len(opt.history) == 3


@pytest.mark.parametrize('last', [float('nan'), True, 2j, float('inf')])
def test_fixed_look_sigma_needs_two_finite_real_samples(tmp_path, pdk, last):
    from silk.simulation.variation import Normal
    from tests._variation_bench import chip

    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, .001)}, n=1)
    tb.set_monte_carlo(2, seed=11)
    readings = iter((1.0, last))
    tb.add_metric('reading', lambda ckt: next(readings))
    opt = Optimizer(tb, VariableSpace([Variable('size', value=1, bounds=(1, 2))]))
    opt.add_objective('reading', sigma=0)

    record = opt.evaluate({'size': 1}, sampling='explore', sample_counts=(1, 2))
    first, final = record['scheduling']['escalation']['observations']
    assert first['provisional_values'] == final['provisional_values'] == [None]
    assert record['verification']['complete']
    assert record['objectives'][0]['value'] is None
    assert opt.best is None and opt.pareto == []


def test_weighted_ranking_retains_infinite_values_and_excludes_missing_evidence(make_optimizer):
    opt = make_optimizer({'q': float('inf')}, {'q': float('nan')}, {}, {'q': float('-inf')})
    opt.add_objective('q', weight=1e308)
    positive, _, _, negative = [opt.evaluate({}) for _ in range(4)]
    assert opt._weighted_score([positive['metrics']['q']]) == float('inf')
    assert opt.best is negative
    assert opt.pareto == [negative]


@pytest.mark.parametrize(('readings', 'expected'), [
    ([7], 7), ([1e308, 1e308], 1e308), ([1, 9], 5),
    ([1, None], None), ([1, float('nan')], None), ([1, float('inf')], None),
])
def test_percentile_numeric_controls(make_optimizer, readings, expected):
    opt = make_optimizer()
    rows = [dict(point='tt', key=('tt', i), status='success', metrics={'q': value})
            for i, value in enumerate(readings)]
    points = [dict(key='tt', planned=len(rows), trials=len(rows))]
    result, = opt._mc_objective_readings(
        rows, points, 'q', 'metric', dict(statistic='percentile', percentile=50))
    assert result['value'] == expected
    assert (result['reason'] is None) == (expected is not None)
