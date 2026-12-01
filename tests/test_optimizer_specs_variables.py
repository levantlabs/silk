"""Optimizer limits follow declarations and variable values follow samples."""
from types import SimpleNamespace

import pytest

from silk import Variable
from silk.optimize import Optimizer, VariableSpace
from tests._env import needs_ngspice


def make_optimizer(specs=(), metrics=None):
    var = Variable('bias', value=2.0, bounds=(1.0, 3.0))
    test = SimpleNamespace(_specs=list(specs),
                           run=lambda **kw: {'metrics': dict(metrics or {})})
    return Optimizer(test, VariableSpace({'sample_bias': var})), var


def spec(op='>', target=2.0, name='gain limit', metric='gain'):
    return dict(name=name, metric=metric, op=op, target=target)


def test_variable_objective_constraint_and_training_use_sample():
    opt, var = make_optimizer(metrics={'sample_bias': -100})
    opt.add_objective(var).add_constraint(var, min=1.5)
    low = opt.evaluate({'sample_bias': 1.0})
    best = opt.evaluate({'sample_bias': 2.0})
    opt.evaluate({'sample_bias': 3.0})
    assert low['feasible'] is False
    assert opt.best is best
    assert [opt._record_params(r)['sample_bias'] for r in opt.history] == [1.0, 2.0, 3.0]
    assert opt.summary()['objectives'] == [
        {'name': 'sample_bias', 'goal': 'minimize', 'value_source': 'variable',
         'reduction': 'worst', 'weight': 1.0}]
    assert opt.feasible({}, params={'sample_bias': 2.0})


def test_variable_nan_is_not_best():
    opt, var = make_optimizer()
    opt.add_objective(var)
    bad = opt.evaluate({'sample_bias': float('nan')})
    good = opt.evaluate({'sample_bias': 2.0})
    assert bad['status'] == 'parameter_error'
    assert opt.best is good


def test_foreign_variable_rejected():
    opt, var = make_optimizer()
    foreign = Variable('bias', value=2.0, bounds=(1.0, 3.0))
    for method in (opt.add_objective, opt.add_constraint):
        with pytest.raises(ValueError, match='VariableSpace'):
            method(foreign)


@pytest.mark.parametrize('op,value,expected', [
    ('>', 2, False), ('>=', 2, True), ('<', 2, False),
    ('<=', 2, True), ('==', 2, True), ('==', 3, False),
    ('>', float('nan'), False),
])
def test_specs_constrain_by_default(op, value, expected):
    opt, _ = make_optimizer([spec(op)], {'gain': value})
    assert opt.evaluate({'sample_bias': 2})['feasible'] is expected


def test_explicit_override_replaces_all_specs_on_metric():
    opt, _ = make_optimizer([spec('>', 2), spec('<', 2.5, 'upper')], {'gain': 3})
    opt.add_constraint('gain', min=1)
    record = opt.evaluate({'sample_bias': 2})
    assert record['feasible'] is True
    limits = record['constraints']
    assert len(limits) == 1
    assert limits[0]['source'] == 'explicit constraint'
    assert limits[0]['overrides'] == ['gain limit', 'upper']
    assert opt.summary()['constraints'] == limits


@pytest.mark.parametrize('op,target,amount,tightened', [
    ('>', 60, 3, 63), ('>=', 60, 3, 63),
    ('<', .005, .001, .004), ('<=', .005, .001, .004),
])
def test_margin_direction_and_provenance(op, target, amount, tightened):
    opt, _ = make_optimizer([spec(op, target)])
    assert opt.add_margin('gain limit', amount) is opt
    limit = opt.summary()['constraints'][0]
    assert limit['target'] == pytest.approx(tightened)
    assert limit['op'] == op
    assert limit['source'] == 'spec+margin'
    assert limit['spec_name'] == 'gain limit'
    assert limit['margin'] == amount
    assert opt.feasible({'gain': tightened}) is (op in ('>=', '<='))


@pytest.mark.parametrize('amount', [-1, float('nan'), float('inf')])
def test_invalid_margin_rejected(amount):
    opt, _ = make_optimizer([spec()])
    with pytest.raises(ValueError, match='nonnegative|finite'):
        opt.add_margin('gain limit', amount)


def test_unknown_and_equality_margin_errors():
    opt, _ = make_optimizer([spec('==')])
    with pytest.raises(ValueError, match='Unknown.*gain limit'):
        opt.add_margin('missing', 1)
    with pytest.raises(ValueError, match='=='):
        opt.add_margin('gain limit', 1)


def test_history_keeps_limit_snapshot():
    opt, _ = make_optimizer([spec()], {'gain': 3})
    old = opt.evaluate({'sample_bias': 2})
    opt.add_margin('gain limit', 2)
    new = opt.evaluate({'sample_bias': 2})
    assert old['constraints'][0]['source'] == 'spec'
    assert old['feasible'] is True
    assert new['feasible'] is False


def test_margin_override_order_and_multiple_specs():
    opt, _ = make_optimizer([spec('>', 1), spec('<', 3, 'upper')])
    opt.add_margin('gain limit', .5).add_margin('upper', .5)
    assert opt.feasible({'gain': 2})
    assert not opt.feasible({'gain': 2.6})
    opt.add_constraint('gain', max=4)
    opt.add_margin('upper', 2)
    assert opt.feasible({'gain': 3.5})
    assert opt.summary()['constraints'][0]['source'] == 'explicit constraint'


def test_missing_variable_constraint_does_not_read_live_value():
    opt, var = make_optimizer()
    opt.add_constraint(var, min=1)
    assert not opt.feasible({})


def test_repeated_margin_replaces_and_ambiguous_name_rejected():
    opt, _ = make_optimizer([spec()])
    opt.add_margin('gain limit', 1).add_margin('gain limit', 2)
    assert opt.summary()['constraints'][0]['target'] == 4
    opt.test._specs.append(spec('<', 10))
    with pytest.raises(ValueError, match='ambiguous'):
        opt.add_margin('gain limit', 1)


def test_variable_constraint_does_not_override_same_named_metric_spec():
    opt, var = make_optimizer([spec(metric='sample_bias')], {'sample_bias': 1})
    opt.add_constraint(var, min=1)
    assert opt.evaluate({'sample_bias': 2})['feasible'] is False
    assert len(opt.summary()['constraints']) == 2


@needs_ngspice
@pytest.mark.parametrize('mode', ['evaluate', 'sweep', 'prepared_batch'])
def test_real_testbench_specs_variables_and_margin(tmp_path, mode):
    from tests.test_optimizer_parallel import _build_variable_lowpass_tb

    _, tb, resistance = _build_variable_lowpass_tb(str(tmp_path), 'limits')
    opt = Optimizer(tb, VariableSpace([resistance]))
    opt.add_objective(resistance).add_constraint(resistance, min=500)
    # Tighten the fixture's deliberately permissive measured spec to > 0 V.
    opt.add_margin('settles', 1e9)
    if mode == 'sweep':
        records = opt.sweep(3, method='grid', n_workers=1)
    elif mode == 'prepared_batch':
        records = opt._evaluate_points(
            [{'r': r} for r in (200, 10100, 20000)], 'tt', resolved=1)
        opt.history.extend(records)
    else:
        records = [opt.evaluate({'r': r}) for r in (200, 10100, 20000)]
    assert all(r['status'] == 'success' for r in records)
    assert [r['feasible'] for r in records] == [False, True, True]
    assert opt.best is records[1]
    assert resistance.value == 20000
    for record in records:
        assert record['constraints'][0]['source'] == 'spec+margin'
        assert record['constraints'][0]['target'] == 0
    assert [r['applied_params']['r'] for r in records] == [200, 10100, 20000]


def test_variable_uses_applied_sample_after_resolution_snapping():
    var = Variable('bias', value=1, bounds=(1, 3), resolution=1)
    test = SimpleNamespace(run=lambda **kw: {'metrics': {'actual': var.value}})
    opt = Optimizer(test, VariableSpace([var])).add_objective(var)
    opt.add_constraint(var, max=1.8)
    record = opt.evaluate({'bias': 1.6})
    assert record['metrics']['actual'] == 2
    assert record['feasible'] is False
    assert record['params'] == {'bias': 1.6}
    assert record['applied_params'] == {'bias': 2}
    assert [r['applied_params']['bias'] for r in opt.successes] == [2]


def test_legacy_history_records_remain_readable():
    opt, var = make_optimizer()
    opt.add_objective(var)
    old = dict(id=0, params={'sample_bias': 2}, corner='tt',
               status='success', metrics={}, feasible=True)
    opt.history.append(old)
    assert opt.best is old
    assert opt._record_params(old) == {'sample_bias': 2}
    assert old.get('constraints') is None  # historical limits are unknown


def test_best_rechecks_explicit_limits_and_preserves_history(monkeypatch):
    from copy import deepcopy

    opt, var = make_optimizer()
    opt.test.run = lambda **kw: {'metrics': {'voltage': var.value * 2 - 2}}
    opt.add_objective('voltage').add_constraint('voltage', min=1)
    low = opt.evaluate({'sample_bias': 1.5})  # 1 V
    high = opt.evaluate({'sample_bias': 3})  # 4 V
    assert opt.best is low
    opt.add_constraint('voltage', min=3)
    assert opt.best is high
    middle = opt.evaluate({'sample_bias': 2.5})  # 3 V
    assert opt.best is middle
    opt.add_constraint('voltage', min=5)
    assert opt.best is None
    excluded = opt.evaluate({'sample_bias': 2})  # 2 V, historically infeasible
    opt.add_constraint('voltage', min=2)
    frozen = deepcopy(opt.history)
    monkeypatch.setattr(opt.test, 'run', lambda **kw: pytest.fail('selection ran test'))
    monkeypatch.setattr(opt.space, 'apply', lambda *a: pytest.fail('selection applied params'))
    assert opt.best is excluded
    assert excluded['feasible'] is False
    assert opt.summary()['best'] is excluded
    assert opt.summary()['feasible_count'] == 3
    assert opt.history == frozen
    assert opt.best is excluded


@pytest.mark.parametrize('op,expected', [
    ('>', False), ('>=', True), ('<', False), ('<=', True), ('==', True),
])
def test_best_uses_changed_specs_and_override(op, expected):
    opt, _ = make_optimizer(metrics={'gain': 2})
    opt.add_objective('gain')
    record = opt.evaluate({'sample_bias': 2})
    opt.test._specs.append(spec(op, 2))
    assert opt.best is (record if expected else None)
    opt.add_constraint('gain', min=2, max=2)
    assert opt.best is record


def test_best_follows_changed_margin_and_spec_target():
    opt, _ = make_optimizer([spec('>=', 2)], {'gain': 3})
    opt.add_objective('gain')
    record = opt.evaluate({'sample_bias': 2})
    opt.add_margin('gain limit', 2)
    assert opt.best is None
    opt.add_margin('gain limit', 1)
    assert opt.best is record
    opt.test._specs[0]['target'] = 3
    assert opt.best is None
    opt.add_constraint('gain', min=3)
    opt.add_margin('gain limit', 10)
    assert opt.best is record


@pytest.mark.parametrize('legacy', [False, True])
def test_best_variable_limits_use_recorded_alias_not_live_value(legacy):
    opt, var = make_optimizer()
    opt.add_objective(var).add_constraint(var, min=2)
    low = opt.evaluate({'sample_bias': 1})
    high = opt.evaluate({'sample_bias': 3})
    if legacy:
        for record in opt.history:
            del record['applied_params']
    else:
        # Requested values must not override the applied sample.
        low['params']['sample_bias'] = 3
        high['params']['sample_bias'] = 1
    var.value = 1
    opt.add_constraint(var, min=1, max=2)
    assert opt.best is low
    assert low['feasible'] is False
    opt.add_constraint(var, min=2)
    assert opt.best is high


@pytest.mark.parametrize('source', ['metric', 'variable'])
@pytest.mark.parametrize('sample', [{}, {'value': None}, {'value': 'unknown'},
                                    {'value': float('nan')}])
def test_best_rejects_missing_new_constraint_values(source, sample):
    opt, var = make_optimizer(metrics={'gain': 2})
    opt.add_objective('gain')
    record = opt.evaluate({'sample_bias': 2})
    assert opt.best is record
    if source == 'variable':
        record['applied_params'] = {'sample_bias': sample['value']} if sample else {}
        opt.add_constraint(var, min=1)
    else:
        record['metrics'].update(sample)
        opt.add_constraint('value', min=1)
    assert opt.best is None
    assert record['feasible'] is True


def test_best_resolves_current_constraints_once(monkeypatch):
    from unittest.mock import Mock

    opt, var = make_optimizer()
    opt.add_objective(var)
    records = [opt.evaluate({'sample_bias': v}) for v in (1, 2, 3)]
    resolve = Mock(wraps=opt._effective_constraints)
    monkeypatch.setattr(opt, '_effective_constraints', resolve)
    assert opt.best is records[0]
    resolve.assert_called_once_with()
    opt._objectives.clear()
    resolve.reset_mock()
    assert opt.best is None
    resolve.assert_not_called()


def test_best_new_complex_constraint_keeps_refusal():
    opt, _ = make_optimizer(metrics={'gain': 2, 'phase': 1+2j})
    opt.add_objective('gain')
    opt.evaluate({'sample_bias': 2})
    opt.add_constraint('phase', min=0)
    with pytest.raises(ValueError, match='complex'):
        _ = opt.best


@pytest.mark.parametrize('conflict', ['grouped', 'inherited_supply'])
def test_overlap_preflight_uses_identity_before_apply(tmp_path, monkeypatch, conflict):
    from silk.exceptions import SimulationConfigurationError
    from tests.test_run_split import _replacement_bench

    tb = _replacement_bench(tmp_path)
    rail = Variable('rail', value=1, bounds=(0, 3))
    tb.netlist.sig_sources_dict['vd'].dc = rail * 2
    if conflict == 'grouped':
        tb.set_temperatures([27, 85])
        tb.set_variable_values(rail, [1, 1.5]).set_groups([[rail, 'temperature']])
    else:
        tb.module.set_supply_voltages([1.2, 1.8], source='vd')
    opt = Optimizer(tb, VariableSpace({'alias': rail}))

    def forbidden(*args, **kwargs):
        pytest.fail('overlap reached sampling, application or preparation')

    monkeypatch.setattr(opt.space, 'apply', forbidden)
    monkeypatch.setattr(opt.space, '_sample', forbidden)
    monkeypatch.setattr(tb, '_prepare_run', forbidden)
    for operation in (lambda: opt.evaluate({'alias': 2}), lambda: opt.sweep(2)):
        with pytest.raises(SimulationConfigurationError, match="'rail'.*both a design variable"):
            operation()
    assert rail.value == 1
    assert opt.history == []
    assert not list(tmp_path.rglob('*.cir'))


def test_collection_limits_and_current_ranking(tmp_path, monkeypatch):
    from copy import deepcopy
    from silk.circuit.spec_report import CornerResults, SpecReport
    from tests.test_run_split import _replacement_bench

    tb = _replacement_bench(tmp_path)
    tb.set_corners(['tt', 'ss'])
    tb.add_metric('response', lambda ckt: 0)
    tb.add_spec('minimum', 'response', '>', 2)
    tb.add_spec('maximum', 'response', '<=', 5)
    design = Variable('design', value=1, bounds=(1, 3), resolution=0.5)
    unrelated = Variable('design', value=1, bounds=(1, 3))
    tb.netlist.sig_sources_dict['vg'].dc = unrelated
    tb.set_variable_values(unrelated, [1, 2])

    def run_plan(planned, **kwargs):
        reports = {}
        for run in planned:
            gain = 2 if run.corner == 'tt' else 4
            report = SpecReport('op', 'amp', {'gain': 10, 'response': gain})
            report.check('minimum', 'response', '>', 2)
            reports[run.key] = report
        return CornerResults(reports)

    monkeypatch.setattr(tb, '_run_plan', run_plan)
    opt = Optimizer(tb, VariableSpace([design]))
    opt.add_objective('response', reduction='mean').add_constraint(design, min=1.5)
    record = opt.evaluate({'design': 1.6})
    assert record['applied_params']['design'] == 1.5
    assert not record['feasible']
    assert record['objectives'][0]['value'] == 3
    snapshot = deepcopy(record)
    opt.add_constraint('response', min=2, max=5)
    opt.add_objective(design, reduction='mean', weight=2)
    assert opt.best is record
    assert opt.pareto == [record]
    assert any(not check['passed'] for row in record['conditions'] for check in row['checks'])
    assert record == snapshot
    tb.set_corners(['tt'])
    assert opt.best is None
    assert opt.pareto == []


@pytest.mark.parametrize('conflict', ['grouped', 'supply', 'monte_carlo'])
def test_suite_validates_later_member_before_applying(
        tmp_path, monkeypatch, conflict):
    from silk.exceptions import SimulationConfigurationError
    from tests.test_run_split import _replacement_bench

    first = _replacement_bench(tmp_path / 'first')
    second = _replacement_bench(tmp_path / 'second')
    design = Variable('rail', value=1, bounds=(0, 3))
    second.netlist.sig_sources_dict['vd'].dc = design * 2
    if conflict == 'grouped':
        second.set_temperatures([27, 85])
        second.set_variable_values(design, [1, 1.5]).set_groups([[design, 'temperature']])
    elif conflict == 'supply':
        second.module.set_supply_voltages([1.2, 1.8], source='vd')
    else:
        second.set_variable_values(design, [1, 1.5]).set_monte_carlo(n=2)
    opt = Optimizer({'first': first, 'later': second}, VariableSpace([design]))

    def forbidden(*args, **kwargs):
        pytest.fail('invalid suite reached application, sampling or preparation')

    monkeypatch.setattr(opt.space, 'apply', forbidden)
    monkeypatch.setattr(opt.space, '_sample', forbidden)
    monkeypatch.setattr(first, '_prepare_run', forbidden)
    for operation in (lambda: opt.evaluate({'rail': 2}), lambda: opt.sweep(2)):
        with pytest.raises(SimulationConfigurationError, match='both a design variable'):
            operation()
    assert opt.history == []
    assert not list(tmp_path.rglob('*.cir'))


def test_suite_limit_qualification_and_feasible_shape(tmp_path, monkeypatch):
    from silk.circuit.spec_report import CornerResults, SpecReport
    from tests.test_run_split import _replacement_bench

    left = _replacement_bench(tmp_path / 'left')
    right = _replacement_bench(tmp_path / 'right')
    design = Variable('reading', value=2, bounds=(1, 3))
    foreign = Variable('reading', value=2, bounds=(1, 3))
    for tb in (left, right):
        tb.set_corners(['tt', 'ss'])
        tb.add_metric('reading', lambda ckt: 0)
        tb.add_metric('offset', lambda ckt: 0)
        tb.add_spec('floor', 'reading', '>', 1)
        tb.add_spec('offset is zero', 'offset', '==', 0)

    def run_plan(planned, **kwargs):
        return CornerResults({run.key: SpecReport(
            'op', 'amp', {'gain': 10, 'reading': 2 if run.corner == 'tt' else 4, 'offset': 0})
            for run in planned})

    for tb in (left, right):
        monkeypatch.setattr(tb, '_run_plan', run_plan)
    opt = Optimizer({'left': left, 'right': right}, VariableSpace([design]))
    with pytest.raises(ValueError, match='left.*right'):
        opt.add_constraint('reading', min=0)
    with pytest.raises(ValueError, match='left.*right'):
        opt.add_margin('floor', 1, test='other')
    with pytest.raises(ValueError, match='design-global'):
        opt.add_objective(design, test='right')
    with pytest.raises(ValueError, match='exactly once'):
        opt.add_constraint(foreign, min=0)
    assert opt.summary()['objectives'] == []
    assert len(opt.summary()['constraints']) == 6
    opt.add_constraint('reading', min=1, test='left')
    opt.add_constraint(design, min=2)
    opt.add_margin('floor', 1, test='right')
    opt.add_objective('reading', test='right').add_objective(design)
    obs = {'left': {'gain': 10, 'reading': 1, 'offset': 0},
           'right': {'gain': 10, 'reading': 3, 'offset': 0}}
    assert opt.feasible(obs, {'reading': 2})
    assert not opt.feasible(obs, {'reading': 1})
    with pytest.raises(ValueError, match='missing.*right.*unexpected.*extra'):
        opt.feasible({'left': obs['left'], 'extra': {}})
    record = opt.evaluate({})
    assert not record['feasible']
    assert record['objectives'][0]['condition'] == {'test': 'right', 'key': 'ss'}
    assert [row['feasible'] for row in record['conditions']] == [True, True, False, True]
    assert [limit['test'] for limit in record['constraints']] == [
        'left', 'left', 'left', 'right', 'right', 'right', None]
    opt.add_margin('floor', 0.5, test='right')
    assert opt.best is record
    right.set_corners(['tt'])
    assert opt.best is None


@pytest.mark.parametrize(('method', 'arguments', 'keywords', 'message'), [
    ('add_objective', ('gain',), {'percentile': True}, 'percentile'),
    ('add_objective', ('gain',), {'percentile': 100.1}, 'percentile'),
    ('add_objective', ('gain',), {'sigma': float('inf')}, 'sigma'),
    ('add_objective', ('gain',), {'statistic': 'mean', 'sigma': 1}, 'only one'),
    ('add_objective', ('gain',), {'statistic': 'yield'}, 'name=None'),
    ('add_objective', (None,), {'statistic': 'mean'}, 'metric name'),
    ('add_constraint', ('gain',), {'confidence': .95}, 'yield constraint'),
    ('add_constraint', (None,), {'statistic': 'yield'}, 'min or max'),
    ('add_constraint', (None,), {'statistic': 'yield', 'min': .8, 'max': .7}, 'at most'),
    ('add_constraint', (None,), {'statistic': 'yield', 'min': False}, 'min'),
    ('add_constraint', (None,), {'statistic': 'yield', 'min': 0, 'confidence': 1}, 'confidence'),
])
def test_invalid_optimizer_statistical_options_are_atomic(method, arguments, keywords, message):
    opt, _ = make_optimizer()
    before = opt.summary()
    with pytest.raises((ValueError, TypeError), match=message):
        getattr(opt, method)(*arguments, **keywords)
    assert opt.summary() == before


def test_statistical_selector_refuses_custom_run_before_applying():
    from silk.exceptions import MonteCarloError

    opt, var = make_optimizer(metrics={'yield': .7})
    opt.add_objective('yield')
    record = opt.evaluate({'sample_bias': 2})
    assert opt.best is record
    opt.add_objective(None, statistic='yield', maximize=True)
    with pytest.raises(MonteCarloError, match='require declared Monte Carlo'):
        opt.evaluate({'sample_bias': 3})
    assert var.value == 2
    assert opt.history == [record]
    assert opt.best is None


@pytest.mark.parametrize('positional', [('yield',), ('yield', .95)])
def test_optimizer_add_constraint_statistical_arguments_are_keyword_only(positional):
    opt, _ = make_optimizer()
    opt.add_constraint('gain', min=1)
    before = opt.summary()
    with pytest.raises(TypeError, match='positional'):
        opt.add_constraint(None, .5, None, *positional)
    assert opt.summary() == before


@pytest.mark.parametrize('archive', [False, True])
def test_fixed_looks_restore_each_design_and_use_effective_checks(tmp_path, pdk, archive):
    from silk.optimize import query_results
    from silk.simulation.variation import Normal
    from tests._variation_bench import chip

    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, .001)}, n=1)
    tb.set_monte_carlo(4, seed=11, output_mode='new')
    design = Variable('size', value=1, bounds=(1, 3))
    tb.add_metric('size_seen', lambda ckt: design.value)
    tb.add_spec('minimum size', 'size_seen', '>=', 1)
    path = tmp_path / 'fixed-look.sqlite'
    opt = Optimizer(tb, VariableSpace([design]), db_path=path if archive else None)
    opt.add_margin('minimum size', 1)
    opt.add_constraint(None, statistic='yield', min=1)
    opt.add_objective('size_seen', statistic='mean')

    low, high = opt.sweep(2, method='grid', sampling='explore', keep=2, sample_counts=(2, 4))
    assert low['feasible'] is False and high['feasible'] is True
    assert [row['metrics']['size_seen'] for row in high['conditions']] == [3] * 4
    assert [row['metrics']['size_seen'] for row in low['conditions'][:2]] == [1] * 2
    assert high['verification']['monte_carlo'][0]['checks'][0]['target'] == 2
    assert opt.best is high
    if archive:
        rows = query_results(path, optimizer=opt)
        expected = {
            (record['id'], condition['key']): condition
            for record in (low, high)
            for condition in record['conditions']
            if condition['status'] == 'success'
        }
        assert len(rows) == len(expected)
        assert {(row['candidate_id'], row['key']) for row in rows} == expected.keys()
        for row in rows:
            condition = expected[row['candidate_id'], row['key']]
            assert row['metrics'] == condition['metrics']
            assert row['sample_index'] == row['key'][1]
            assert row['seed'] == condition['seed']
            assert row['base_seed'] == condition['base_seed']
            assert row['waveform_status'] == 'deleted'
        assert not list(tmp_path.rglob('*.raw'))


def test_fixed_looks_refuse_changed_declaration_after_an_observed_prefix(tmp_path, pdk):
    from silk.exceptions import MonteCarloError
    from silk.simulation.variation import Normal
    from tests._variation_bench import chip

    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, .001)}, n=1)
    tb.set_monte_carlo(6, seed=11)
    opt = Optimizer(tb, VariableSpace([Variable('size', value=1, bounds=(1, 3))]))

    def strategy(history, remaining, *, budget, seed):
        if budget['look_index'] == 1:
            tb.set_monte_carlo(8, seed=11)
        return [row['work_key'] for row in remaining]

    with pytest.raises(MonteCarloError, match='declarations changed'):
        opt.evaluate({'size': 2}, sampling=strategy, sample_counts=(2, 4, 6))
    record, = opt.history
    assert record['coverage']['planned'] == 6 and record['coverage']['executed'] == 2
    assert [row['key'] for row in record['coverage']['missing']] == [('tt', i) for i in range(2, 6)]


def _checked_archive_bench(folder, *, fixed_load=2000, selected=None):
    from silk.elements import elements
    from tests.circuit.test_selected_testbench import leaf, root

    dut, bench = leaf(folder)
    bias = Variable('bias', value=1000, bounds=(500, 2000))
    rail = Variable('rail_v', value=0.5, bounds=(0.25, 1.0))
    dut.update_element('r', ['value'], [bias])
    dut.add(elements.resistor('fixed', p='out', n='vss', value=fixed_load))
    bench.netlist.sig_sources_dict['rail'].dc = rail
    bench.set_variable_values(rail, [0.25, 0.75])
    dut.simulator = 'behavioral'
    top = None
    if selected is not None:
        top = root(folder)
        top.add_module(dut, 'low', out='a', vss='0')
        top.add_module(dut, 'high', out='b', vss='0')
        bench = top.get_test('step', instance=selected)
    return dut, top, bench, bias, rail


def test_measurement_fingerprint_revalidates_definition_payload(tmp_path):
    from copy import deepcopy

    from silk.db.identity import _fingerprint_structure, validate_structure_payload
    from silk.db.structure_tracker import snapshot_structure
    from silk.exceptions import EvidenceMismatchError

    dut, _, bench, _, _ = _checked_archive_bench(tmp_path)
    try:
        scheme, digest, structure = snapshot_structure(bench.netlist)
        expected = {name: definition['hash'] for name, definition in structure['modules'].items()}
        assert validate_structure_payload(scheme, digest, structure) == expected

        forged = deepcopy(structure)
        definition = next(iter(forged['modules'].values()))
        definition['passives'][0]['value'] = 999
        # The root v4 digest uses the supplied module hashes. Validation
        # recomputes those hashes from the corresponding definition bodies.
        assert _fingerprint_structure(forged)[0].digest == digest
        with pytest.raises(EvidenceMismatchError, match='Stored module hash'):
            validate_structure_payload(scheme, digest, forged)
    finally:
        dut.close()


@pytest.mark.parametrize('selected', [None, 'low'])
def test_checked_optimizer_read_restores_archived_design_and_conditions(
        tmp_path, monkeypatch, selected):
    from silk.circuit.module_test import ModuleTestbench
    from silk.optimize import query_results

    source = _checked_archive_bench(tmp_path / 'source', selected=selected)
    rebuilt = _checked_archive_bench(tmp_path / 'rebuilt', selected=selected)
    _, _, bench, bias, rail = source
    rebuilt_dut, rebuilt_top, rebuilt_bench, rebuilt_bias, rebuilt_rail = rebuilt
    path = tmp_path / 'measurements.sqlite'
    design_path = tmp_path / 'design.sqlite'
    rebuilt_root = rebuilt_top if rebuilt_top is not None else rebuilt_dut
    rebuilt_root._db_path = design_path
    opt = Optimizer(bench, VariableSpace([bias]), db_path=path)
    fresh_opt = Optimizer(rebuilt_bench, VariableSpace([rebuilt_bias]))

    def refuse_runtime(*args, **kwargs):
        pytest.fail('Checked read must not prepare or simulate a run')

    try:
        opt.evaluate({'bias': 700})
        opt.evaluate({'bias': 1500})
        rebuilt_root.create_circuit_version()
        design_bytes = design_path.read_bytes()
        monkeypatch.setattr(ModuleTestbench, '_prepare_run', refuse_runtime)
        monkeypatch.setattr(ModuleTestbench, '_simulate_run', refuse_runtime)
        before = sorted(tmp_path.rglob('*'))
        rows = query_results(path, optimizer=opt)
        assert query_results(path, optimizer=fresh_opt) == rows
        assert sorted(tmp_path.rglob('*')) == before
        assert design_path.read_bytes() == design_bytes
        assert bias.value == 1500 and rebuilt_bias.value == 1000
        assert rail.value == rebuilt_rail.value == 0.5
        assert not fresh_opt.history
        assert [row['metrics']['level'] for row in rows] == pytest.approx(
            [0.25, 0.75, 0.25, 0.75])
        assert rows[0]['variables'] == [['rail_v', 0.25]]
        assert rows[0]['key'] == ('tt', None, None, (('rail_v', 0.25),))
        assert len({row['structure_hash'] for row in rows}) == 4
    finally:
        for dut, top, *_ in (source, rebuilt):
            if top is not None:
                top.close()
            dut.close()


@pytest.mark.parametrize(
    ('change', 'message'),
    [('fixed', r'parameter high\.fixed\.value'), ('variable', r'variable binding design\.bias'),
     ('placement', 'placement.*low'), ('pin', r'connection low\.out'),
     ('bench', 'added passive injected')],
)
def test_checked_optimizer_read_names_circuit_mismatch(tmp_path, change, message):
    from silk.elements import elements
    from silk.exceptions import EvidenceMismatchError
    from silk.optimize import query_results

    source = _checked_archive_bench(tmp_path / 'source', selected='low')
    rebuilt = _checked_archive_bench(
        tmp_path / 'rebuilt', fixed_load=3000 if change == 'fixed' else 2000,
        selected='high' if change == 'placement' else 'low')
    _, _, bench, bias, _ = source
    _, rebuilt_top, rebuilt_bench, rebuilt_bias, _ = rebuilt
    if change == 'pin':
        rebuilt_top.connect_module('low', out='rewired')
    if change == 'bench':
        rebuilt_bench.netlist.add(elements.resistor('injected', p='out', n='0', value=1000))
    path = tmp_path / 'measurements.sqlite'
    opt = Optimizer(bench, VariableSpace([bias]), db_path=path, archive_waveforms=True)
    if change == 'variable':
        # Same current value and same name, but the optimizer owns a
        # different knob from the one bound in the circuit.
        rebuilt_bias = Variable('bias', value=1000, bounds=(500, 2000))
    fresh_opt = Optimizer(rebuilt_bench, VariableSpace([rebuilt_bias]))

    try:
        opt.evaluate({'bias': 1000})
        with pytest.raises(EvidenceMismatchError, match=message):
            query_results(path, optimizer=fresh_opt)
        assert len(query_results(path)) == 2
        assert not fresh_opt.history
    finally:
        for dut, top, *_ in (source, rebuilt):
            top.close()
            dut.close()
