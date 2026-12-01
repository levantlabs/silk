from pathlib import Path
from silk import PortDir, sources
from silk.metrics import final_value
from silk.signals.rawfile import read_rawfile
from silk.exceptions import VariationError
from silk.simulation.variation import bench_key
import numpy as np
import pytest
from silk.circuit.modules import Module
from silk.exceptions import MonteCarloError
from silk.simulation import DC, Transient
from silk.simulation.variation import Normal, Uniform, draw_u, mismatch_key, process_key
from tests._variation_bench import add_offset, adder, chip

SIGMA = 1e-3


def values(mc, n=3):
    return {key: [mc[key].metrics[f'y{k}'] for k in range(n)] for key in mc.keys()}


def expected(seed, index, segments, nominal=0.0, sigma=SIGMA):
    return Normal(nominal=nominal, sigma=sigma).resolve().at(
        draw_u(mismatch_key(seed, index, segments, 'offset')))


def test_each_instance_draws_its_own_value_by_the_scheme(pdk, tmp_path):
    _, tb = chip(pdk, tmp_path, {'offset': Normal(nominal=0.0, sigma=SIGMA)})
    mc = tb.set_monte_carlo(n=4, seed=3).run()
    got = values(mc)
    assert len(got) == 4
    for (corner, index), ys in got.items():
        assert len(set(ys)) == 3
        assert ys == pytest.approx([expected(3, index, (f'c{k}',)) for k in range(3)],
                                   rel=1e-9, abs=1e-15)


def test_same_seed_reproduces_and_another_seed_differs(pdk, tmp_path):
    _, tb = chip(pdk, tmp_path, {'offset': Normal(nominal=0.0, sigma=SIGMA)})
    a = values(tb.set_monte_carlo(n=3, seed=1).run())
    b = values(tb.set_monte_carlo(n=3, seed=1).run())
    c = values(tb.set_monte_carlo(n=3, seed=2).run())
    assert a == b and a != c


def test_unrelated_block_changes_no_draw(pdk, tmp_path):
    _, tb3 = chip(pdk, tmp_path / 'three', {'offset': Normal(nominal=0.0, sigma=SIGMA)}, n=3)
    _, tb4 = chip(pdk, tmp_path / 'four', {'offset': Normal(nominal=0.0, sigma=SIGMA)}, n=4)
    three = values(tb3.set_monte_carlo(n=3).run())
    four = values(tb4.set_monte_carlo(n=3).run(), n=4)
    assert {k: v[:3] for k, v in four.items()} == three


def test_process_is_shared_and_filtered(pdk, tmp_path):
    params = {'offset': Normal(nominal=0.0, sigma=SIGMA),
              'shift': Normal(nominal=0.5, sigma=SIGMA, variation='process', name='shift')}
    _, tb = chip(pdk, tmp_path, params)
    proc = values(tb.set_monte_carlo(n=3, variation='process').run())
    for (corner, index), ys in proc.items():
        assert ys[0] == ys[1] == ys[2]                     # mismatch nominal, one shared shift
        assert ys[0] == pytest.approx(Normal(nominal=0.5, sigma=SIGMA).resolve().at(
            draw_u(process_key(0, index, 'shift'))))
    mism = values(tb.set_monte_carlo(n=3, variation='mismatch').run())
    for (corner, index), ys in mism.items():
        assert ys == pytest.approx([0.5 + expected(0, index, (f'c{k}',)) for k in range(3)])
    both = values(tb.set_monte_carlo(n=3, variation='both').run())
    assert all(len(set(ys)) == 3 for ys in both.values())


def test_set_mismatch_off_keeps_nominal_and_process_still_draws(pdk, tmp_path):
    params = {'offset': Normal(nominal=0.0, sigma=SIGMA),
              'shift': Normal(nominal=0.0, sigma=SIGMA, variation='process', name='shift')}
    _, tb = chip(pdk, tmp_path, params, mismatch=False)
    with pytest.raises(MonteCarloError, match='no active'):
        tb.set_monte_carlo(n=2, variation='mismatch').run()
    both = values(tb.set_monte_carlo(n=2, variation='both').run())
    assert all(ys[0] == ys[1] == ys[2] for ys in both.values())


@pytest.mark.parametrize('params', [
    {'offset': 0.0},
    {'offset': Normal(nominal=0.0, sigma=0.0)},
    {'offset': Uniform(low=0.2, high=0.2)},
])
def test_no_active_declaration_refused(pdk, tmp_path, params):
    _, tb = chip(pdk, tmp_path, params)
    with pytest.raises(MonteCarloError, match='no active'):
        tb.set_monte_carlo(n=2).run()



def setup_bench(top, name, outputs):
    tb = top.create_test(name)
    tb.add_module_under_test({p: p for p in top.pin_list})
    tb.add_source(sources.VoltageSource('input', positive='a', negative='gnd', dc=0.0))
    tb.add_sim_type(Transient(step=1e-9, stop=10e-9))
    for output in outputs:
        tb.add_metric(output, final_value, sig=tb.probe(output))
    return tb


def waveforms(report):
    return [{v.name: v.data for v in plot.vectors}
            for plot in read_rawfile(report.rawfile_path).plots]


def test_dc_sweep_holds_one_draw(pdk, tmp_path):
    _, tb = chip(pdk, tmp_path, {'offset': Normal(nominal=0.0, sigma=SIGMA)},
                 analyses=[DC('input', 0.0, 0.2, 0.05)])
    mc = tb.set_monte_carlo(n=2).run()
    for key in mc.keys():
        assert mc[key].metrics['y0'] == pytest.approx(0.2 + expected(0, key[1], ('c0',)))
        plot, = waveforms(mc[key])
        np.testing.assert_allclose(plot['v(y0)'] - plot['v(a)'], expected(0, key[1], ('c0',)))


def test_dc_and_transient_share_one_draw(pdk, tmp_path):
    _, tb = chip(pdk, tmp_path, {'offset': Normal(nominal=0.0, sigma=SIGMA)})
    tb._metrics.clear()
    for k in range(3):
        tb.add_metric(f'y{k}', final_value, sig=tb.probe(f'y{k}', analysis='tran'))
    tb.add_sim_type(DC('input', 0.0, 0.0, 0.1))
    mc = tb.set_monte_carlo(n=2).run()
    for key in mc.keys():
        plots = waveforms(mc[key])
        assert len(plots) == 2
        for plot in plots:
            np.testing.assert_allclose(plot['v(y0)'], expected(0, key[1], ('c0',)))


def test_workers_do_not_change_draws(pdk, tmp_path):
    top, tb = chip(pdk, tmp_path, {'offset': Normal(nominal=0.0, sigma=SIGMA)})
    tb.set_monte_carlo(n=3)
    serial = values(next(iter(top.run_all_tests(n_workers=1).values())))
    parallel = values(next(iter(top.run_all_tests(n_workers=2).values())))
    assert serial == parallel


def test_corners_repeat_the_same_chips(pdk, tmp_path):
    _, tb = chip(pdk, tmp_path, {'offset': Normal(nominal=0.0, sigma=SIGMA)})
    tb.set_corners(['tt', 'ss'])
    with pytest.warns(UserWarning, match='identical'):
        got = values(tb.set_monte_carlo(n=2).run())
    assert got[('tt', 0)] == got[('ss', 0)] and got[('tt', 1)] == got[('ss', 1)]


def test_tests_of_one_circuit_share_a_chip(pdk, tmp_path):
    top, tb = chip(pdk, tmp_path, {'offset': Normal(nominal=0.0, sigma=SIGMA)})
    tb2 = setup_bench(top, 'again', ['y0', 'y1', 'y2'])
    tb.set_monte_carlo(n=2)
    tb2.set_monte_carlo(n=2)
    results = top.run_all_tests()
    assert values(results['chip.offsets']) == values(results['chip.again'])


def test_root_and_child_tests_name_the_same_instance(pdk, tmp_path):
    stage, tb = chip(pdk, tmp_path, {'offset': Normal(0.0, SIGMA)}, n=2, module_name='stage')
    tb.set_monte_carlo(n=2)
    root = Module('PDK_skywater130', str(tmp_path / 'root'), 'root.cir',
                  pdk_details=pdk, module_name='root')
    root.define_module_ports({'a': PortDir.IN, 's1': PortDir.OUT, 's2': PortDir.OUT})
    for k in (1, 2):
        root.add_net(f'unused{k}')
        root.add_module(stage, f'stage{k}', nets={'a': 'a', 'y0': f's{k}', 'y1': f'unused{k}'})
    root.simulator = 'behavioral'
    root_tb = setup_bench(root, 'root_offsets', ['s1', 's2'])
    root_tb.set_monte_carlo(n=2)
    results = root.run_all_tests(recursive=True)
    root_mc = results['root.root_offsets']
    for k in (1, 2):
        child = results[f'$/stage{k}:stage.offsets']
        for key in root_mc.keys():
            want = expected(0, key[1], (f'stage{k}', 'c0'))
            assert root_mc[key].metrics[f's{k}'] == pytest.approx(want)
            assert child[key].metrics['y0'] == pytest.approx(want)
    for key in root_mc.keys():
        assert root_mc[key].metrics['s1'] != root_mc[key].metrics['s2']


def test_x_prefixed_instance_names_are_kept(pdk, tmp_path):
    _, tb = chip(pdk, tmp_path, {'offset': Normal(nominal=0.0, sigma=SIGMA)}, names=['xa', 'a'])
    got = values(tb.set_monte_carlo(n=1).run(), n=2)
    (ys,) = got.values()
    assert ys == pytest.approx([expected(0, 0, ('xa',)), expected(0, 0, ('a',))])
    assert ys[0] != ys[1]


def test_bench_helpers_use_the_bench_namespace(pdk, tmp_path):
    _, tb = chip(pdk, tmp_path, {'offset': 0.0})
    helper = adder(pdk, tmp_path, {'offset': Uniform(-0.1, 0.1)}, name='helper')
    tb.add_module(helper, 'stim', nets={'a': 'a', 'y': 'helper_y'})
    tb.add_metric('helper', final_value, sig=tb.probe('helper_y'))
    mc = tb.set_monte_carlo(n=2, seed=17).run()
    for key in mc.keys():
        want = Uniform(-0.1, 0.1).resolve().at(draw_u(
            bench_key(17, key[1], tb.owner_path, tb.test_name, ('stim',), 'offset')))
        assert mc[key].metrics['helper'] == pytest.approx(want)
        assert mc[key].metrics['y0'] == 0.0


@pytest.mark.parametrize('workers', [1, 2])
@pytest.mark.parametrize('monte_carlo', [False, True])
def test_process_conflicts_across_tests_before_any_model(pdk, tmp_path, workers, monte_carlo):
    top, tb = chip(pdk, tmp_path, {'offset': Normal(0.0, SIGMA)})
    tb2 = setup_bench(top, 'again', ['y0'])
    for bench, sigma in [(tb, 0.1), (tb2, 0.2)]:
        helper = adder(pdk, tmp_path, {'offset': Normal(0, sigma, variation='process', name='shared')},
                       name=f'helper_{bench.test_name}')
        bench.add_module(helper, 'helper', nets={'a': 'a', 'y': 'helper_y'})
        if monte_carlo:
            bench.set_monte_carlo(2, variation='mismatch')  # conflict even when filtered out
    with pytest.raises(VariationError, match='offsets.*again'):
        top.run_all_tests(n_workers=workers)
    assert not list(tmp_path.rglob('*.raw'))


def test_full_seed_and_index_not_simulator_seed(pdk, tmp_path):
    from dataclasses import replace
    from silk.circuit.monte_carlo import MonteCarloSettings
    from silk.simulation._behavioral_variation import resolve_run, VariationScope
    from silk.simulation.behavioral import BehavioralEngine
    _, tb = chip(pdk, tmp_path, {'offset': Normal(0.0, SIGMA)})
    settings = MonteCarloSettings(n=1, seed=2**80 + 19)
    tb._check_monte_carlo(settings, ['tt'])
    sample = tb._sample_spec(settings, 'tt', 55170, None)
    blocks, _ = BehavioralEngine()._flatten(tb.netlist)
    scope = VariationScope(dut_instance='dut')
    resolution = resolve_run(blocks, scope=scope, sample=sample)
    assert resolution.draws[('dut.c0', 'offset')] == expected(settings.seed, 55170, ('c0',))
    assert resolve_run(blocks, scope=scope, sample=replace(sample, seed=7)).draws == resolution.draws
    assert resolve_run(blocks, scope=scope, sample=replace(sample, index=50699)).draws != resolution.draws


def test_samples_keep_their_folders_and_record_no_measurement(pdk, tmp_path, monkeypatch):
    from silk.specs import Spec
    top, tb = chip(pdk, tmp_path, {'offset': Normal(nominal=0.0, sigma=SIGMA)})
    tb.add_spec('y0 small', 'y0', '<=', 1.0, key='y0_small')
    monkeypatch.setattr(Spec, 'record_measurement', lambda *a, **kw: pytest.fail('sample recorded measurement'))
    mc = tb.set_monte_carlo(n=2).run()
    paths = []
    for key in mc.keys():
        path = Path(mc[key].rawfile_path)
        assert path.is_file()
        assert path.parent.name == f'mc_{key[1]:04d}'
        assert path.parent.parent.name == key[0]
        assert mc[key].operating_conditions.backend == 'behavioral'
        paths.append(path)
    assert len(set(paths)) == 2


def test_campaign_freezes_variable_fields_until_next_campaign(pdk, tmp_path, monkeypatch):
    from silk.circuit.variable import Variable
    sigma = Variable('sigma', value=SIGMA, bounds=(0.0, 1.0))
    _, tb = chip(pdk, tmp_path, {'offset': Normal(0.0, sigma)})
    from silk.simulation.behavioral_backend import BehavioralBackend
    simulate = BehavioralBackend._launch_module

    def change_between_samples(backend, module, **kwargs):
        result = simulate(backend, module, **kwargs)
        sigma.value = 2 * SIGMA
        return result

    monkeypatch.setattr(BehavioralBackend, '_launch_module', change_between_samples)
    first = values(tb.run_monte_carlo(2))
    second = values(tb.run_monte_carlo(2))
    for key, ys in first.items():
        assert ys == pytest.approx([expected(0, key[1], (f'c{k}',)) for k in range(3)])
        assert second[key] == pytest.approx([2 * y for y in ys])


def test_ancestor_mismatch_switch_and_no_pdk_statistics(pdk, tmp_path):
    params = {'offset': Normal(0.0, SIGMA),
              'shift': Normal(0.5, SIGMA, variation='process', name='shift')}
    top, _ = chip(pdk, tmp_path, params)
    top.set_mismatch(False)
    tb = setup_bench(top, 'disabled', ['y0', 'y1', 'y2'])
    pdk.statistical = None
    with pytest.raises(MonteCarloError, match='no active'):
        tb.run_monte_carlo(2, variation='mismatch')
    tb.set_corners(['ss'])
    mc = tb.run_monte_carlo(2, variation='process')
    for key, ys in values(mc).items():
        want = params['shift'].resolve().at(draw_u(process_key(0, key[1], 'shift')))
        assert ys == pytest.approx([want] * 3)
    assert not list(tmp_path.rglob('mc_both.lib.spice'))


def test_duplicate_spec_names_refused(pdk, tmp_path):
    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)})
    tb.add_spec('same', 'y0', '<=', 1.0)
    tb.add_spec('same', 'y1', '<=', 1.0, key='other')
    with pytest.raises(MonteCarloError, match='more than one spec'):
        tb.run_monte_carlo(2)


@pytest.mark.parametrize('entry', ['run', 'serial', 'parallel'])
def test_preflight_honors_inherited_supply_without_side_effects(pdk, tmp_path, entry):
    import warnings
    from silk.elements import elements
    from silk.simulation._behavioral_variation import resolve_test
    top, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)})
    tb.add_source(sources.VoltageSource('power', positive='vdd', negative='gnd', dc=1.2))
    tb.netlist.add(elements.capacitor('load', p='y0', n='vdd', value=1e-12))
    top.set_supply_voltage(1.8, source='power')
    before = (tb.netlist._supply_voltage, tb.netlist._supply_source,
              tb.netlist.sig_sources_dict['power'].dc,
              getattr(tb.netlist, '_behavioral_element_notes', None))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        assert resolve_test(tb).records
    assert not caught
    assert before == (tb.netlist._supply_voltage, tb.netlist._supply_source,
                      tb.netlist.sig_sources_dict['power'].dc,
                      getattr(tb.netlist, '_behavioral_element_notes', None))
    tb.set_monte_carlo(2)
    with pytest.warns(UserWarning, match='load.*ignored') as caught:
        if entry == 'run':
            mc = tb.run()
        else:
            mc = top.run_all_tests(n_workers=1 if entry == 'serial' else 2)['chip.offsets']
    assert len(caught) == 2  # one notice per sample, none during preflight
    assert len(list(mc.keys())) == 2


def test_empty_bench_reports_no_active_declaration(pdk, tmp_path):
    top = Module('PDK_skywater130', str(tmp_path), 'empty.cir', pdk_details=pdk)
    top.simulator = 'behavioral'
    with pytest.raises(MonteCarloError, match='no active'):
        top.create_test('empty').run_monte_carlo(2)


def test_draw_table_columns_and_values(pdk, tmp_path):
    import csv
    params = {'offset': Normal(0, SIGMA),
              'shift': Normal(0, SIGMA, variation='process', name='shift')}
    _, tb = chip(pdk, tmp_path, params)
    tb.set_corners(['tt', 'ss'])
    with pytest.warns(UserWarning, match='identical'):
        mc = tb.set_monte_carlo(n=3, variation='both', record_draws=True).run()
    cols = tuple((f'dut.c{k}', 'offset') for k in range(3)) + (('process', 'shift'),)
    assert mc.draws.columns == cols
    assert mc.draws.raw is True
    assert mc.draws.skipped_types == ()
    for key in mc.keys():
        row = dict(zip(cols, mc.draws.values[key]))
        for k in range(3):
            assert mc[key].metrics[f'y{k}'] == pytest.approx(
                row[(f'dut.c{k}', 'offset')] + row[('process', 'shift')])
    paths = list(tmp_path.rglob('draws.csv'))
    assert {p.parent.name for p in paths} == {'tt', 'ss'}
    for path in paths:
        rows = list(csv.reader(path.open()))
        assert rows[0] == ['corner', 'sample', 'seed', *[f'{a}:{b}' for a, b in cols]]
        assert len(rows) == 4


def test_draw_recording_without_pdk_preserves_samples_and_writes_csv(tmp_path):
    import csv
    from silk.circuit.monte_carlo import MonteCarloResults

    dut = Module(None, str(tmp_path), 'offset.cir', pdk_details=None,
                 module_name='offset')
    dut.define_module_ports({'a': PortDir.IN, 'y': PortDir.OUT})
    dut.set_behavioral_model(
        add_offset,
        params={'offset': Normal(0, SIGMA)}, execution='vector')
    dut.simulator = 'behavioral'
    tb = setup_bench(dut, 'offsets', ['y'])
    assert dut.pdk_details is None
    assert tb.pdk_details is None
    assert tb.netlist.pdk_details is None

    plain = tb.set_monte_carlo(n=3, seed=5, record_draws=False).run()
    assert isinstance(plain, MonteCarloResults)
    assert len(plain.reports) == 3
    assert plain.failed == {}
    assert plain.draws is None
    recorded = tb.set_monte_carlo(n=3, seed=5, record_draws=True).run()
    assert isinstance(recorded, MonteCarloResults)
    assert len(recorded.reports) == 3
    assert recorded.failed == {}
    assert recorded.seeds == plain.seeds
    assert recorded.draws.columns == (('dut', 'offset'),)
    assert recorded.draws.raw is True
    assert recorded.draws.skipped_types == ()
    assert set(recorded.draws.values) == set(recorded.reports) == set(plain.reports)
    for key, row in recorded.draws.values.items():
        assert row == pytest.approx([recorded[key].metrics['y']])
        assert recorded[key].metrics == plain[key].metrics
    assert len({r.metrics['y'] for r in recorded.reports.values()}) == 3

    paths = list(tmp_path.rglob('draws.csv'))
    assert len(paths) == 1
    assert paths[0].parent.name == 'tt'
    with paths[0].open() as stream:
        rows = list(csv.reader(stream))
    assert rows[0] == ['corner', 'sample', 'seed', 'dut:offset']
    assert len(rows) == 4
    for row, key in zip(rows[1:], sorted(recorded.reports)):
        assert row[:3] == [key[0], str(key[1]), str(recorded.seeds[key])]
        assert float(row[3]) == pytest.approx(recorded.draws.values[key][0])


def test_sensitivity_rows_and_device_grouping(pdk, tmp_path):
    params = {'offset': Normal(0, SIGMA),
              'shift': Normal(0, SIGMA, variation='process', name='shift'),
              'trim': Normal(0, SIGMA, variation='process', name='trim')}
    _, tb = chip(pdk, tmp_path, params, n=2)
    mc = tb.set_monte_carlo(n=40, variation='both', record_draws=True).run()
    assert {r.name for r in mc.sensitivity('y0').rows} == {
        'dut.c0:offset', 'dut.c1:offset', 'process:shift', 'process:trim'}
    assert {r.name for r in mc.sensitivity('y0', by='device').rows} == {
        'dut.c0', 'dut.c1', 'process'}


def test_column_collision_refused_before_running(pdk, tmp_path):
    _, tb = chip(pdk, tmp_path, {
        'offset': Normal(0, SIGMA, variation='process', name='shift')})
    helper = adder(pdk, tmp_path, {'offset': 0.0, 'shift': Normal(0, SIGMA)}, name='helper')
    tb.netlist.add_module(helper, 'process', nets={'a': 'a', 'y': 'helper_out'})
    with pytest.raises(MonteCarloError, match='column.*process.*shift'):
        tb.set_monte_carlo(n=2, variation='both', record_draws=True).run()
    assert not list(tmp_path.rglob('mc_0000'))


@pytest.mark.parametrize('record', [True, False])
def test_rerun_reproduces(pdk, tmp_path, record):
    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)})
    mc = tb.set_monte_carlo(n=3, seed=5, record_draws=record).run()
    key = list(mc.keys())[1]
    assert mc.rerun(key).metrics == pytest.approx(mc[key].metrics)


@pytest.mark.parametrize('change,label', [
    ('plain_param', 'model'), ('set_mismatch', 'mismatch'),
    ('source_dc', 'source'), ('transient_stop', 'analysis'),
    ('sigma_number', 'declaration'), ('sigma_variable', 'declaration')])
def test_rerun_refuses_after_each_signature_change(pdk, tmp_path, change, label):
    from silk.circuit.variable import Variable
    s = Variable('s', value=SIGMA, bounds=(0.0, 1.0))
    top, tb = chip(pdk, tmp_path, {'offset': Normal(0, s), 'gain': 1.0})
    mc = tb.set_monte_carlo(n=2).run()
    block = top.elem_dict['c0']['device']
    if change == 'plain_param':
        block._behavioral_params['gain'] = 2.0
    elif change == 'set_mismatch':
        block.set_mismatch(False)
    elif change == 'source_dc':
        tb.netlist.sig_sources_dict['input'].dc = 0.1
    elif change == 'transient_stop':
        tb.add_sim_type(Transient(step=1e-9, stop=20e-9))
    elif change == 'sigma_number':
        block._behavioral_params['offset'] = Normal(0, 2 * SIGMA)
    else:
        s.value = 2 * SIGMA
    with pytest.raises(MonteCarloError, match=f'changed.*{label}'):
        mc.rerun(list(mc.keys())[0])


def test_signature_captured_before_first_sample(pdk, tmp_path, monkeypatch):
    from silk.circuit.variable import Variable
    sigma = Variable('sigma', value=SIGMA, bounds=(0, 1))
    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, sigma)})
    prepare = tb._prepare_plan

    def change_during_preparation(*args, **kwargs):
        sigma.value = 2 * SIGMA
        return prepare(*args, **kwargs)

    monkeypatch.setattr(tb, '_prepare_plan', change_during_preparation)
    mc = tb.set_monte_carlo(n=2).run()
    for key in mc.keys():
        assert mc[key].metrics['y0'] == pytest.approx(expected(0, key[1], ('c0',)))
    with pytest.raises(MonteCarloError, match='changed declaration'):
        mc.rerun(next(iter(mc.keys())))


def test_rerun_with_inherited_supply(pdk, tmp_path):
    top, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)})
    tb.add_source(sources.VoltageSource('power', positive='vdd', negative='gnd', dc=1.2))
    top.set_supply_voltage(1.8, source='power')
    mc = tb.set_monte_carlo(n=2).run()
    key = next(iter(mc.keys()))
    assert mc.rerun(key).metrics == pytest.approx(mc[key].metrics)
    top.set_supply_voltage(1.9, source='power')
    with pytest.raises(MonteCarloError, match='changed'):
        mc.rerun(key)


def test_rerun_refuses_changed_controlled_source_gain(pdk, tmp_path):
    from silk.sources import VCVS
    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)})
    tb.add_source(VCVS('amp', 'amplified', 'gnd', 'y0', 'gnd', 2))
    tb.add_metric('amplified', final_value, sig=tb.probe('amplified'))
    mc = tb.set_monte_carlo(n=2).run()
    key = next(iter(mc.keys()))
    assert mc.rerun(key).metrics == pytest.approx(mc[key].metrics)
    tb.netlist.sig_sources_dict['amp'].gain = 3
    with pytest.raises(MonteCarloError, match='changed.*amp'):
        mc.rerun(key)


@pytest.mark.parametrize('variation, mismatch, columns', [
    ('mismatch', True, (('dut.c0', 'offset'),)),
    ('process', True, (('process', 'shift'),)),
    ('both', False, (('process', 'shift'),)),
])
def test_draw_columns_only_include_active_declarations(pdk, tmp_path, variation, mismatch, columns):
    _, tb = chip(pdk, tmp_path, {
        'offset': Normal(0, SIGMA), 'constant': Uniform(1, 1),
        'shift': Normal(0, SIGMA, variation='process', name='shift')},
        n=1, mismatch=mismatch)
    mc = tb.set_monte_carlo(n=2, variation=variation, record_draws=True).run()
    assert mc.draws.columns == columns


def test_selected_rerun_refuses_changed_inherited_supply(pdk, tmp_path):
    top, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)})
    tb.add_source(sources.VoltageSource('power', positive='vdd', negative='gnd', dc=1.2))
    top.set_supply_voltage(1.8, source='power')
    tb.set_monte_carlo(n=2)
    mc = top.run_all_tests()['chip.offsets']
    key = next(iter(mc.keys()))
    assert mc.rerun(key).metrics == pytest.approx(mc[key].metrics)
    top.set_supply_voltage(1.9, source='power')
    with pytest.raises(MonteCarloError, match='changed'):
        mc.rerun(key)


def test_replay_identity_distinguishes_source_and_model_with_same_name(pdk, tmp_path):
    from silk.sources import VCVS
    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)})
    helper = adder(pdk, tmp_path, {'offset': 0.0}, name='helper')
    tb.netlist.add_module(helper, 'amp', nets={'a': 'a', 'y': 'helper_out'})
    tb.add_source(VCVS('amp', 'amplified', 'gnd', 'y0', 'gnd', 2))
    mc = tb.set_monte_carlo(n=2).run()
    helper._behavioral_params['offset'] = 0.1
    with pytest.raises(MonteCarloError, match='changed model.*amp'):
        mc.rerun(next(iter(mc.keys())))


@pytest.mark.parametrize('workers', [1, 2])
def test_new_campaign_retains_seeded_samples_and_draws(pdk, tmp_path, workers):
    _, tb = chip(pdk, tmp_path, {'offset': Normal(nominal=0.0, sigma=SIGMA)})
    tb.set_corners(['tt', 'ss'])
    baseline = tb.run_monte_carlo(2, seed=9, record_draws=True, n_workers=workers)
    first = tb.run_monte_carlo(2, seed=9, record_draws=True,
                               n_workers=workers, output_mode='new')
    roots = {corner: Path(first[(corner, 0)].run.rawfile_path).parent.parent
             for corner in ('tt', 'ss')}
    saved = {p: p.read_bytes() for root in roots.values()
             for p in root.rglob('*') if p.is_file()
             and not any(part.startswith('.silk') for part in p.relative_to(root).parts)}
    second = tb.run_monte_carlo(2, seed=9, record_draws=True,
                                n_workers=workers, output_mode='new')
    assert values(first) == values(second) == values(baseline)
    assert baseline.draws.columns == first.draws.columns == second.draws.columns
    assert baseline.draws.raw == first.draws.raw == second.draws.raw
    for key in baseline.draws.values:
        np.testing.assert_array_equal(baseline.draws.values[key], first.draws.values[key])
        np.testing.assert_array_equal(baseline.draws.values[key], second.draws.values[key])
    for corner, root in roots.items():
        assert root.name.startswith('run-') and root.parent.name == corner
        assert (root / 'draws.csv').is_file()
        assert Path(first[(corner, 1)].run.rawfile_path).parent.parent == root
        assert Path(second[(corner, 0)].run.rawfile_path).parent.parent != root
    assert all(p.read_bytes() == data for p, data in saved.items())


@pytest.mark.parametrize('workers', [None, 1, 2])
def test_labelled_declared_campaign_retains_files(pdk, tmp_path, workers):
    _, tb = chip(pdk, tmp_path, {'offset': Normal(nominal=0.0, sigma=SIGMA)})
    tb.set_corners(['tt', 'ss'])
    tb.set_monte_carlo(2, seed=9, record_draws=True, output_mode='new')
    if workers is None:
        first = tb.run(run_label='baseline')
    else:
        first, = tb.module.run_all_tests(n_workers=workers, run_label='baseline').values()
    roots = {corner: Path(first[(corner, 0)].run.rawfile_path).parent.parent
             for corner in ('tt', 'ss')}
    saved = {p: p.read_bytes() for root in roots.values() for p in root.rglob('*')
             if p.is_file() and not any(part.startswith('.silk') for part in p.relative_to(root).parts)}
    if workers is None:
        second = tb.run(run_label='baseline')
    else:
        second, = tb.module.run_all_tests(n_workers=workers, run_label='baseline').values()
    for corner, root in roots.items():
        assert root.parent.parent.name.endswith('~run~baseline')
        assert root.parent.name == corner and root.name.startswith('run-')
        labelled = root.parent.parent
        unlabelled = labelled.with_name(labelled.name.removesuffix('~run~baseline'))
        assert not list(unlabelled.rglob('run-*'))
        assert (root / 'draws.csv').is_file()
        assert Path(first[(corner, 1)].run.rawfile_path).parent.parent == root
        assert Path(second[(corner, 0)].run.rawfile_path).parent.parent != root
    assert values(first) == values(second)
    assert all(p.read_bytes() == data for p, data in saved.items())


@pytest.mark.parametrize('workers', [1, 2])
def test_swept_variable_resolves_behavioral_declarations_per_point(pdk, tmp_path, workers):
    from silk import Variable
    nominal = Variable('nominal', value=0.25)
    top, tb = chip(pdk, tmp_path, {'offset': Normal(nominal=nominal, sigma=SIGMA)})
    tb.set_variable_values(nominal, [0.1, 0.7]).set_monte_carlo(n=2, seed=3)
    mc = next(iter(top.run_all_tests(n_workers=workers).values()))
    assert len(mc.reports) == 4
    for (point, index), report in mc.items():
        chosen = dict(point[3])['nominal']
        assert report.metrics['y0'] == pytest.approx(
            expected(3, index, ('c0',), nominal=chosen))
        assert report.parameters['silk_run_variables'] == {'nominal': chosen}
        assert report.sim_results.load_signal('y0').y[-1] == report.metrics['y0']
        assert tb.probe('y0').sample((point, index)).y[-1] == report.metrics['y0']
    assert nominal.value == 0.25
    assert [row['run.nominal'] for row in mc.table()] == [0.1, 0.1, 0.7, 0.7]
    nominal.value = 0.5
    replay = mc.rerun(next(iter(mc.keys())))
    assert replay.metrics['y0'] == pytest.approx(next(iter(mc.values())).metrics['y0'])
    assert replay.parameters['silk_run_variables'] == {'nominal': 0.1}
    assert nominal.value == 0.5
    tb.set_variable_values(nominal, [0.1, 0.9])
    with pytest.raises(MonteCarloError, match='changed'):
        mc.rerun(next(iter(mc.keys())))
    assert nominal.value == 0.5


@pytest.mark.parametrize('route', ['run', 'run_monte_carlo', 'serial', 'parallel'])
def test_process_conflicts_check_every_swept_point_before_walk(pdk, tmp_path, route):
    from silk import Variable
    sigma = Variable('sigma', value=SIGMA)
    top, tb = chip(pdk, tmp_path, {
        'shift': Normal(nominal=0, sigma=sigma, variation='process', name='shared')})
    tb.set_variable_values(sigma, [SIGMA, 2 * SIGMA]).set_monte_carlo(n=2, variation='process')
    with pytest.raises(VariationError, match='shared.*conflict|conflict.*shared'):
        if route == 'run':
            tb.run()
        elif route == 'run_monte_carlo':
            tb.run_monte_carlo(2, variation='process')
        else:
            top.run_all_tests(n_workers=1 if route == 'serial' else 2)
    assert sigma.value == SIGMA


@pytest.mark.parametrize('workers', [1, 2])
def test_variable_sources_and_metrics_execute_at_the_same_point(pdk, tmp_path, workers):
    from silk import Variable
    knob = Variable('rail', value=1.8)
    top, tb = chip(pdk, tmp_path, {'offset': 0})
    source = tb.netlist.sig_sources_dict['input']
    source.dc = knob
    source.negative = '0'
    tb.add_metric('live_knob', lambda _ckt: knob.value)
    tb.set_variable_values(knob, [1.62, 1.98])
    result = next(iter(top.run_all_tests(n_workers=workers).values()))
    assert [report.metrics['y0'] for report in result.values()] == [1.62, 1.98]
    assert [report.metrics['live_knob'] for report in result.values()] == [1.62, 1.98]
    assert [row['observed.supply'] for row in result.table()] == [1.62, 1.98]
    assert list(tb._sweep_table) == list(result.keys()), [(key, report.rawfile_path) for key, report in result.items()]
    for point, report in result.items():
        assert report.sim_results.load_signal('y0').y[-1] == report.metrics['y0']
        signal = tb.probe('y0').point(point)
        assert signal.y[-1] == dict(point[3])['rail']
    assert knob.value == 1.8 and source.dc is knob


def test_two_tests_sharing_a_variable_keep_their_own_points(pdk, tmp_path):
    from silk import Variable
    knob = Variable('offset', value=0.25)
    top, first = chip(pdk, tmp_path, {'offset': 0})
    second = setup_bench(top, 'again', ['y0', 'y1', 'y2'])
    first.netlist.sig_sources_dict['input'].dc = knob
    second.netlist.sig_sources_dict['input'].dc = knob
    first.set_variable_values(knob, [0.1, 0.2])
    second.set_variable_values(knob, [0.7, 0.8])
    results = top.run_all_tests(n_workers=2)
    assert [r.metrics['y0'] for r in results['chip.offsets'].values()] == [0.1, 0.2]
    assert [r.metrics['y0'] for r in results['chip.again'].values()] == [0.7, 0.8]
    assert knob.value == 0.25
    for collection in results.values():
        assert [r.parameters['silk_run_variables']['offset'] for r in collection.values()] == [
            dict(point[3])['offset'] for point in collection.keys()]


@pytest.mark.parametrize('workers', [1, 2])
def test_two_placements_sharing_a_swept_variable_keep_distinct_evidence(pdk, tmp_path, workers):
    from silk import Variable
    knob = Variable('level', value=0.25)
    child, tb = chip(pdk, tmp_path / 'child', {'offset': 0})
    binding = tb.netlist.sig_sources_dict['input']
    binding.dc = knob
    tb.set_variable_values(knob, [0.1, 0.7])
    top = Module('PDK_skywater130', str(tmp_path / 'root'), 'root.cir', pdk_details=pdk)
    top.simulator = 'behavioral'
    for name in ('left', 'right'):
        top.add_module(child, name, nets={port: name + '_' + port for port in child.pin_list})
    selected = [top.get_test('offsets', instance=name) for name in ('left', 'right')]
    assert selected[0].netlist.sim_analysis_dict is selected[1].netlist.sim_analysis_dict is tb.netlist.sim_analysis_dict
    results = top.run_all_tests(n_workers=workers)
    assert len(results) == 2
    reports = list(results.values())
    for collection in reports:
        assert [r.metrics['y0'] for r in collection.values()] == [0.1, 0.7]
        assert [r.parameters['silk_run_variables'] for r in collection.values()] == [
            {'level': 0.1}, {'level': 0.7}]
    assert {r.owner_path for c in reports for r in c.values()} == {'$/left', '$/right'}
    assert set(r.rawfile_path for r in reports[0].values()).isdisjoint(
        r.rawfile_path for r in reports[1].values())
    for bench, collection in zip(selected, reports):
        for point, report in collection.items():
            assert report.sim_results.load_signal('y0').y[-1] == report.metrics['y0']
            assert bench.probe('y0').point(point).y[-1] == report.metrics['y0']
        latest = list(collection.reports.values())[-1]
        assert bench.netlist.results_file == latest.rawfile_path
        assert bench.netlist.load_signal('y0').y[-1] == 0.7
        assert list(collection.reports.values())[0].sim_results.load_signal('y0').y[-1] == 0.1
        for point in reports[0].keys():
            assert bench.probe('y0').point(point).y[-1] == dict(point[3])['level']
    assert knob.value == 0.25 and binding.dc is knob
    top.close()
    child.close()


def test_selected_netlist_monte_carlo_uses_last_successful_sample(pdk, tmp_path):
    child, tb = chip(pdk, tmp_path / 'child', {'offset': Normal(nominal=0.0, sigma=SIGMA)})
    top = Module(None, str(tmp_path / 'root'), 'top.cir', None)
    top.simulator = 'behavioral'
    top.add_module(child, 'right', nets={port: 'right_' + port for port in child.pin_list})
    selected = top.get_test('offsets', instance='right')
    netlist = selected.netlist
    try:
        samples = selected.run_monte_carlo(3, seed=9)
        reports = list(samples.reports.values())
        assert netlist.results_file == reports[-1].rawfile_path
        assert netlist.load_signal('y0').y[-1] == pytest.approx(expected(9, 2, ('right', 'c0')))
        for index, report in enumerate(reports):
            assert report.sim_results.load_signal('y0').y[-1] == pytest.approx(
                expected(9, index, ('right', 'c0')))
    finally:
        top.close()
        child.close()


@pytest.mark.parametrize('through_module', [False, True])
def test_all_retained_mc_members_read_own_files_without_caches(pdk, tmp_path, through_module):
    from silk.circuit.test_placement import EvidenceResults
    from silk.simulation.backend import RawResult
    top, tb = chip(pdk, tmp_path, {'offset': Normal(nominal=0., sigma=0.1)})
    tb.set_monte_carlo(n=20, seed=19)
    coll = next(iter(top.run_all_tests().values())) if through_module else tb.run()
    levels = []
    for key, report in coll.items():
        reader = report.sim_results
        assert type(reader) is EvidenceResults
        truth = RawResult(read_rawfile(report.rawfile_path), report.rawfile_path)
        expected = reader.backend.load_signal(truth, 'y0')
        np.testing.assert_array_equal(reader.load_signal('y0').y, expected.y)
        np.testing.assert_array_equal(tb.probe('y0').sample(key).y, expected.y)
        levels.append(expected.y[-1])
        assert reader._raw.native is reader.simResultsAll
        assert all(vec._data is None for plot in reader.simResultsAll.plots for vec in plot.vectors)
    assert len(set(levels)) == 20


def test_optimizer_scores_native_behavioral_monte_carlo(pdk, tmp_path):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    _, tb = chip(pdk, tmp_path, {'offset': Normal(nominal=0, sigma=SIGMA)}, n=1)
    tb.add_spec('within range', 'y0', '<', 1)
    tb.set_corners(['tt', 'ss']).set_monte_carlo(3, seed=23, output_mode='new')
    bias = Variable('bias', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace({'bias': bias}))
    opt.add_objective('y0', statistic='mean')
    opt.add_objective(None, statistic='yield', maximize=True)
    opt.add_constraint(None, min=.9, statistic='yield')
    result = opt.evaluate({'bias': 1}, n_workers=2)
    assert result['status'] == 'success'
    assert result['feasible'] is True
    assert result['coverage']['executed'] == 6
    assert result['verification']['kind'] == 'monte_carlo'
    assert result['metrics'] is None
    mean_score, yield_score = result['objectives']
    assert len(mean_score['by_condition']) == 2
    assert mean_score['value'] == pytest.approx(
        np.mean([expected(23, index, ('c0',)) for index in range(3)]))
    assert yield_score['value'] == 1
    assert opt.best is result
    assert opt.pareto == [result]


def test_optimizer_reserves_confidence_and_requires_fresh_streams(pdk, tmp_path):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    _, tb = chip(pdk, tmp_path, {'offset': Normal(nominal=0, sigma=SIGMA)}, n=1)
    tb.add_spec('within range', 'y0', '<', 1)
    tb.set_monte_carlo(4, seed=23)
    bias = Variable('bias', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace({'bias': bias}))
    opt.add_objective(None, statistic='yield', maximize=True)
    empirical = opt.evaluate({'bias': 1})
    assert empirical['feasible'] is True
    opt.add_constraint(None, min=.2, statistic='yield', confidence=.95)
    assert opt.best is None
    opt.history.clear()
    with pytest.raises(MonteCarloError, match='requires fresh Monte Carlo samples'):
        opt.evaluate({'bias': 1})
    assert opt.history == []

    tb.set_monte_carlo(4, seed=24)
    used = set(opt._mc_used_streams)
    cost = opt.preview(2, method='grid', max_runs=7, sampling='worst_first')
    assert cost['fits'] is False and cost['required_runs'] == 8
    with pytest.raises(ValueError, match='8 required'):
        opt.sweep(2, method='grid', max_runs=7, sampling='worst_first')
    assert opt._mc_used_streams == used and not opt.history
    first, second = opt.sweep(2, method='grid', max_runs=8, sampling='worst_first')
    for record in (first, second):
        assert record['feasible'] is True
        confidence = record['verification']['confidence']
        assert (confidence['call_index'], confidence['candidate_count'], confidence['tail_count']) == (1, 2, 1)
        assert confidence['tails'][0]['alpha'] == pytest.approx(.05 / 4)
        assert record['verification']['monte_carlo'][0]['points'][0]['lower'] == pytest.approx((.05 / 4)**.25)
    assert opt.best is first
    tb.set_monte_carlo(4, seed=25)
    latest = opt.evaluate({'bias': 2})
    assert latest['verification']['confidence']['tails'][0]['alpha'] == pytest.approx(.05 / 6)
    assert opt.best is first
    opt.add_constraint(None, min=.25, statistic='yield', confidence=.95)
    assert opt.best is None


def test_optimizer_joint_yield_differs_from_marginal_yield(pdk, tmp_path):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    _, tb = chip(pdk, tmp_path, {'offset': Normal(nominal=0, sigma=SIGMA)}, n=1)
    ordered = sorted(expected(71, i, ('c0',)) for i in range(4))
    tb.add_spec('lower', 'y0', '>', (ordered[0] + ordered[1]) / 2)
    tb.add_spec('upper', 'y0', '<', (ordered[2] + ordered[3]) / 2)
    tb.set_monte_carlo(4, seed=71, min_yield=.75)
    bias = Variable('bias', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace({'bias': bias}))
    opt.add_objective(None, statistic='yield', maximize=True)
    first = opt.evaluate({'bias': 1})
    assert first['feasible'] is True
    assert first['objectives'][0]['value'] == .5
    point, = first['verification']['monte_carlo'][0]['points']
    assert point['marginal'] == [3, 3]
    assert point['successes'] == 2

    opt.add_constraint(None, statistic='yield', min=.75)
    second = opt.evaluate({'bias': 2})
    assert second['feasible'] is False
    assert opt.best is None
    opt.add_constraint(None, statistic='yield', min=.5)
    assert opt.best is first
    with pytest.raises(ValueError, match='campaign evidence'):
        opt.feasible({'yield': 1.0})


def test_optimizer_confidence_binding_guard_accepts_design_values_and_refuses_replacement(
        pdk, tmp_path):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    sigma = Variable('sigma', value=SIGMA, bounds=(SIGMA, 2 * SIGMA))
    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, sigma * 2)}, n=1)
    tb.add_spec('within range', 'y0', '<', 1)
    tb.set_monte_carlo(4, seed=51)
    opt = Optimizer(tb, VariableSpace({'sigma': sigma}))
    opt.add_objective(None, statistic='yield', maximize=True)
    opt.add_constraint(None, min=.1, statistic='yield', confidence=.95)
    first, second = opt.sweep(2, method='grid')
    assert opt.pareto == [first, second]

    child = next(entry['device'] for name, entry in tb.module.elem_dict.items() if name == 'c0')
    child._behavioral_params['offset'] = Normal(0, sigma * 3)
    assert opt.best is None
    child._behavioral_params['offset'] = Normal(0, sigma * 2)
    assert opt.best is first
    replacement = Variable('sigma', value=sigma.value, bounds=(SIGMA, 2 * SIGMA))
    opt.space._vars['sigma'] = replacement
    child._behavioral_params['offset'] = Normal(0, replacement * 2)
    assert opt.best is None


def test_optimizer_confidence_detects_changed_sample_check(pdk, tmp_path):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)}, n=1)
    tb.add_spec('within range', 'y0', '<', 1)
    calls = []

    def change_predicate(_):
        calls.append(1)
        tb._specs[0]['target'] = 2
        return 0

    tb.add_metric('mutator', change_predicate)
    tb.set_monte_carlo(3, seed=51)
    bias = Variable('bias', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace({'bias': bias}))
    opt.add_objective(None, statistic='yield', maximize=True)
    opt.add_constraint(None, min=.1, statistic='yield', confidence=.95)
    with pytest.raises(MonteCarloError, match='declarations changed'):
        opt.sweep(2, method='grid')
    assert len(calls) == 3
    record, = opt.history
    assert record['verification']['confidence']['invalidated']
    assert record['feasible'] is None
    assert opt.best is None


def test_optimizer_mixes_scalar_grid_and_selected_mc_members(pdk, tmp_path, monkeypatch):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    model = {'offset': Normal(0, SIGMA)}
    _, scalar = chip(pdk, tmp_path / 'scalar', model, n=1)
    _, grid = chip(pdk, tmp_path / 'grid', model, n=1)
    level = Variable('level', value=0)
    grid.netlist.sig_sources_dict['input'].dc = level
    grid.set_variable_values(level, [1, 2])

    dut, authored = chip(pdk, tmp_path / 'dut', model, n=1)
    authored.add_spec('within range', 'y0', '<', 1)
    authored.set_monte_carlo(3, seed=51)
    top = Module('PDK_skywater130', str(tmp_path / 'root'), 'root.cir', pdk_details=pdk)
    for name in ('left', 'right'):
        top.add_module(dut, name, nets={port: name + '_' + port for port in dut.pin_list})
    left, right = [top.get_test('offsets', instance=name) for name in ('left', 'right')]
    bias = Variable('bias', value=1, bounds=(1, 2))
    opt = Optimizer({'scalar': scalar, 'grid': grid, 'a/b': left, 'a.b': right},
                    VariableSpace({'bias': bias}))
    apply = opt.space.apply
    calls = []

    def counted(point):
        calls.append(point.copy())
        apply(point)

    monkeypatch.setattr(opt.space, 'apply', counted)
    opt.add_objective('y0', test='grid')
    opt.add_objective(None, statistic='yield', test='a/b', maximize=True)
    opt.add_constraint(None, min=.1, statistic='yield', confidence=.95, test='a/b')
    opt.add_constraint(None, min=.1, max=1, statistic='yield', confidence=.90, test='a.b')
    record = opt.evaluate({'bias': 2}, n_workers='all')
    assert record['feasible'] is True
    assert calls == [{'bias': 2}]
    assert [row['test'] for row in record['conditions']] == [
        'scalar', 'grid', 'grid', 'a/b', 'a/b', 'a/b', 'a.b', 'a.b', 'a.b']
    evidence = record['verification']
    assert [entry['kind'] for entry in evidence['target']] == [
        'scalar', 'deterministic', 'monte_carlo', 'monte_carlo']
    assert evidence['target'][2]['target']['owner_path'] == '$/left'
    assert evidence['target'][3]['target']['owner_path'] == '$/right'
    assert [tail['confidence'] for tail in evidence['confidence']['tails']] == [.95, .90, .90]
    assert all(tail['alpha'] == pytest.approx(.05 / 6) for tail in evidence['confidence']['tails'])
    assert opt.best is record
    with pytest.raises(MonteCarloError, match='requires fresh Monte Carlo samples'):
        opt.evaluate({'bias': 1})
    assert opt.history == [record]


@pytest.mark.parametrize(('options', 'expected_scores'), [
    ({}, [5, 30]),
    ({'statistic': 'mean'}, [3, 20]),
    ({'percentile': 95}, [4.8, 29]),
    ({'sigma': 2}, [7, 40]),
    ({'sigma': 2, 'maximize': True}, [-1, 0]),
])
def test_optimizer_reduces_samples_before_conditions(pdk, tmp_path, options, expected_scores):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)}, n=1)
    level = Variable('level', value=1)
    tb.netlist.sig_sources_dict['input'].dc = level
    tb.set_variable_values(level, [1, 2])
    readings = iter([1, 3, 5, 10, 20, 30])
    tb.add_metric('score', lambda _: next(readings))
    tb.set_monte_carlo(3, seed=24)
    bias = Variable('bias', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace({'bias': bias}))
    opt.add_objective('score', reduction='mean', **options)
    record = opt.evaluate({'bias': 1})
    objective, = record['objectives']
    assert [point['value'] for point in objective['by_condition']] == pytest.approx(expected_scores)
    assert objective['value'] == pytest.approx(np.mean(expected_scores))
    assert opt.best is record


@pytest.mark.parametrize(('value', 'selector', 'score'), [
    (float('nan'), {}, None),
    (True, {}, None),
    (1j, {}, None),
    (float('inf'), {}, float('inf')),
    (float('inf'), {'statistic': 'mean'}, None),
    (float('inf'), {'percentile': 100}, None),
    (1, {'sigma': 0}, None),
])
def test_optimizer_monte_carlo_numeric_evidence(pdk, tmp_path, value, selector, score):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)}, n=1)
    tb.add_metric('reading', lambda _: value)
    tb.set_monte_carlo(1)
    x = Variable('x', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace([x]))
    opt.add_objective('reading', **selector)
    record = opt.evaluate({'x': 1})
    assert record['objectives'][0]['value'] == score
    assert opt.best is (record if score is not None else None)


def test_optimizer_grouped_monte_carlo_partial_targets_and_folder_allocation(
        pdk, tmp_path, monkeypatch):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace
    from silk.simulation.run_files import RunFiles

    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)}, n=1)
    level = Variable('level', value=0)
    tb.netlist.sig_sources_dict['input'].dc = level
    tb.set_corners(['tt', 'ss']).set_variable_values(level, [1, 2])
    tb.set_groups([['corner', level]])
    tb.set_monte_carlo(3, seed=15, output_mode='new')
    tb.add_spec('within range', 'y0', '<', 3)
    bias = Variable('bias', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace({'bias': bias}))
    opt.add_objective(None, statistic='yield', maximize=True)

    prepare_new = RunFiles.prepare_new
    allocations = []

    def counted(files):
        allocations.append(files.directory)
        return prepare_new(files)

    monkeypatch.setattr(RunFiles, 'prepare_new', counted)
    partial = opt.evaluate({'bias': 1}, corner='ss')
    assert partial['coverage']['executed'] == 3
    assert partial['coverage']['skipped'] == 3
    assert partial['feasible'] is None
    assert len(allocations) == 1
    assert opt.best is None
    assert opt.pareto == []
    assert len(allocations) == 1

    full = opt.evaluate({'bias': 2}, corner=None)
    assert full['coverage']['executed'] == 6
    assert full['verification']['complete']
    assert [point['key'][3] for point in full['coverage']['points']] == [
        (('level', 1),), (('level', 2),)]
    assert len(allocations) == 3
    assert opt.best is full
    assert opt.pareto == [full]
    assert len(allocations) == 3
    assert level.value == 0


def test_optimizer_reserves_grid_candidates_after_aborted_campaign(
        pdk, tmp_path, monkeypatch):
    from silk import Variable
    from silk.exceptions import SimulationError
    from silk.optimize import Optimizer, VariableSpace

    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)}, n=1)
    tb.add_spec('within range', 'y0', '<', 1)
    tb.set_monte_carlo(3, seed=41)
    x = Variable('x', value=1, bounds=(1, 2))
    y = Variable('y', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace([x, y]))
    opt.add_objective(None, statistic='yield', maximize=True)
    opt.add_constraint(None, min=.1, statistic='yield', confidence=.95)

    def abort(*args, **kwargs):
        raise SimulationError('unclassified abort')

    with monkeypatch.context() as patch:
        patch.setattr(tb, '_run_plan', abort)
        failed, = opt.sweep(2, method='grid', max_failures=1)
    assert failed['status'] == 'simulation_failure'
    allocation = failed['verification']['confidence']
    assert allocation['candidate_count'] == 4
    assert allocation['tails'][0]['alpha'] == pytest.approx(.05 / 8)
    opt.history.clear()
    with pytest.raises(MonteCarloError, match='requires fresh Monte Carlo samples'):
        opt.evaluate({'x': 1, 'y': 1})
    assert opt.history == []
    tb.set_monte_carlo(3, seed=42)
    second = opt.evaluate({'x': 1, 'y': 1})
    assert second['verification']['confidence']['call_index'] == 2
    assert second['verification']['confidence']['tails'][0]['alpha'] == pytest.approx(.05 / 6)


def test_optimizer_confidence_inconclusive_without_statistical_rejection(pdk, tmp_path):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)}, n=1)
    tb.add_spec('within range', 'y0', '<', 1)
    tb.set_monte_carlo(10, seed=42)
    x = Variable('x', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace([x]))
    opt.add_objective(None, statistic='yield', maximize=True)
    opt.add_constraint(None, min=.99, statistic='yield', confidence=.95)
    record = opt.evaluate({'x': 1})
    assert record['status'] == 'success'
    assert record['verification']['complete']
    point, = record['verification']['monte_carlo'][0]['points']
    assert point['fraction'] == 1
    assert point['lower'] < .99
    assert point['upper'] is None
    assert point['decision'] == 'inconclusive'
    assert record['feasible'] is None
    assert opt.best is None
    assert opt.pareto == []


def test_optimizer_invalidates_before_monte_carlo_launch_when_scalar_member_edits_predicate(
        pdk, tmp_path, monkeypatch):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    model = {'offset': Normal(0, SIGMA)}
    _, scalar = chip(pdk, tmp_path / 'scalar', model, n=1)
    _, mc = chip(pdk, tmp_path / 'mc', model, n=1)
    mc.set_monte_carlo(3, seed=9)
    raw = mc.add_metric('reading', lambda _: .3)
    mc.add_metric('derived', raw + 1)
    mc.add_spec('limit', 'derived', '<', 2)

    def mutate(_):
        entry = next(entry for entry in mc._metrics if entry['name'] == 'reading')
        entry['extractor'] = lambda _: 3
        return 0

    scalar.add_metric('mutation', mutate)
    monkeypatch.setattr(mc, '_run_plan', lambda *a, **kw: pytest.fail('MC launched'))
    x = Variable('x', value=1, bounds=(1, 2))
    opt = Optimizer({'scalar': scalar, 'mc': mc}, VariableSpace([x]))
    opt.add_objective(None, test='mc', statistic='yield', maximize=True)
    opt.add_constraint(None, test='mc', min=.1, statistic='yield', confidence=.9)

    with pytest.raises(MonteCarloError, match='declarations changed'):
        opt.evaluate({'x': 1})
    record, = opt.history
    assert record['verification']['confidence']['invalidated']
    keys = [('tt', index) for index in range(3)]
    missing = [dict(key=key, reason='suite_interrupted') for key in keys]
    coverage = record['coverage']
    fields = ('planned', 'executed', 'failed', 'skipped')
    assert tuple(coverage[field] for field in fields) == (4, 1, 0, 3)
    assert coverage['missing'] == [dict(item, test='mc') for item in missing]
    assert not coverage['complete']
    mc_coverage = coverage['tests']['mc']
    assert tuple(mc_coverage[field] for field in fields) == (3, 0, 0, 3)
    assert mc_coverage['missing'] == missing
    assert mc_coverage['points'][0]['missing'] == missing
    assert [(row['test'], row['key'], row['status']) for row in record['conditions']] == [
        ('scalar', None, 'success'), *[('mc', key, 'missing') for key in keys]]
    verification = record['verification']
    assert not verification['complete']
    assert [(entry['test'], entry['complete']) for entry in verification['tests']] == [
        ('scalar', True), ('mc', False)]
    point, = verification['monte_carlo'][0]['points']
    assert (point['missing'], point['trials'], point['decision']) == (keys, 0, 'unavailable')
    assert opt.summary()['confidence_allocations'][0]['invalidated']


def test_optimizer_confidence_freezes_metric_bindings_without_resolving_design_values(
        pdk, tmp_path):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)}, n=1)
    x = Variable('x', value=1, bounds=(1, 2))

    def adjusted(sig, bias):
        return sig.y[-1] + getattr(bias, 'value', bias)

    tb.add_metric('adjusted', adjusted, sig=tb.probe('y0'), bias=x)
    tb.add_spec('limit', 'adjusted', '<', 3)
    tb.set_monte_carlo(3, seed=93)
    opt = Optimizer(tb, VariableSpace([x]))
    opt.add_objective(None, statistic='yield', maximize=True)
    opt.add_constraint(None, min=.1, statistic='yield', confidence=.95)
    first, second = opt.sweep(2, method='grid')
    assert first['feasible'] is True
    assert second['feasible'] is True
    assert opt.pareto == [first, second]


def test_optimizer_confidence_tiers_use_one_monotone_call_index(pdk, tmp_path):
    import math
    from fractions import Fraction
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)}, n=1)
    tb.add_spec('limit', 'y0', '<', 1)
    x = Variable('x', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace([x]))
    opt.add_objective(None, statistic='yield', maximize=True)
    tiers = {confidence: [] for confidence in (.95, .9, .99)}
    certificates = {}
    for index, confidence in enumerate(list(tiers) * 8, 1):
        opt.add_constraint(None, min=0, statistic='yield', confidence=confidence)
        tb.set_monte_carlo(1, seed=index)
        record = opt.evaluate({'x': 1})
        certificate = record['verification']['confidence']
        assert certificate['call_index'] == index
        alpha = certificate['tails'][0]['alpha']
        assert Fraction(alpha) <= (1 - Fraction(confidence)) / (index * (index + 1))
        tiers[confidence].append(alpha)
        certificates.setdefault(confidence, record)
        assert opt.best is certificates[confidence]
    for confidence, allocations in tiers.items():
        assert math.fsum(allocations) < 1 - confidence


def test_optimizer_refuses_tail_budget_underflow_before_launch(pdk, tmp_path, monkeypatch):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)}, n=1)
    tb.add_spec('limit', 'y0', '<', 1)
    tb.set_monte_carlo(2, seed=13)
    x = Variable('x', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace([x]))
    opt.add_constraint(None, min=0, statistic='yield', confidence=.95)
    opt._mc_call_count = 10**200
    monkeypatch.setattr(tb, '_run_plan', lambda *a, **kw: pytest.fail('MC launched'))
    with pytest.raises(MonteCarloError, match='alpha is not positive and finite'):
        opt.evaluate({'x': 2})
    assert opt.history == []
    assert opt._mc_call_count == 10**200
    assert 'confidence_allocations' not in opt.summary()


def test_optimizer_preview_and_reordered_behavioral_points(pdk, tmp_path):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    top, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)}, n=1)
    level = Variable('level', value=0)
    tb.netlist.sig_sources_dict['input'].dc = level
    tb.set_variable_values(level, [1, 2])
    tb.set_monte_carlo(4, seed=23, output_mode='new')
    tb.add_spec('low level', 'y0', '<', 1.5)
    bias = Variable('bias', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace([bias]))
    opt.add_objective('y0', statistic='mean')
    before = set(tmp_path.rglob('*'))
    cost = opt.preview(n_workers='all', max_runs=8)
    assert cost['fits'] is True and cost['tests'][0]['workers'] == 1
    assert cost['runs'] == 8 and cost['retry_reserve'] == 0
    assert set(tmp_path.rglob('*')) == before and not opt.history
    assert level.value == 0 and bias.value == 1
    with pytest.raises(ValueError, match='8 required'):
        opt.evaluate({'bias': 2}, max_runs=7)
    assert set(tmp_path.rglob('*')) == before and not opt._mc_used_streams

    first = opt.evaluate({'bias': 1}, max_runs=8)
    second = opt.evaluate({'bias': 2}, max_runs=8, sampling='worst_first')
    order, = second['scheduling']['orders']
    assert order['ordered'] == order['submitted'] == order['canonical'][4:] + order['canonical'][:4]
    assert order['rerun'] == []
    assert second['verification']['complete']
    assert [(row['key'], row['seed'], row['metrics']) for row in first['conditions']] == [
        (row['key'], row['seed'], row['metrics']) for row in second['conditions']]
    assert opt.best is None and opt.pareto == []

    tb.set_monte_carlo(4, seed=24, output_mode='new')
    fresh = opt.evaluate({'bias': 2}, sampling='worst_first')
    assert fresh['scheduling']['orders'][0]['ordered'] == order['ordered']
    assert [row['seed'] for row in fresh['conditions']] != [
        row['seed'] for row in second['conditions']]

    top.elem_dict['c0']['device']._behavioral_params['offset'] = Normal(0, SIGMA * 2)
    tb.set_monte_carlo(4, seed=25, output_mode='new')
    changed_law = opt.evaluate({'bias': 2}, sampling='worst_first')
    cold, = changed_law['scheduling']['orders']
    assert cold['ordered'] == cold['canonical']


@pytest.mark.parametrize('distribution', [Normal(0, SIGMA), Uniform(-SIGMA, SIGMA)])
def test_optimizer_exploration_completes_original_behavioral_draws(pdk, tmp_path, distribution):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    _, tb = chip(pdk, tmp_path, {'offset': distribution}, n=1)
    level = Variable('level', value=0)
    tb.netlist.sig_sources_dict['input'].dc = level
    tb.set_variable_values(level, [1, 2])
    tb.set_monte_carlo(4, seed=33, output_mode='new', record_draws=True)
    bias = Variable('bias', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace([bias])).add_objective('y0', statistic='mean')
    baseline = opt.evaluate({'bias': 1})
    cost = opt.preview(sampling='explore', n_conditions=1, seed=9, n_workers='all')
    keys = cost['tests'][0]['condition_keys']
    point = cost['exploration']['initial_keys'][None][0]

    def partial(history, remaining, *, budget, seed):
        return [remaining[0]['work_key']]

    with pytest.raises(ValueError, match='whole condition groups'):
        opt.evaluate({'bias': 1}, sampling=partial, n_conditions=1)
    assert opt.history[-1]['coverage']['executed'] == 0
    prior_history = opt.history.copy()

    measured = opt.evaluate({'bias': 2}, sampling='explore', n_conditions=1, seed=9,
                            max_runs=8, n_workers='all')
    assert measured['verification']['complete']
    assert [(row['key'], row['seed'], row['metrics']) for row in measured['conditions']] == [
        (row['key'], row['seed'], row['metrics']) for row in baseline['conditions']]
    order, = measured['scheduling']['orders']
    assert order['submitted'] == [(key, i) for key in [point, *[k for k in keys if k != point]]
                                  for i in range(4)]
    assert len({row['rawfile_path'] for row in measured['conditions']}) == 8
    assert opt.history == [*prior_history, measured]
    assert len(list(tmp_path.rglob('draws.csv'))) == 4


def test_optimizer_exploration_keeps_full_confidence_allocation(pdk, tmp_path):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)}, n=1)
    level = Variable('level', value=0)
    tb.netlist.sig_sources_dict['input'].dc = level
    tb.set_variable_values(level, [1, 2])
    tb.set_monte_carlo(4, seed=41)
    tb.add_spec('within range', 'y0', '<', 4)
    bias = Variable('bias', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace([bias]))
    opt.add_constraint(None, statistic='yield', min=.1, confidence=.95)
    opt.add_objective(None, statistic='yield', maximize=True)

    options = dict(method='grid', sampling='explore', n_conditions=1, keep=1)
    with pytest.raises(ValueError, match='12 required'):
        opt.sweep(2, max_runs=11, **options)
    assert not opt.history and not opt._mc_used_streams and opt._mc_call_count == 0
    first, screened = opt.sweep(2, max_runs=12, **options)
    assert first['feasible'] is True and first['verification']['complete']
    assert screened['status'] == 'screened' and screened['feasible'] is None
    for record in (first, screened):
        certificate = record['verification']['confidence']
        assert (certificate['call_index'], certificate['candidate_count'], certificate['tail_count']) == (1, 2, 2)
        assert certificate['tails'][0]['alpha'] == pytest.approx(.05 / 8)
    assert opt.best is first
    with pytest.raises(MonteCarloError, match='requires fresh Monte Carlo samples'):
        opt.evaluate({'bias': 2}, sampling='explore', n_conditions=1)
    assert opt.history == [first, screened]

    tb.set_monte_carlo(4, seed=42)

    def changes_check(history, remaining, *, budget, seed):
        opt.add_constraint(None, statistic='yield', min=.2, confidence=.95)
        return None

    key = opt.preview()['tests'][0]['condition_keys'][0]
    with pytest.raises(MonteCarloError, match='confidence declarations changed'):
        opt.evaluate({'bias': 2}, sampling=changes_check, screen=[key])
    interrupted = opt.history[-1]
    assert interrupted['scheduling']['selection']['role'] == 'interrupted'
    assert interrupted['coverage']['executed'] == 4
    assert interrupted['verification']['confidence']['invalidated']
    assert opt.best is None


@pytest.mark.parametrize('sample_counts', [None, (1, 2)])
def test_optimizer_exploration_selected_suite_preserves_phase_readers(pdk, tmp_path, sample_counts):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    dut, authored = chip(pdk, tmp_path / 'dut', {'offset': Normal(0, SIGMA)}, n=1)
    level = Variable('level', value=0)
    authored.netlist.sig_sources_dict['input'].dc = level
    authored.set_variable_values(level, [1, 2])
    authored.set_monte_carlo(2, seed=73, output_mode='new')
    root = Module('PDK_skywater130', str(tmp_path / 'root'), 'root.cir', pdk_details=pdk)
    for name in ('left', 'right'):
        root.add_module(dut, name, nets={pin: name + '_' + pin for pin in dut.pin_list})
    left, right = [root.get_test('offsets', instance=name) for name in ('left', 'right')]
    bias = Variable('bias', value=1, bounds=(1, 2))
    opt = Optimizer({'left': left, 'right': right}, VariableSpace([bias]))
    opt.add_objective('y0', test='left', statistic='mean')
    options = dict(sampling='explore', n_conditions=1, n_workers=2, sample_counts=sample_counts)
    cost = opt.preview(**options)
    record = opt.evaluate({'bias': 2}, max_runs=cost['required_runs'], **options)
    assert record['verification']['complete']
    assert [entry['target']['owner_path'] for entry in record['verification']['target']] == [
        '$/left', '$/right']
    assert len({row['rawfile_path'] for row in record['conditions']}) == 8
    for alias, selected in [('left', left), ('right', right)]:
        rows = [row for row in record['conditions'] if row['test'] == alias]
        assert len(rows) == 4
        reports = selected.report.reports
        assert list(reports) == [row['key'] for row in rows]
        for row in rows:
            report = reports[row['key']]
            assert report.rawfile_path == row['rawfile_path']
            assert report.sim_results.load_signal('y0', 'V').y[-1] == pytest.approx(row['metrics']['y0'])


@pytest.mark.parametrize('looks,caps', [([6], (20,)), ([2, 4, 6], (20, 10, 3))])
def test_optimizer_fixed_looks_continue_campaign(pdk, tmp_path, looks, caps):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)}, n=1)
    tb.set_monte_carlo(6, seed=33, output_mode='new', record_draws=True)
    bias = Variable('bias', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace([bias])).add_objective('y0', statistic='mean')
    baseline = opt.evaluate({'bias': 1})
    options = dict(sampling='explore', sample_counts=looks)
    assert opt.preview(20, **options)['exploration']['active_caps'] == caps
    record = opt.evaluate({'bias': 1}, max_runs=6, **options)
    assert record['verification']['complete']
    assert [(r['key'], r['seed'], r['metrics']) for r in record['conditions']] == [
        (r['key'], r['seed'], r['metrics']) for r in baseline['conditions']]
    assert record['scheduling']['orders'][0]['submitted'] == [
        r['key'] for r in baseline['conditions']]
    assert len(list(tmp_path.rglob('draws.csv'))) == 2


@pytest.mark.parametrize('keep,subset,required,caps', [
    (3, None, 54900, (20, 10, 3)),
    (5, None, 67500, (20, 10, 5)),
    (3, 9, 32580, (20, 10, 3)),
])
def test_optimizer_fixed_look_reservation(pdk, tmp_path, keep, subset, required, caps):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)}, n=1)
    level = Variable('level', value=0)
    tb.netlist.sig_sources_dict['input'].dc = level
    tb.set_variable_values(level, list(range(45)))
    tb.set_monte_carlo(200, seed=33)
    bias = Variable('bias', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace([bias]))
    options = dict(sampling='explore', sample_counts=(20, 60, 200), keep=keep,
                   n_conditions=subset)
    cost = opt.preview(20, max_runs=required, **options)
    assert cost['required_runs'] == required
    assert cost['fits'] is True
    assert cost['exploration']['active_caps'] == caps
    with pytest.raises(ValueError, match=fr'{required} required'):
        opt.sweep(20, max_runs=required - 1, **options)
    assert not opt.history and not list(tmp_path.rglob('draws.csv'))


@pytest.mark.parametrize('schedule', [[], [True, 6], [2., 6], [0, 6], [4, 4, 6], [3, 2, 6], [2, 5]])
def test_optimizer_fixed_look_refusal(pdk, tmp_path, schedule):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)}, n=6)
    bias = Variable('bias', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace([bias]))
    with pytest.raises(ValueError, match='sample_counts'):
        opt.evaluate({'bias': 2}, sampling='explore', sample_counts=schedule)
    assert not opt.history and bias.value == 1


def test_optimizer_strategy_early_exit_uses_latest_complete_prefix(pdk, tmp_path):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)}, n=1)
    level = Variable('level', value=0)
    tb.netlist.sig_sources_dict['input'].dc = level
    tb.set_variable_values(level, [1, 2])
    tb.set_monte_carlo(6, seed=33, output_mode='new', record_draws=True)
    bias = Variable('bias', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace([bias])).add_objective('y0', statistic='mean')
    calls = []
    retained_readers = []

    def strategy(history, remaining, *, budget, seed):
        calls.append(budget['look_index'])
        if calls == [0]:
            return [row['work_key'] for row in remaining]
        assert budget['look_count'] == 4
        if calls == [0, 1]:
            for row in history[0]['conditions']:
                if row['status'] == 'success':
                    reader = tb.probe('y0').sample(row['key'])
                    retained_readers.append((row['key'], reader, reader.y[-1]))
            condition = remaining[0]['condition_key']
            assert [row['sample_index'] for row in remaining] == [2, 3, 2, 3]
            return [row['work_key'] for row in remaining if row['condition_key'] == condition]
        return None

    options = dict(sampling=strategy, sample_counts=(2, 4, 6))
    record = opt.evaluate({'bias': 2}, max_runs=12, **options)
    assert calls == [0, 1, 1]
    assert record['verification']['complete']
    look = record['scheduling']['escalation']['observations'][-1]
    assert [point['look_count'] for point in look['points'][0]['points']] == [4, 2]
    assert look['reason'] == 'strategy_stopped'
    assert len(retained_readers) == 4
    for key, reader, value in retained_readers:
        assert reader.y[-1] == value
        assert tb.probe('y0').sample(key).y[-1] == value
    assert len(list(tmp_path.rglob('draws.csv'))) == 2


@pytest.mark.parametrize('floor,final_feasible', [(.84, True), (.94, None)])
def test_optimizer_fixed_look_confidence_is_allocated_across_looks(pdk, tmp_path, floor, final_feasible):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)}, n=1)
    tb.set_monte_carlo(60, seed=41)
    tb.add_spec('within range', 'y0', '<', 4)
    bias = Variable('bias', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace([bias]))
    opt.add_constraint(None, statistic='yield', min=floor, confidence=.95)
    opt.add_objective(None, statistic='yield', maximize=True)
    options = dict(sampling='explore', sample_counts=(20, 40, 60))
    record = opt.evaluate({'bias': 1}, **options)
    evidence = record['scheduling']['escalation']['observations']
    assert evidence[0]['points'][0]['points'][0]['lower'] == pytest.approx(.787119982121, abs=1e-12, rel=0)
    assert evidence[0]['points'][0]['points'][0]['decision'] == 'inconclusive'
    assert evidence[-1]['points'][0]['points'][0]['lower'] == pytest.approx(.923308809392, abs=1e-12, rel=0)
    assert record['verification']['confidence']['sample_counts'] == (20, 40, 60)
    assert record['verification']['complete'] and record['feasible'] is final_feasible
    assert opt.best is (record if final_feasible else None)
    opt.history.clear()
    with pytest.raises(MonteCarloError, match='requires fresh Monte Carlo samples'):
        opt.evaluate({'bias': 2}, **options)


def test_optimizer_fixed_look_barriers_do_not_revive_eliminated_candidates(pdk, tmp_path):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)}, n=1)
    tb.set_monte_carlo(3, seed=33)
    bias = Variable('bias', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace([bias])).add_objective('y0', statistic='mean')
    batches = []

    def take_look(history, remaining, *, budget, seed):
        active = budget['active_candidate_ids']
        batches.append((active, [row['sample_index'] for row in remaining]))
        if budget['look_index']:
            dropped = next(row for row in history if row['id'] not in active)
            assert dropped['scheduling']['escalation']['observations'][-1]['reason'] == 'heuristic_screened'
        return [row['work_key'] for row in remaining]

    records = opt.sweep(20, sampling=take_look, sample_counts=(1, 2, 3), max_runs=33)
    assert batches == [(tuple(range(n)), [index] * n) for index, n in enumerate((20, 10, 3))]
    assert [record['coverage']['executed'] for record in records] == [3] * 3 + [2] * 7 + [1] * 10
    assert [record['id'] for record in records if record['verification']['complete']] == [0, 1, 2]


@pytest.mark.parametrize(('mode', 'suite', 'sweep', 'empirical', 'interrupt'), [
    ('explore', False, False, False, KeyboardInterrupt),
    ('explore', True, True, True, SystemExit),
    ('callable', False, True, True, SystemExit),
    ('callable', True, False, False, KeyboardInterrupt),
    ('fixed', False, True, False, KeyboardInterrupt),
    ('fixed', True, False, False, SystemExit),
    ('full', False, False, True, SystemExit),
    ('worst_first', True, True, False, KeyboardInterrupt),
])
def test_optimizer_reserves_interrupted_dispatch(
        pdk, tmp_path, monkeypatch, mode, suite, sweep, empirical, interrupt):
    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    _, left = chip(pdk, tmp_path / 'left', {'offset': Normal(0, SIGMA)}, n=1)
    left.set_monte_carlo(4, seed=51)
    left.add_spec('within range', 'y0', '<', 3)
    if mode not in ('full', 'worst_first'):
        level = Variable('level', value=1)
        left.netlist.sig_sources_dict['input'].dc = level
        left.set_variable_values(level, [1, 2])
    if suite:
        _, right = chip(pdk, tmp_path / 'right', {'offset': Normal(0, SIGMA)}, n=1)
        right.set_monte_carlo(4, seed=61)
    alias = {'test': 'left'} if suite else {}
    bias = Variable('bias', value=1, bounds=(1, 2))
    opt = Optimizer({'left': left, 'right': right} if suite else left, VariableSpace([bias]))
    opt.add_objective('y0', **alias)
    if not empirical:
        opt.add_constraint(None, statistic='yield', min=.01, confidence=.95, **alias)

    observed = []
    dispatched = []
    remember = opt._remember_mc_launch

    def remember_batch(target, invocation):
        dispatched.extend(sample['key'] for sample in target['samples'])
        remember(target, invocation)

    monkeypatch.setattr(opt, '_remember_mc_launch', remember_batch)

    def read_sample(sig):
        reading = final_value(sig)
        observed.append((reading, set(opt._mc_used_streams)))
        if len(observed) == 1:
            raise interrupt()
        return reading

    left.add_metric('interrupting', read_sample, sig=left.probe('y0'))

    def first_group(history, remaining, *, budget, seed):
        first = remaining[0]['work_key']
        condition = remaining[0]['condition_key']
        return [row['work_key'] for row in remaining
                if row['work_key'][:2] == first[:2] and row['condition_key'] == condition]

    options = dict(sampling=mode, n_workers=2 if suite else 1)
    if mode in ('explore', 'fixed', 'callable'):
        options.update(sampling=first_group if mode == 'callable' else 'explore', n_conditions=1)
    if mode == 'fixed':
        options['sample_counts'] = (2, 4)
    opt.preview(2 if sweep else 1, **options)
    assert not opt._mc_used_streams
    with pytest.raises(ValueError, match='max_runs'):
        opt.evaluate({'bias': 1}, max_runs=1, **options)
    if mode == 'callable':
        malformed = dict(options, sampling=lambda history, remaining, **_: [remaining[0]['work_key']])
        with pytest.raises(ValueError, match='whole condition groups'):
            opt.evaluate({'bias': 1}, **malformed)
    assert not observed and not dispatched and not opt._mc_used_streams
    with pytest.raises(interrupt):
        if sweep:
            opt.sweep(2, method='grid', **options)
        else:
            opt.evaluate({'bias': 1}, **options)
    assert len(observed) == 1 and np.isfinite(observed[0][0])

    if empirical:
        opt.add_constraint(None, statistic='yield', min=.01, confidence=.95, **alias)
    with pytest.raises(MonteCarloError, match='requires fresh Monte Carlo samples'):
        opt.evaluate({'bias': 1.5})
    assert len(observed) == 1
    count = 2 if mode == 'fixed' else 4
    assert len({key for key, _ in dispatched}) == 1
    assert [index for _, index in dispatched] == list(range(count))
    expected = {('behavioral', 51, i) for i in range(count)}
    assert observed[0][1] == opt._mc_used_streams == expected
    if mode == 'fixed':
        record = opt.history[0]
        assert record['scheduling']['selection']['role'] == 'interrupted'
        assert record['scheduling']['orders'][0]['submitted'] is None
    left.set_monte_carlo(4, seed=52)
    assert opt.evaluate({'bias': 1.5})['verification']['complete']
    assert len(observed) > 1


@pytest.mark.filterwarnings('error')
@pytest.mark.parametrize('percentile', [0, 25, 50, 75, 100])
def test_optimizer_extreme_percentile_by_condition(pdk, tmp_path, percentile):
    from fractions import Fraction

    from silk import Variable
    from silk.optimize import Optimizer, VariableSpace

    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, SIGMA)}, n=1)
    level = Variable('level', value=1)
    tb.netlist.sig_sources_dict['input'].dc = level
    tb.set_variable_values(level, [1, 2]).set_monte_carlo(2, seed=24)
    pairs = [(-1e308, 1e308), (1e308, 1.7e308)]
    readings = iter(value for pair in pairs for value in pair)
    tb.add_metric('score', lambda _: next(readings))
    bias = Variable('bias', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace([bias]))
    opt.add_objective('score', percentile=percentile, maximize=True)
    record = opt.evaluate({'bias': 1})
    objective, = record['objectives']
    fraction = Fraction(percentile, 100)
    expected = [float(Fraction(a) + fraction * (Fraction(b) - Fraction(a))) for a, b in pairs]
    for point, score in zip(objective['by_condition'], expected, strict=True):
        assert point['value'] == pytest.approx(score)
        assert point['reason'] is None
        assert point['sample_keys'] == [(point['key'], i) for i in range(2)]
    assert objective['value'] == min(expected)
    assert opt.best is record
    assert opt.pareto == [record]
