"""Optimizer.sweep(n_workers=) — parallel design points (TASK-301.5).

Prepare in the parent, simulate through the shared executor
(``silk.simulation.executor``), evaluate in the parent, in point order —
same shape TASK-301.3 uses for ``run_corners()``. PDK-free RC decks below
need no PDK install, only ngspice, and DO request genuine multi-worker
pooling (``n_workers>1``): pickling the ideal ``elements.resistor``/
``capacitor`` classes used here is safe now that TASK-312.3 fixed
``silk.elements.factory``'s "last registration wins" registry for ideal
elements (first registration -- the package singleton built at import
time -- wins instead, so a later PDK load can no longer invalidate them;
this was TASK-301.2's own documented caveat, and TASK-301.3's own
``run_corners(n_workers=4)`` PDK-free test already relies on the same fix).
The one `@pytest.mark.slow` class at the bottom repeats every claim on a
real sky130 NMOS DUT instead, and also reports a measured speedup.
"""
import glob
import os

import pytest

from silk import Port, load_pdk, sources
from silk.circuit.modules import Module
from silk.circuit.variable import Variable
from silk.elements import elements
from silk.exceptions import SimulationError
from silk.optimize import Optimizer, VariableSpace
from silk.optimize import optimizer as optimizer_module
from silk.simulation import Transient
from tests._env import needs_ngspice, needs_pdk


def _build_variable_lowpass_tb(tmp_dir, name, r_value=1000.0):
    """A PDK-free RC low-pass whose resistor is a swept `Variable`.

    Driven by a pulse (not a bare DC source): a constant source settles to
    its DC operating point instantly, before any transient step ever runs,
    so an early-time sample would be R-insensitive and useless as an
    optimizer objective. The pulse's rising edge is what actually exercises
    RC charging, and an early sample distinguishes the R values a sweep
    would compare (TASK-301.5 evidence).
    """
    dut = Module(None, tmp_dir, f'{name}.cir', pdk_details=None,
                 module_name='rc_lowpass_' + name)
    dut.define_module_ports({'in': 'in', 'out': 'out', 'vss': 'ground'})
    r = Variable('r', value=r_value, bounds=(200.0, 20000.0))
    dut.add(elements.resistor('r1', p='in', n='out', value=r))
    dut.add(elements.capacitor('c1', p='out', n='vss', value=1e-9))
    tb = dut.create_test(name)
    tb.add_module_under_test({'in': 'vin', 'out': 'vout', 'vss': '0'})
    pulse = sources.Pulse(v1=0, v2=1, tr=1e-10, tf=1e-10, pw=1e-6, per=2e-6)
    tb.add_source(sources.VoltageSource('vin', positive='vin', negative='0',
                                        dc=0.0, pulse=pulse))
    tb.add_sim_type(Transient(step=1e-9, stop=100e-9))
    tb.add_metric('vout_early', lambda ckt: float(ckt.load_signal('vout', 'V').y[20]))
    tb.add_metric('r_seen', lambda ckt, v=r: v.value)
    tb.add_spec('settles', 'vout_early', '>', -1e9)
    return dut, tb, r


def _build_optimizer(tmp_dir, name):
    dut, tb, r = _build_variable_lowpass_tb(tmp_dir, name)
    opt = Optimizer(tb, VariableSpace([r]))
    opt.add_objective('vout_early', minimize=True)
    opt.add_constraint('vout_early', min=-1e9)
    return opt, dut, tb, r


@needs_ngspice
class TestSerialAndParallelIdentical:
    """AC #1: same points give identical results and best, serial vs
    GENUINE multi-worker pooling, on the PDK-free deck (safe since
    TASK-312.3 -- see the module docstring)."""

    def test_metrics_and_best_match(self, tmp_path):
        opt_serial, _, tb_serial, _ = _build_optimizer(str(tmp_path / 'serial'), 'serial')
        opt_par, _, tb_par, _ = _build_optimizer(str(tmp_path / 'par'), 'par')

        # 'grid' sampling is deterministic (np.linspace over bounds), so two
        # independently constructed VariableSpace objects with the same bounds
        # yield the identical point sequence.
        records_serial = opt_serial.sweep(n=4, method='grid', corner='tt', n_workers=None)
        records_par = opt_par.sweep(n=4, method='grid', corner='tt', n_workers=2)

        assert len(records_serial) == len(records_par) == 4
        for rs, rp in zip(records_serial, records_par):
            assert rs['params'] == rp['params']
            assert rs['status'] == rp['status'] == 'success'
            assert rs['metrics'] == rp['metrics']
            assert rs['feasible'] == rp['feasible']

        best_serial, best_par = opt_serial.best, opt_par.best
        assert best_serial is not None and best_par is not None
        assert best_serial['params'] == best_par['params']
        assert best_serial['metrics'] == best_par['metrics']

    def test_more_workers_than_points_still_matches_serial(self, tmp_path):
        opt_serial, _, _, _ = _build_optimizer(str(tmp_path / 'serial'), 'serial')
        opt_par, _, _, _ = _build_optimizer(str(tmp_path / 'par'), 'par')

        records_serial = opt_serial.sweep(n=3, method='grid', n_workers=1)
        records_par = opt_par.sweep(n=3, method='grid', n_workers=8)

        assert [r['metrics'] for r in records_serial] == [r['metrics'] for r in records_par]


@needs_ngspice
class TestPerPointOutputFolders:
    """AC #2: every point gets its own folder, serial and parallel alike."""

    @pytest.mark.parametrize('n_workers', [None, 2])
    def test_each_point_has_its_own_folder_no_shared_files(self, tmp_path, n_workers):
        opt, dut, tb, r = _build_optimizer(str(tmp_path), 'folders')
        opt.sweep(n=4, method='grid', n_workers=n_workers)

        run_dirs = sorted(glob.glob(os.path.join(dut.dir_folder, '*~run~point_*')))
        assert len(run_dirs) == 4, run_dirs
        cir_files = set()
        raw_files = set()
        for d in run_dirs:
            cirs = glob.glob(os.path.join(d, 'run-*', '*.cir'))
            raws = glob.glob(os.path.join(d, 'run-*', '*.raw'))
            assert len(cirs) == 1, (d, cirs)
            assert len(raws) == 1, (d, raws)
            cir_files.add(os.path.realpath(cirs[0]))
            raw_files.add(os.path.realpath(raws[0]))
        # No two points share a .cir or .raw path.
        assert len(cir_files) == 4
        assert len(raw_files) == 4


@needs_ngspice
class TestLiveNetlistIdentity:
    """AC #2: the live module ends in the same state as after a serial run."""

    def test_identity_preserved_and_reflects_last_point(self, tmp_path):
        opt, dut, tb, r = _build_optimizer(str(tmp_path), 'identity')
        live_netlist = tb.netlist
        # Genuine pooling: result.netlist is a worker's unpickled copy,
        # not tb.netlist itself, so this exercises ModuleTestbench.
        # _evaluate_run's real state-adoption path, not just its no-op
        # (result.netlist is self.netlist) branch.
        records = opt.sweep(n=3, method='grid', n_workers=2)

        # Never replaced by a worker's unpickled copy.
        assert tb.netlist is live_netlist

        # Reflects the LAST point run, exactly as a lone test.run() on that
        # point would leave it: metrics extracted directly from the live
        # object's own state agree with the last record's metrics.
        last = records[-1]
        assert tb.netlist.sim_results_loaded is True
        assert float(tb.netlist.load_signal('vout', 'V').y[20]) == last['metrics']['vout_early']

        # The live object stays usable: evaluate() on it (no new run) must
        # not raise and must reproduce the same report evaluate() would
        # give right after an ordinary serial run() of that last point.
        report = tb.evaluate('tt')
        assert report.metrics['vout_early'] == last['metrics']['vout_early']


@needs_ngspice
class TestWorkerFailureIsolation:
    """AC #3: one point's simulate-step failure is that point's error only."""

    def test_one_bad_point_does_not_abort_the_rest(self, tmp_path, monkeypatch):
        opt, dut, tb, r = _build_optimizer(str(tmp_path), 'failure')
        original = optimizer_module.ModuleTestbench._simulate_run
        calls = {'n': 0}

        def flaky(spec):
            calls['n'] += 1
            if calls['n'] == 2:
                raise SimulationError('injected failure for point 2')
            return original(spec)

        # Monkeypatched in the parent process: only meaningful for the
        # serial in-process path (n_workers=None), where _run_design_point
        # runs in THIS process. A pool worker re-imports the module fresh
        # and would not see this patch — the failure-capture mechanism
        # itself (silk.simulation.executor.run_tasks + _run_design_point)
        # is the same code regardless of n_workers, so this proves it once,
        # in-process, rather than needing a cross-process injection.
        monkeypatch.setattr(optimizer_module.ModuleTestbench, '_simulate_run',
                            staticmethod(flaky))

        records = opt.sweep(n=4, method='grid', n_workers=None)

        assert len(records) == 4
        statuses = [r['status'] for r in records]
        assert statuses.count('simulation_failure') == 1
        assert statuses.count('success') == 3
        failed = [r for r in records if r['status'] == 'simulation_failure']
        assert failed[0]['error_type'] == 'SimulationError'
        assert 'injected failure' in failed[0]['error']


@needs_ngspice
class TestMaxFailuresChunking:
    """max_failures on the new (ModuleTestbench) path: chunk-granularity
    early stop -- exact per-point for n_workers=None/1 (chunk size 1),
    coarser for real parallelism (chunk size = n_workers), documented on
    sweep()."""

    def test_serial_stops_at_exact_count(self, tmp_path, monkeypatch):
        opt, dut, tb, r = _build_optimizer(str(tmp_path), 'maxfail')

        def always_fails(spec):
            raise SimulationError('always fails')

        monkeypatch.setattr(optimizer_module.ModuleTestbench, '_simulate_run',
                            staticmethod(always_fails))

        records = opt.sweep(n=10, method='grid', n_workers=None, max_failures=3)
        assert len(records) == 3
        assert all(rec['status'] == 'simulation_failure' for rec in records)

    def test_budget_reserves_all_points_with_in_flight_failures(self, tmp_path, monkeypatch):
        opt, dut, tb, design = _build_optimizer(str(tmp_path), 'bounded_maxfail')
        run_tasks = optimizer_module.run_tasks
        submitted = []

        def dispatch(tasks, *, n_workers):
            submitted.append((len(tasks), n_workers))
            return run_tasks(tasks, n_workers=1)

        def always_fails(spec):
            raise SimulationError('always fails')

        monkeypatch.setattr('silk.simulation.executor.os.cpu_count', lambda: 2)
        monkeypatch.setattr(optimizer_module, 'run_tasks', dispatch)
        monkeypatch.setattr(type(tb), '_simulate_run', staticmethod(always_fails))
        initial = design.value
        with pytest.raises(ValueError, match='4 required'):
            opt.sweep(4, method='grid', n_workers=2, max_failures=1, max_runs=3)
        assert submitted == [] and not opt.history and design.value == initial

        records = opt.sweep(4, method='grid', n_workers=2, max_failures=1, max_runs=4)
        assert submitted == [(2, 2)]
        record, = records
        assert record['status'] == 'simulation_failure'
        assert len(record) == 11


class TestCustomTestRejectsRealParallel:
    """Custom (non-ModuleTestbench) tests cannot be split across workers."""

    def test_n_workers_greater_than_one_raises(self):
        class MockTest:
            def run(self, corner='tt'):
                return {'metrics': {'g': 1.0}}

        w = Variable('w', value=1.0, bounds=(0.5, 2.0))
        opt = Optimizer(MockTest(), VariableSpace([w]))
        with pytest.raises(TypeError):
            opt.sweep(n=2, method='grid', n_workers=4)

    def test_n_workers_none_is_unaffected(self):
        class MockTest:
            def run(self, corner='tt'):
                return {'metrics': {'g': 1.0}}

        w = Variable('w', value=1.0, bounds=(0.5, 2.0))
        opt = Optimizer(MockTest(), VariableSpace([w]))
        records = opt.sweep(n=3, method='grid', n_workers=None)
        assert len(records) == 3
        assert all(r['status'] == 'success' for r in records)


@pytest.mark.slow
@needs_ngspice
@needs_pdk
class TestRealPdkParallelSweep:
    """Same identity claim again, this time on a real sky130 NMOS DUT under
    genuine multi-worker pooling, and with a real measured speedup -- the
    fast tests above already prove correctness AND real pooling on a
    PDK-free deck (safe since TASK-312.3), so this class exists for the
    realistic device + timing evidence, not to cover a gap in them."""

    def test_serial_and_parallel_match_on_real_pdk(self, tmp_path):
        pdk = load_pdk('sky130')

        def build(subdir):
            width = Variable('w_n', value=2.0, bounds=(1.0, 8.0))
            out = str(tmp_path / subdir)
            os.makedirs(out, exist_ok=True)
            dut = Module('PDK_skywater130', out, 'nmos.cir',
                        pdk_details=pdk, module_name='nmos')
            dut.define_module_ports({
                'D': Port.analog_output(), 'G': Port.analog_input(),
                'S': Port.ground(),
            })
            with dut:
                pdk.nmos1p8('m1', d='D', g='G', s='S', b='S', w=width, l=0.5)
            tb = dut.create_test('current')
            tb.add_module_under_test({'D': 'drain', 'G': 'gate', 'S': '0'})
            emitted_dut = tb.netlist.module_dict['nmos']['device']
            emitted_dut.update_element('m1', ['w'], [width])
            tb.add_source(sources.VoltageSource(
                'drain', positive='drain', negative='0', dc=0.8))
            tb.add_source(sources.VoltageSource(
                'gate', positive='gate', negative='0', dc=1.0))
            tb.add_sim_type(Transient(step=1e-9, stop=10e-9))
            tb.add_metric('drain_current_A',
                          lambda ckt: -float(ckt.load_signal('vdrain', 'I').y[-1]))
            tb.add_spec('conducts', 'drain_current_A', '>', 0.0)
            opt = Optimizer(tb, VariableSpace([width]))
            opt.add_objective('drain_current_A', maximize=True)
            opt.add_constraint('drain_current_A', min=0.0)
            return opt, dut, tb

        opt_serial, dut_serial, tb_serial = build('serial')
        opt_par, dut_par, tb_par = build('par')
        live_netlist = tb_par.netlist

        import time
        t0 = time.time()
        records_serial = opt_serial.sweep(n=4, method='grid', corner='tt', n_workers=None)
        t_serial = time.time() - t0

        t0 = time.time()
        records_par = opt_par.sweep(n=4, method='grid', corner='tt', n_workers=4)
        t_par = time.time() - t0

        assert [r['metrics'] for r in records_serial] == [r['metrics'] for r in records_par]
        assert opt_serial.best['params'] == opt_par.best['params']
        print(f'\nTASK-301.5 real-PDK sweep(n=4): serial {t_serial:.2f}s, '
              f'n_workers=4 {t_par:.2f}s (speedup {t_serial / t_par:.2f}x)')

        # AC #2, with real multi-worker pickling: never replaced by a
        # worker's copy, and each point still gets its own folder.
        assert tb_par.netlist is live_netlist
        last = records_par[-1]
        assert float(tb_par.netlist.load_signal(
            'vdrain', 'I').y[-1]) == -last['metrics']['drain_current_A']
        run_dirs = sorted(glob.glob(os.path.join(dut_par.dir_folder, '*~run~point_*')))
        assert len(run_dirs) == 4, run_dirs
        raw_files = {os.path.realpath(glob.glob(os.path.join(d, 'run-*', '*.raw'))[0])
                    for d in run_dirs}
        assert len(raw_files) == 4


# TASK-509 regressions are dependency-free, including the worker cases.
from tests.test_run_split import replacement_backend, _replacement_bench


@pytest.mark.parametrize('api', ['evaluate', 'serial', 'parallel'])
@pytest.mark.parametrize('declaration', ['mc', 'both'])
def test_optimizer_refuses_pdk_free_monte_carlo_before_preparation(
        tmp_path, monkeypatch, api, declaration):
    from silk.exceptions import MonteCarloError
    tb = _replacement_bench(tmp_path)
    x = Variable('x', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace([x]))
    if declaration in ('mc', 'both'):
        tb.set_monte_carlo(3)
    if declaration in ('corners', 'single_corner', 'both'):
        tb.set_corners(['tt'] if declaration == 'single_corner' else ['tt', 'ss'])
    def forbidden(*args, **kwargs):
        pytest.fail('collection reached preparation or simulation')
    monkeypatch.setattr(tb, '_prepare_run', forbidden)
    monkeypatch.setattr(tb, '_simulate_run', forbidden)
    with pytest.raises(MonteCarloError, match='no PDK device'):
        if api == 'evaluate':
            opt.evaluate({'x': 2})
        else:
            opt.sweep(2, method='grid', n_workers=2 if api == 'parallel' else 1)
    assert opt.history == []
    assert x.value == (2 if api == 'evaluate' else 1)
    assert not list(tmp_path.rglob('*.cir'))


@pytest.mark.parametrize('workers', [1, 2])
@pytest.mark.parametrize('mode', ['before', 'after'])
def test_failed_final_point_matches_serial_live_state(
        tmp_path, replacement_backend, workers, mode):
    tb = _replacement_bench(tmp_path, mode)
    x = Variable('vg', value=1, bounds=(1, 2))
    tb.netlist.sig_sources_dict['vg'].dc = x
    live = tb.netlist
    opt = Optimizer(tb, VariableSpace([x]))
    records = opt.sweep(2, method='grid', n_workers=workers)
    assert [r['status'] for r in records] == ['success', 'simulation_failure']
    assert tb.netlist is live
    assert tb.netlist.sig_sources_dict['vg'].dc is x
    assert x.value == 2
    assert tb.netlist.sim_results_loaded is (mode == 'before')
    if mode == 'before':
        assert tb.netlist.load_signal('vout', 'V').y[-1] == 1.25
        assert 'point_0' in tb.netlist.results_file
    else:
        for name in ('_raw', 'simResultsAll', 'results_file', 'dataFile'):
            assert getattr(tb.netlist, name) is None


@pytest.mark.parametrize('workers', [1, 2])
def test_prepare_failure_preserves_evidence_and_final_parameters(
        tmp_path, replacement_backend, monkeypatch, workers):
    tb = _replacement_bench(tmp_path)
    x = Variable('vg', value=1, bounds=(1, 2))
    tb.netlist.sig_sources_dict['vg'].dc = x
    original = tb._prepare_run
    def prepare(*args, **kwargs):
        if x.value == 2:
            raise SimulationError('preparation failure')
        return original(*args, **kwargs)
    monkeypatch.setattr(tb, '_prepare_run', prepare)
    opt = Optimizer(tb, VariableSpace([x]))
    records = opt.sweep(2, method='grid', n_workers=workers)
    assert [r['status'] for r in records] == ['success', 'simulation_failure']
    assert x.value == 2
    assert tb.netlist.sim_results_loaded
    assert tb.netlist.load_signal('vout', 'V').y[-1] == 1.25


def test_sweep_uses_testbench_planner(tmp_path, replacement_backend, monkeypatch):
    tb = _replacement_bench(tmp_path)
    opt = Optimizer(tb, VariableSpace([Variable('x', value=1, bounds=(1, 2))]))
    calls = []
    original = tb._plan_runs
    def plan(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)
    monkeypatch.setattr(tb, '_plan_runs', plan)
    assert all(r['status'] == 'success' for r in opt.sweep(2, method='grid'))
    assert len(calls) >= 2


@pytest.mark.parametrize('workers', [1, 2])
def test_custom_run_override_is_not_bypassed(tmp_path, workers):
    from silk.circuit.module_test import ModuleTestbench
    class Custom(ModuleTestbench):
        def run(self, corner=None):
            return {'metrics': {'custom': 42}}
    tb = _replacement_bench(tmp_path)
    tb.__class__ = Custom
    opt = Optimizer(tb, VariableSpace([Variable('x', value=1, bounds=(1, 2))]))
    if workers == 2:
        with pytest.raises(TypeError, match='run'):
            opt.sweep(2, method='grid', n_workers=workers)
    else:
        assert [r['metrics'] for r in opt.sweep(2, method='grid')] == [
            {'custom': 42}, {'custom': 42}]


def test_cleared_declarations_allow_scalar_optimizer(tmp_path, replacement_backend):
    tb = _replacement_bench(tmp_path)
    tb.set_monte_carlo(3).set_corners(['tt'])
    tb.set_monte_carlo(None).set_corners(None)
    opt = Optimizer(tb, VariableSpace([Variable('x', value=1, bounds=(1, 2))]))
    assert opt.evaluate({'x': 1})['status'] == 'success'
    assert all(r['status'] == 'success' for r in opt.sweep(2, method='grid'))


def test_unknown_executor_failure_preserves_evidence(tmp_path, replacement_backend, monkeypatch):
    from silk.simulation.executor import RunOutcome
    tb = _replacement_bench(tmp_path)
    tb.run('tt')
    raw = tb.netlist._raw
    x = Variable('x', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace([x]))
    monkeypatch.setattr(optimizer_module, 'run_tasks', lambda tasks, **kw: [
        RunOutcome(index=i, run_dir=t.run_dir, error='transport failure')
        for i, t in enumerate(tasks)])
    records = opt.sweep(2, method='grid', n_workers=2)
    assert [r['status'] for r in records] == ['unexpected_error'] * 2
    assert x.value == 2
    assert tb.netlist._raw is raw
    assert tb.netlist.sim_results_loaded


@pytest.mark.parametrize('workers', [1, 2])
def test_parameter_failure_and_success_order(tmp_path, replacement_backend, monkeypatch, workers):
    tb = _replacement_bench(tmp_path)
    x = Variable('vg', value=1, bounds=(1, 2))
    tb.netlist.sig_sources_dict['vg'].dc = x
    space = VariableSpace([x])
    monkeypatch.setattr(space, 'sample', lambda *a, **kw: [{'vg': 2}, {'vg': 3}])
    records = Optimizer(tb, space).sweep(2, n_workers=workers)
    assert [r['status'] for r in records] == ['success', 'parameter_error']
    assert x.value == 2
    assert tb.netlist.sim_results_loaded


@pytest.mark.parametrize('workers', [1, 2])
def test_success_after_failure_and_metric_error_retain_new_data(
        tmp_path, replacement_backend, monkeypatch, workers):
    tb = _replacement_bench(tmp_path, 'after')
    x = Variable('vg', value=1, bounds=(1, 2))
    tb.netlist.sig_sources_dict['vg'].dc = x
    space = VariableSpace([x])
    monkeypatch.setattr(space, 'sample', lambda *a, **kw: [{'vg': 2}, {'vg': 1}])
    def bad_metric(ckt):
        raise ValueError('metric failed')
    tb.add_metric('bad', bad_metric)
    records = Optimizer(tb, space).sweep(2, n_workers=workers)
    assert [r['status'] for r in records] == ['simulation_failure', 'metric_error']
    assert x.value == 1
    assert tb.netlist.sim_results_loaded
    assert tb.netlist.load_signal('vout', 'V').y[-1] == 1.25


def test_report_interpretation_errors_are_not_simulation_failures(tmp_path, monkeypatch):
    from silk.circuit.spec_report import SpecReport
    tb = _replacement_bench(tmp_path)
    tb.add_metric('not_orderable', lambda ckt: 1j)
    opt = Optimizer(tb, VariableSpace([Variable('x', value=1, bounds=(1, 2))]))
    opt.add_constraint('not_orderable', min=0)
    report = SpecReport(test_name='op', module_name='amp',
                        metrics={'gain': 10, 'not_orderable': 1j})
    monkeypatch.setattr(tb, '_prepare_run', lambda *args, **kwargs: report)
    # A scalar report has completed. Its invalid ordering is a caller error,
    # just as it is in evaluate(), not a failure of the simulation attempt.
    with pytest.raises((TypeError, ValueError)):
        opt.sweep(1)


@pytest.fixture
def nested_optimizer_bench(tmp_path, request, monkeypatch):
    """Two placements ensure preflight keeps the selected ancestor context."""
    tb = _replacement_bench(tmp_path / 'dut')
    dut = tb.module
    middle = Module(None, str(tmp_path / 'middle'), 'middle.cir', None,
                    module_name='middle')
    middle.define_module_ports({'d': 'out', 'g': 'in', 's': 'ground'})
    middle.add_module(dut, 'u1', d='d', g='g', s='s')
    top = Module(None, str(tmp_path / 'top'), 'top.cir', None)
    top.add_module(middle, 'u0', d='out', g='in', s='0')
    for module in (dut, middle, top):
        request.addfinalizer(module.close)
    from pathlib import Path
    import re
    from tests._mock_rawfile import write_complete_rawfile
    backend = tb.netlist.backend

    def launch(_backend, netlist_path, results_dir, **kwargs):
        deck = Path(netlist_path).read_text()
        path = Path(results_dir) / 'synthetic.raw'
        write_complete_rawfile(path, deck, values={'v(vout)': 1.25})
        result = backend.load_raw(str(path))
        temperature = re.search(r'\btemp=([^\s]+)', deck)
        if temperature:
            result.ambient_temperatures = (float(temperature[1]),)
        return result

    monkeypatch.setattr(type(backend), 'run', launch)
    selected = top.get_test('op', instance='u0.u1')
    assert top.list_test_entries()[0].test is selected
    knob = Variable('vg', value=1, bounds=(1, 3))
    tb.netlist.sig_sources_dict['vg'].dc = knob
    return tb, dut, top, selected, knob


def _declare_optimizer_collection(target, declaration):
    if declaration in ('mc', 'all'):
        target.set_monte_carlo(2)
    if declaration in ('corners', 'single_corner', 'all'):
        target.set_corners(['tt'] if declaration == 'single_corner' else ['tt', 'ss'])
    if declaration in ('temperature', 'axes', 'all'):
        target.set_temperatures([27, 85])
    if declaration in ('supply', 'axes', 'all'):
        target.set_supply_voltages([1.0, 1.8], source='vd')


@pytest.mark.parametrize('api', ['evaluate', 'serial', 'parallel'])
@pytest.mark.parametrize('route', ['authored', 'selected', 'inherited'])
@pytest.mark.parametrize('declaration', [
    'mc', 'all'])
@pytest.mark.parametrize('retained', [False, True], ids=['fresh', 'retained'])
def test_optimizer_collection_refusal_preserves_selected_evidence(
        tmp_path, monkeypatch, nested_optimizer_bench,
        api, route, declaration, retained):
    from silk.exceptions import MonteCarloError
    tb, dut, top, selected, knob = nested_optimizer_bench
    bench = tb if route == 'authored' else selected
    opt = Optimizer(bench, VariableSpace([knob]))
    report = bench.run('tt') if retained else None
    reader = bench._result_netlist()
    raw = getattr(reader, '_raw', None)
    if retained:
        assert report.sim_results is not None
        assert reader.load_signal('vout', 'V').y[-1] == 1.25
    # All declarations happen after both the selector and optimizer exist.
    # Inherited grids must be read through the selected receiver, not tb.
    if route == 'inherited':
        if declaration in ('mc', 'corners', 'single_corner', 'all'):
            _declare_optimizer_collection(tb, declaration)
        if declaration in ('temperature', 'axes', 'all'):
            top.set_temperatures([27, 85])
        if declaration in ('supply', 'axes', 'all'):
            top.set_supply_voltages([1.0, 1.8], source='vd')
    else:
        _declare_optimizer_collection(tb, declaration)
    paths = {p: p.read_bytes() if p.is_file() else None
             for p in tmp_path.rglob('*')}

    def forbidden(*args, **kwargs):
        pytest.fail('collection reached preparation or simulation')
    monkeypatch.setattr(tb, '_prepare_run', forbidden)
    monkeypatch.setattr(tb, '_simulate_run', forbidden)
    with pytest.raises(MonteCarloError, match='no PDK device'):
        if api == 'evaluate':
            opt.evaluate({'vg': 2})
        else:
            opt.sweep(2, method='grid', n_workers=2 if api == 'parallel' else 1)
    assert knob.value == (2 if api == 'evaluate' else 1)
    assert opt.history == []
    assert bench._result_netlist() is reader
    assert getattr(reader, '_raw', None) is raw
    if route != 'authored':
        assert selected.report is report
    if retained:
        assert report.sim_results is not None
        assert reader.load_signal('vout', 'V').y[-1] == 1.25
    assert {p: p.read_bytes() if p.is_file() else None
            for p in tmp_path.rglob('*')} == paths


@pytest.mark.parametrize('axis', ['temperature', 'supply'])
@pytest.mark.parametrize('clear_at', ['test', 'owner'])
def test_selected_optimizer_clear_masks_ancestor_list(
        nested_optimizer_bench, axis, clear_at):
    tb, dut, top, selected, knob = nested_optimizer_bench
    top.set_temperature(50)
    top.set_supply_voltage(1.2, source='vd')
    opt = Optimizer(selected, VariableSpace([knob]))
    setter = 'set_temperatures' if axis == 'temperature' else 'set_supply_voltages'
    kwargs = {} if axis == 'temperature' else {'source': 'vd'}
    getattr(top, setter)([27, 85] if axis == 'temperature' else [1.0, 1.8], **kwargs)
    inherited = opt.evaluate({'vg': 2})
    assert inherited['verification']['complete']
    assert inherited['coverage']['planned'] == 2
    getattr(tb if clear_at == 'test' else dut, setter)(None)
    result = opt.evaluate({'vg': 2})
    assert result['status'] == 'success', result['error']
    assert all(r['status'] == 'success' for r in opt.sweep(2, method='grid'))
    report = selected.report
    assert report.owner_path == '$/u0/u1'
    conditions = report.sim_results.operating_conditions
    assert conditions.temperature_c == 50
    assert conditions.supply_voltage_v == 1.2


def test_selected_scalar_optimizer_keeps_serial_and_parallel_contract(
        nested_optimizer_bench):
    tb, dut, top, selected, knob = nested_optimizer_bench
    top.set_temperature(50)
    top.set_supply_voltage(1.2, source='vd')
    opt = Optimizer(selected, VariableSpace([knob]))
    result = opt.evaluate({'vg': 2})
    assert result['status'] == 'success', result['error']
    assert all(r['status'] == 'success' for r in opt.sweep(2, method='grid'))
    report = selected.report
    reader = selected._result_netlist()
    history = list(opt.history)
    value = knob.value
    with pytest.raises(TypeError, match='ModuleTestbench'):
        opt.sweep(2, method='grid', n_workers=2)
    assert knob.value == value
    assert opt.history == history
    assert selected.report is report
    assert selected._result_netlist() is reader
    assert report.owner_path == '$/u0/u1'
    assert report.sim_results.operating_conditions.temperature_c == 50
    assert report.sim_results.operating_conditions.supply_voltage_v == 1.2


def test_optimizer_admits_declared_corner(tmp_path, replacement_backend):
    tb = _replacement_bench(tmp_path)
    tb.set_corners(['tt'])
    x = Variable('x', value=1, bounds=(1, 2))
    record = Optimizer(tb, VariableSpace([x])).evaluate({'x': 2})
    assert record['metrics'] is None
    assert [row['key'] for row in record['conditions']] == ['tt']
    assert record['verification']['complete']


@needs_ngspice
@pytest.mark.parametrize('sampling', ['full', 'worst_first'])
def test_declared_optimizer_real_worker_parity(tmp_path, sampling):
    results = []
    for workers in (1, 2):
        opt, dut, tb, design = _build_optimizer(
            str(tmp_path / f'workers-{workers}'), 'declared')
        condition = Variable('bias', value=0.5, bounds=(0, 1))
        tb.netlist.sig_sources_dict['vin'].dc = condition
        tb.set_variable_values(condition, [0.1, 0.2])
        tb.add_metric('bias_seen', lambda ckt: condition.value)
        try:
            options = {}
            if sampling == 'worst_first':
                opt = Optimizer(tb, opt.space).add_objective('bias_seen')
                options = dict(sampling=sampling, max_runs=4)
            records = opt.sweep(2, method='grid', n_workers=workers, **options)
            assert all(record['verification']['complete'] for record in records), records
            if sampling == 'worst_first':
                first, second = (record['scheduling']['orders'][0] for record in records)
                assert first['canonical'] == first['ordered'] == first['submitted']
                assert second['ordered'] == second['submitted'] == second['canonical'][::-1]
            assert design.value == records[-1]['applied_params']['r']
            assert condition.value == 0.5
            paths = [row['rawfile_path'] for r in records for row in r['conditions']]
            assert len(set(paths)) == 4
            assert all(f'point_{i // 2}' in path for i, path in enumerate(paths))
            results.append((
                [{k: r[k] for k in ('params', 'objectives', 'feasible', 'coverage')}
                 for r in records],
                [[(row['key'], row['metrics']) for row in r['conditions']] for r in records],
                opt.best['id'], [r['id'] for r in opt.pareto]))
        finally:
            dut.close()
    assert results[0] == results[1]


def test_declared_optimizer_selected_targets_are_distinct(nested_optimizer_bench):
    tb, dut, top, selected, knob = nested_optimizer_bench
    top.add_module(dut, 'u2', d='out', g='in', s='0')
    other = top.get_test('op', instance='u2')
    tb.set_temperatures([27, 85])
    tb.add_metric('design', lambda ckt: knob.value)
    opt = Optimizer(selected, VariableSpace([knob])).add_objective('design')
    left = opt.evaluate({'vg': 1})
    assert opt.best is left
    opt.test = other
    assert opt.best is None
    right = opt.evaluate({'vg': 2})
    assert opt.best is right
    assert left['verification']['target']['owner_path'] == '$/u0/u1'
    assert right['verification']['target']['owner_path'] == '$/u2'
    assert {row['rawfile_path'] for row in left['conditions']}.isdisjoint(
        row['rawfile_path'] for row in right['conditions'])


def test_collection_optimizer_forwards_resolved_workers_without_candidate_pool(
        nested_optimizer_bench, monkeypatch):
    from silk.exceptions import SimulationError

    tb, _, top, selected, knob = nested_optimizer_bench
    top.set_temperatures([27, 85])
    calls = []

    def run_plan(planned, *, n_workers, **kwargs):
        calls.append((knob.value, n_workers, [run.key for run in planned]))
        raise SimulationError('all failed', failed={run.key: 'failed' for run in planned})

    def forbidden(*args, **kwargs):
        pytest.fail('optimizer collection entered the candidate pool')

    monkeypatch.setattr(tb, '_run_plan', run_plan)
    monkeypatch.setattr(optimizer_module, 'run_tasks', forbidden)
    monkeypatch.setattr('silk.simulation.executor.os.cpu_count', lambda: 2)
    opt = Optimizer(selected, VariableSpace([knob]))
    opt.evaluate({'vg': 2}, n_workers='all')
    assert calls[0][:2] == (2, 2)
    with pytest.raises(ValueError, match='n_workers'):
        opt.evaluate({'vg': 3}, n_workers=0)
    assert knob.value == 2
    assert len(opt.history) == 1
    records = opt.sweep(3, method='grid', max_failures=2, n_workers=9)
    assert [value for value, _, _ in calls] == [2, 1, 2]
    assert all(workers == 2 and len(keys) == 2 for _, workers, keys in calls)
    assert len(records) == 2
    assert all(r['coverage']['failed'] == 2 for r in records)


def test_declaring_collection_disqualifies_scalar_evidence(nested_optimizer_bench):
    tb, _, top, selected, knob = nested_optimizer_bench
    opt = Optimizer(selected, VariableSpace([knob])).add_objective('gain')
    scalar = opt.evaluate({'vg': 1})
    assert opt.best is scalar
    top.set_temperatures([27, 85])
    assert opt.best is None
    assert opt.pareto == []
    collection = opt.evaluate({'vg': 2})
    assert opt.best is collection
    assert opt.pareto == [collection]


def test_behavioral_collection_budget_resolves_to_serial(nested_optimizer_bench, monkeypatch):
    from silk.circuit.spec_report import CornerResults, SpecReport

    tb, _, top, selected, knob = nested_optimizer_bench
    tb.set_variable_values(Variable('rail', value=1.0), [1.2, 1.8])
    rail, _ = tb._variable_lists[0]
    tb.netlist.sig_sources_dict['vd'].dc = rail
    tb.netlist.simulator = 'behavioral'
    budgets = []

    def run_plan(planned, *, n_workers, **kwargs):
        budgets.append(n_workers)
        return CornerResults({run.key: SpecReport('op', 'amp', {'gain': 10})
                              for run in planned})

    monkeypatch.setattr(tb, '_run_plan', run_plan)
    opt = Optimizer(selected, VariableSpace([knob]))
    record = opt.evaluate({'vg': 2}, n_workers='all')
    assert record['verification']['complete'], record
    assert budgets == [1]
    with pytest.raises(ValueError, match='n_workers'):
        opt.evaluate({'vg': 3}, n_workers=-1)
    assert knob.value == 2
    assert len(opt.history) == 1


@pytest.mark.parametrize('api', ['evaluate', 'sweep', 'preview', 'bounded_evaluate', 'bounded_sweep'])
def test_optimizer_collection_preflight_propagates_promoted_warning(
        tmp_path, monkeypatch, api):
    import warnings

    tb = _replacement_bench(tmp_path)
    tb.set_corners(['tt', 'ss'])
    knob = Variable('x', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace([knob]))
    launched = []

    def launch(*args, **kwargs):
        launched.append(True)
        pytest.fail('preflight warning reached simulation')

    monkeypatch.setattr(type(tb), '_simulate_run', staticmethod(launch))
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        with pytest.raises(UserWarning, match='this deck instantiates no PDK device'):
            if api == 'evaluate':
                opt.evaluate({'x': 2})
            elif api == 'sweep':
                opt.sweep(2, method='grid')
            elif api == 'preview':
                opt.preview(2, method='grid')
            elif api == 'bounded_evaluate':
                opt.evaluate({'x': 2}, max_runs=1)
            else:
                opt.sweep(2, method='grid', max_runs=1)
    assert not launched
    assert opt.history == []
    assert not list(tmp_path.rglob('*.cir'))


@needs_ngspice
def test_suite_real_worker_parity(tmp_path):
    outcomes = []
    for workers in (1, 2):
        dut, slow, design = _build_variable_lowpass_tb(
            str(tmp_path / f'workers-{workers}'), 'suite')
        fast = dut.create_test('scalar')
        fast.add_module_under_test({'in': 'vin', 'out': 'vout', 'vss': '0'})
        fast.add_source(sources.VoltageSource('vin', positive='vin', negative='0', dc=1))
        fast.add_sim_type(Transient(step=1e-9, stop=5e-9))
        fast.add_metric('r_seen', lambda ckt: design.value)
        slow.set_temperatures([27, 85])
        opt = (Optimizer({'transfer/ac': slow, 'start.up': fast}, VariableSpace([design]))
               .add_objective('vout_early', test='transfer/ac')
               .add_objective('r_seen', maximize=True, test='start.up'))
        try:
            records = opt.sweep(2, method='grid', n_workers=workers)
            assert [r['coverage']['executed'] for r in records] == [3, 3]
            assert all(r['verification']['complete'] for r in records), records
            paths = [row['rawfile_path'] for r in records for row in r['conditions']]
            assert len(set(paths)) == 6
            for i, r in enumerate(records):
                assert all(f'point_{i}_test_{int(row["test"] == "start.up")}' in
                           row['rawfile_path'] for row in r['conditions'])
            outcomes.append((
                [{k: r[k] for k in ('objectives', 'constraints', 'feasible', 'coverage')}
                 for r in records],
                [[(row['test'], row['key'], row['metrics']) for row in r['conditions']]
                 for r in records],
                opt.best['id'], [r['id'] for r in opt.pareto]))
        finally:
            dut.close()
    assert outcomes[0] == outcomes[1]


def test_suite_selected_placements_have_independent_evidence(nested_optimizer_bench):
    from silk.circuit.module_placement import instance_children
    from silk.exceptions import ConfigurationError

    tb, dut, top, left, design = nested_optimizer_bench
    middle = next(child for name, child, _, _ in instance_children(top) if name == 'u0')
    middle.create_test('unrelated')
    middle.set_temperatures([20, 30])
    top.set_temperatures([40, 50])
    top.add_module(dut, 'u2', d='out', g='in', s='0')
    right = top.get_test('op', instance='u2')
    tb.add_metric('seen', lambda ckt: design.value)
    tb.add_spec('floor', 'seen', '>=', 1)
    opt = (Optimizer({'left': left, 'right': right}, VariableSpace([design]))
           .add_objective('seen', test='left'))
    first = opt.evaluate({'vg': 2}, n_workers=1)
    second = opt.evaluate({'vg': 3}, n_workers=2)
    for record, applied in ((first, 2), (second, 3)):
        assert record['verification']['complete'], record['verification']
        assert [row['temperature'] for row in record['conditions']] == [20, 30, 40, 50]
        assert [(row['test'], row['metrics']['seen'], row['checks'][-1]['owner_path'])
                for row in record['conditions']] == [
                    ('left', applied, '$/u0/u1'), ('left', applied, '$/u0/u1'),
                    ('right', applied, '$/u2'), ('right', applied, '$/u2')]
        assert len({row['rawfile_path'] for row in record['conditions']}) == 4
    assert design.value == 3
    assert opt.best is first
    dut._tests.pop('op')
    with pytest.raises(ConfigurationError, match='removed or replaced'):
        opt.evaluate({'vg': 1})
    assert design.value == 3


def test_suite_uses_member_budgets_and_counts_failure_once(
        nested_optimizer_bench, monkeypatch):
    from silk.circuit.spec_report import CornerResults, SpecReport

    tb, _, top, selected, knob = nested_optimizer_bench
    behavioral = _replacement_bench(top.dir_folder)
    behavioral.netlist.simulator = 'behavioral'
    rail = Variable('rail', value=1.0, bounds=(0, 2))
    behavioral.netlist.sig_sources_dict['vd'].dc = rail
    behavioral.set_variable_values(rail, [1.2, 1.8])
    tb.set_temperatures([27, 85])
    calls = []

    def behavioral_plan(planned, *, n_workers, run_label, **kwargs):
        calls.append(('behavioral', knob.value, n_workers, run_label))
        raise SimulationError('member failure', failed={run.key: 'failed' for run in planned})

    def spice_plan(planned, *, n_workers, run_label, **kwargs):
        calls.append(('spice', knob.value, n_workers, run_label))
        return CornerResults({run.key: SpecReport('op', 'amp', {'gain': 10})
                              for run in planned})

    def forbidden(*args, **kwargs):
        pytest.fail('suite entered the candidate pool')

    monkeypatch.setattr(behavioral, '_run_plan', behavioral_plan)
    monkeypatch.setattr(tb, '_run_plan', spice_plan)
    monkeypatch.setattr(Optimizer, '_evaluate_points', forbidden)
    monkeypatch.setattr('silk.simulation.executor.os.cpu_count', lambda: 2)
    opt = Optimizer({'a': behavioral, 'b': selected}, VariableSpace([knob]))
    with pytest.raises(ValueError, match='n_workers'):
        opt.evaluate({'vg': 2}, n_workers=0)
    assert calls == []
    records = opt.sweep(3, method='grid', n_workers='all', max_failures=1)
    assert len(records) == 1
    assert calls == [('behavioral', 1, 1, 'point_0_test_0'), ('spice', 1, 2, 'point_0_test_1')]
    assert records[0]['status'] == 'simulation_failure'


def test_suite_repeated_scalar_handle_keeps_distinct_runs(tmp_path, replacement_backend):
    tb = _replacement_bench(tmp_path)
    width = Variable('width', value=1, bounds=(1, 2))
    opt = Optimizer({'first/placement': tb, 'second.placement': tb}, VariableSpace([width]))
    rec = opt.evaluate({'width': 2}, n_workers=2)
    assert rec['verification']['complete']
    assert rec['coverage']['executed'] == 2
    assert [row['key'] for row in rec['conditions']] == [None, None]
    assert [row['test'] for row in rec['conditions']] == ['first/placement', 'second.placement']
    paths = [row['rawfile_path'] for row in rec['conditions']]
    assert len(set(paths)) == 2
    assert all(f'point_0_test_{i}' in path for i, path in enumerate(paths))
    assert opt.best is None and opt.pareto == []


def test_suite_rejects_custom_run_shadowing_selected_handle(nested_optimizer_bench):
    _, _, _, selected, design = nested_optimizer_bench
    space = VariableSpace([design])
    opt = Optimizer({'placed': selected}, space)
    selected.run = lambda **kwargs: {'metrics': {'gain': 10}}
    with pytest.raises(TypeError, match='placed.*single-test'):
        Optimizer({'placed': selected}, space)
    with pytest.raises(TypeError, match='placed.*single-test'):
        opt.evaluate({'vg': 2})
    assert design.value == 1
    assert opt.history == []
    from silk.exceptions import NotSupportedError

    single = Optimizer(selected, space)
    preview = single.preview()
    assert preview['tests'][0]['kind'] == 'custom'
    assert preview['required_runs'] is None
    with pytest.raises(NotSupportedError, match='physical run count cannot be bounded'):
        single.evaluate({'vg': 2}, max_runs=1)
    with pytest.raises(NotSupportedError, match='physical run count cannot be bounded'):
        single.sweep(1, sampling='worst_first')
    assert design.value == 1 and single.history == []
    assert Optimizer(selected, space).evaluate({'vg': 2})['metrics'] == {'gain': 10}


def test_suite_selected_inherited_supply_overlap_refuses_before_apply(
        nested_optimizer_bench, monkeypatch):
    from silk.exceptions import SimulationConfigurationError

    tb, _, top, selected, design = nested_optimizer_bench
    top.set_supply_voltages([1.2, 1.8], source='vd')
    tb.netlist.sig_sources_dict['vd'].dc = design * 2
    opt = Optimizer({'authored': tb, 'selected': selected}, VariableSpace([design]))

    def forbidden(*args, **kwargs):
        pytest.fail('suite with a design overlap reached application or preparation')

    monkeypatch.setattr(opt.space, 'apply', forbidden)
    monkeypatch.setattr(tb, '_prepare_run', forbidden)
    with pytest.raises(SimulationConfigurationError, match="'vg'.*both a design variable"):
        opt.evaluate({'vg': 2})
    assert design.value == 1
    assert opt.history == []


from tests.test_monte_carlo import events, fake_sim, sky130_tb


@pytest.mark.parametrize('workers', [1, 2, 'all'])
def test_optimizer_monte_carlo_workers_preserve_keys_and_scores(
        sky130_tb, fake_sim, monkeypatch, workers):
    from silk.circuit.monte_carlo import derive_sample_seed
    import silk.simulation.executor as executor_module

    executor = executor_module.run_tasks
    budgets = []

    def serial_executor(tasks, n_workers):
        budgets.append(n_workers)
        return executor(tasks, n_workers=1)

    tb = sky130_tb.set_corners(['tt', 'ff']).set_monte_carlo(3, seed=19)
    x = Variable('x', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace([x]))
    opt.add_objective('gain', percentile=95)
    opt.add_constraint(None, min=.9, statistic='yield')
    monkeypatch.setattr(executor_module, 'run_tasks', serial_executor)
    record = opt.evaluate({'x': 2}, n_workers=workers)
    assert record['status'] == 'success'
    assert record['feasible'] is True
    from silk.simulation.executor import resolve_n_workers
    assert set(budgets) == {resolve_n_workers(workers)}
    assert [(row['key'], row['seed']) for row in record['conditions']] == [
        ((corner, i), derive_sample_seed(19, i))
        for corner in ('tt', 'ff') for i in range(3)
    ]
    assert [point['value'] for point in record['objectives'][0]['by_condition']] == [
        pytest.approx(10.475), pytest.approx(12.475)]
    assert opt.best is record


def test_optimizer_monte_carlo_known_failed_samples_and_unknown_abort(
        sky130_tb, fake_sim, monkeypatch):
    from silk.exceptions import SimulationError

    tb = sky130_tb.set_monte_carlo(3, seed=19)
    fake_sim.fail_on(('tt', 0))
    x = Variable('x', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace([x]))
    opt.add_objective('gain')
    opt.add_constraint(None, min=.6, statistic='yield')
    record = opt.evaluate({'x': 1})
    assert record['feasible'] is True
    assert record['status'] == 'success'
    assert record['verification']['complete']
    assert record['coverage']['failed'] == 1
    assert record['objectives'][0]['value'] is None
    assert opt.best is None

    yield_only = Optimizer(tb, opt.space)
    yield_only.add_objective(None, statistic='yield', maximize=True)
    yield_only.add_constraint(None, min=.6, statistic='yield')
    observed = yield_only.evaluate({'x': 1})
    assert observed['objectives'][0]['value'] == pytest.approx(2 / 3)
    assert yield_only.best is observed

    fake_sim.fail_on(('tt', 1), ('tt', 2))
    all_failed = opt.evaluate({'x': 1})
    assert all_failed['status'] == 'simulation_failure'
    assert all_failed['coverage']['failed'] == 3
    assert all_failed['verification']['monte_carlo'][0]['points'][0]['successes'] == 0

    def abort(*args, **kwargs):
        raise SimulationError('no trustworthy failure map')

    monkeypatch.setattr(tb, '_run_plan', abort)
    unknown = opt.evaluate({'x': 1})
    assert unknown['status'] == 'simulation_failure'
    assert [unknown['coverage'][field] for field in ('executed', 'failed', 'skipped')] == [None] * 3
    assert not unknown['verification']['complete']
    assert unknown['feasible'] is None
    order, = unknown['scheduling']['orders']
    assert order['submitted'] is None and order['rerun'] is None


def test_optimizer_refuses_partial_derived_seed_overlap_before_launch(
        sky130_tb, fake_sim, monkeypatch, events):
    from silk.circuit import monte_carlo
    from silk.exceptions import MonteCarloError

    def seed(base, index):
        return base + index

    monkeypatch.setattr(monte_carlo, 'derive_sample_seed', seed)
    tb = sky130_tb.set_monte_carlo(3, seed=19)
    x = Variable('x', value=1, bounds=(1, 2))
    opt = Optimizer(tb, VariableSpace([x]))
    opt.add_objective('gain')
    opt.evaluate({'x': 1})
    launch_count = sum(event[0] == 'sim' for event in events)
    tb.set_monte_carlo(2, seed=21, output_mode='new')
    opt.add_constraint(None, min=.1, statistic='yield', confidence=.95)
    with pytest.raises(MonteCarloError, match='requires fresh Monte Carlo samples'):
        opt.evaluate({'x': 2})
    assert sum(event[0] == 'sim' for event in events) == launch_count
    assert len(opt.history) == 1
    assert 'confidence_allocations' not in opt.summary()


@pytest.mark.slow
@needs_ngspice
@needs_pdk
def test_native_spice_monte_carlo_optimizer_workers(tmp_path):
    from tests.test_monte_carlo import _bench

    results = []
    for workers in (1, 2):
        tb = _bench(tmp_path / str(workers), 'sky130', 'nmos1p8')
        tb.set_monte_carlo(2, seed=29)
        x = Variable('x', value=1, bounds=(1, 2))
        opt = Optimizer(tb, VariableSpace([x]))
        opt.add_objective('gain')
        result = opt.evaluate({'x': 2}, n_workers=workers)
        assert result['feasible'] is True
        assert opt.best is result
        results.append(([(row['key'], row['seed'], row['metrics'])
                         for row in result['conditions']], result['objectives']))
    assert results[0] == results[1]


def test_worst_first_selected_reader_follows_last_dispatched_condition(nested_optimizer_bench):
    tb, _, _, selected, design = nested_optimizer_bench
    tb.set_temperatures([27, 85])
    seen = []

    def temperature(ckt):
        value = ckt.operating_conditions.temperature_c
        seen.append(value)
        return value

    tb.add_metric('temperature', temperature)
    opt = Optimizer(selected, VariableSpace([design])).add_objective('temperature')
    first = opt.evaluate({'vg': 1})
    assert seen == [27, 85]
    seen.clear()
    second = opt.evaluate({'vg': 2}, sampling='worst_first', max_runs=2)
    assert seen == [85, 27]
    assert [row['key'] for row in second['conditions']] == [
        row['key'] for row in first['conditions']]
    reports = selected.report.reports
    assert list(reports) == [row['key'] for row in second['conditions']]
    assert selected.netlist.results_file == second['conditions'][0]['rawfile_path']
    for row in second['conditions']:
        report = reports[row['key']]
        assert report.metrics['temperature'] == row['temperature']
        assert report.sim_results.results_file == row['rawfile_path']
        assert report.sim_results.load_signal('vout', 'V').y[-1] == pytest.approx(1.25)

    seen.clear()
    selected.run()
    assert seen == [27, 85]


def test_bounded_selected_scalar_sweep_refuses_later_collection(
        nested_optimizer_bench, monkeypatch):
    from silk.exceptions import SimulationConfigurationError

    tb, _, _, selected, design = nested_optimizer_bench
    space = VariableSpace([design])
    opt = Optimizer(selected, space)
    apply = space.apply
    prepared = []
    prepare = tb._prepare_run

    def mutate(point):
        apply(point)
        if point['vg'] == 3:
            tb.set_temperatures([27, 85])

    def track_prepare(*args, **kwargs):
        prepared.append(kwargs)
        return prepare(*args, **kwargs)

    monkeypatch.setattr(space, 'apply', mutate)
    monkeypatch.setattr(tb, '_prepare_run', track_prepare)
    with pytest.raises(SimulationConfigurationError, match='scalar run changed after admission'):
        opt.sweep(2, method='grid', max_runs=2)
    assert len(prepared) == 1
    record, = opt.history
    assert record['status'] == 'success'
    assert selected.report.rawfile_path == selected.netlist.results_file


@needs_ngspice
def test_exploration_completion_has_worker_parity(tmp_path):
    outcomes = []
    for workers in (1, 2, 'all'):
        opt, dut, tb, design = _build_optimizer(str(tmp_path / f'explore-{workers}'), 'declared')
        tb.set_temperatures([27, 55, 85])
        opt.add_objective(design)
        try:
            screen = opt.preview()['tests'][0]['condition_keys'][:1]
            records = opt.sweep(2, method='grid', n_workers=workers, sampling='explore',
                                n_conditions=2, screen=screen, keep=1, max_runs=5)
            winner, screened = records
            assert winner['verification']['complete']
            assert screened['status'] == 'screened'
            assert design.value == winner['applied_params']['r']
            assert len({row['rawfile_path'] for record in records for row in record['conditions']
                        if row['status'] == 'success'}) == 5
            assert winner['scheduling']['orders'][0]['submitted'] == [
                key[2] for phase in ('screen', 'explore', 'complete')
                for key in winner['scheduling']['selection']['phases'][phase]]
            outcomes.append((winner['objectives'], winner['coverage'], screened['coverage'],
                             [[(row['key'], row['metrics']) for row in record['conditions']]
                              for record in records]))
        finally:
            dut.close()
    assert outcomes[0] == outcomes[1] == outcomes[2]


@pytest.mark.parametrize('bad_batch', ['old', 'future', 'partial', 'reverse', 'duplicate', 'foreign'])
def test_fixed_look_strategy_batch_refuses_atomically(tmp_path, pdk, bad_batch):
    from silk.simulation.variation import Normal
    from tests._variation_bench import chip

    _, tb = chip(pdk, tmp_path, {'offset': Normal(0, .001)}, n=1)
    tb.set_monte_carlo(6, seed=9)
    opt = Optimizer(tb, VariableSpace([Variable('x', value=1, bounds=(1, 2))]))

    def strategy(history, remaining, *, budget, seed):
        keys = [row['work_key'] for row in remaining]
        if budget['look_index'] == 0:
            return keys
        assert [row['sample_index'] for row in remaining] == [2, 3]
        return {
            'old': [*keys, (0, None, ('tt', 1))],
            'future': [*keys, (0, None, ('tt', 4))],
            'partial': keys[:1],
            'reverse': keys[::-1],
            'duplicate': [*keys, keys[-1]],
            'foreign': [*keys, (1, None, ('tt', 2))],
        }[bad_batch]

    options = dict(sampling=strategy, sample_counts=(2, 4, 6), n_workers='all', max_runs=6)
    assert opt.preview(**options)['tests'][0]['workers'] == 1
    with pytest.raises(ValueError, match='Optimizer sampling strategy:'):
        opt.evaluate({'x': 1}, **options)
    record, = opt.history
    assert record['coverage']['executed'] == 2
    assert record['scheduling']['orders'][0]['submitted'] == [('tt', 0), ('tt', 1)]
    assert [row['key'] for row in record['coverage']['missing']] == [('tt', i) for i in range(2, 6)]
    assert record['scheduling']['selection']['role'] == 'interrupted'


@needs_ngspice
def test_parallel_measurements_bind_each_design_to_its_own_fingerprint(tmp_path):
    from silk.optimize import query_results

    dut, bench, resistance = _build_variable_lowpass_tb(str(tmp_path), 'measurement_points')
    path = tmp_path / 'measurements.sqlite'
    opt = Optimizer(bench, VariableSpace([resistance]), db_path=path)
    try:
        records = opt.sweep(3, method='grid', n_workers=2)
        rows = query_results(path, optimizer=opt)

        assert len(rows) == len(records) == 3
        expected = [200.0, 10100.0, 20000.0]
        assert [row['applied_params']['r'] for row in rows] == expected
        assert [row['metrics']['r_seen'] for row in rows] == expected
        assert [row['metrics'] for row in rows] == [record['metrics'] for record in records]
        assert len({row['metrics']['vout_early'] for row in rows}) == 3
        assert {row['structure_scheme'] for row in rows} == {'silk.structure/v4'}
        assert len({row['structure_hash'] for row in rows}) == 3
        assert all(row['status'] == 'success' for row in rows)
    finally:
        dut.close()
