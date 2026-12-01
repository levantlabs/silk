"""ASAP7 analyses through the installed simulator wrappers."""
import tempfile
from pathlib import Path

import pytest
import yaml

from silk import load_pdk, sources
from silk.circuit.modules import Module
from silk.circuit.modules_results import _device_op_params, resolve_device_probe_address
from silk.circuit.ports import PortDir
from silk.circuit.spice_netlister import PySpiceNetlister
from silk.elements import elements
from silk.metrics import propagation_delay, value_at
from silk.simulation import AC, DC, Transient
from tests._env import HAVE_XYCE, needs_osdi_runnable, needs_pdk_named
from tests.test_asap7_catalog import make_dut

pytestmark = [pytest.mark.slow, pytest.mark.requires_asap7, needs_pdk_named('asap7')]


def run_op(pdk, tmp_path, backend):
    dut, tb = make_dut(pdk, tmp_path, backend=backend, m=1)
    dut.save_device_params = True
    for net in ('d', 'g'):
        tb.add_source(sources.VoltageSource(net, positive=net, negative='0', dc=0.7))
    drain_current = tb.probe('M1:id')
    gm = tb.probe('M1:gm')
    supply_current = tb.probe('i(vd)')
    report = dut.run_test('op', corner='tt')
    row = report.op_table()['dut.M1']
    assert row.polarity == 'n'
    assert row.id == pytest.approx(drain_current.y[-1], rel=1e-6, abs=0)
    assert row.gm == pytest.approx(gm.y[-1], rel=1e-6, abs=0)
    return (row.id, row.gm), -supply_current.y[-1]


def require_asap7_osdi():
    # Check plug-in loadability only when this slow test runs.
    gate = needs_osdi_runnable('asap7').mark
    if gate.args[0]:
        pytest.skip(gate.kwargs['reason'])


def test_ngspice_op(tmp_path):
    require_asap7_osdi()
    pdk = load_pdk('asap7')
    measured, terminal_id = run_op(pdk, tmp_path, 'ngspice')
    # Match a complete measured pair from either supported BSIM-CMG plug-in.
    expected = [(107.436e-6, 313.051e-6), (113.405e-6, 306.477e-6)]
    assert any(measured == pytest.approx(pair, rel=1e-3, abs=0) for pair in expected), measured
    assert terminal_id == pytest.approx(measured[0], rel=1e-3, abs=0)


def test_ngspice_osdi_op_preflight(tmp_path, monkeypatch):
    require_asap7_osdi()
    monkeypatch.setattr(PySpiceNetlister, '_PREFLIGHT_CACHE', {})
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))

    pdk = load_pdk('asap7')
    catalog = yaml.safe_load(Path(pdk.model_list).read_text())
    catalog['nmos_rvt']['op_params'].remove('gds')
    catalog_path = tmp_path / 'devices.yaml'
    catalog_path.write_text(yaml.safe_dump(catalog))
    pdk.model_list = str(catalog_path)
    pdk.initializeDeviceList()
    dut, tb = make_dut(pdk, tmp_path)
    address = resolve_device_probe_address(dut, 'M1', 'gds', ammeter_wrapped=False)
    assert {'gds', 'vgs'}.isdisjoint(_device_op_params(address.device))

    netlister = tb.netlist.netlister
    assert netlister._ngspice_preflight_filter(dut, [('M1', 'gds'), ('M1', 'vgs')], 'tt') == [
        ('M1', 'gds')]
    result = netlister._preflight_unavailable_params[('M1', 'vgs')]
    assert result.available is False
    assert "ngspice does not provide 'vgs' for 'nmos_rvt'" in result.reason
    log = Path(result.log_path).read_text().lower()
    assert 'no such parameter' in log
    assert '[vgs]' in log


@pytest.mark.requires_xyce
@pytest.mark.skipif(not HAVE_XYCE, reason='needs Xyce (SILK_XYCE_BIN setting or Xyce on PATH)')
def test_xyce_op(tmp_path):
    measured, terminal_id = run_op(load_pdk('asap7'), tmp_path, 'xyce')
    assert terminal_id == pytest.approx(measured[0], rel=1e-3, abs=0)
    assert measured == pytest.approx((113.405e-6, 306.477e-6), rel=1e-3, abs=0)


@pytest.fixture(params=[
    'ngspice',
    pytest.param('xyce', marks=[
        pytest.mark.requires_xyce,
        pytest.mark.skipif(not HAVE_XYCE, reason='needs Xyce (SILK_XYCE_BIN setting or Xyce on PATH)'),
    ]),
])
def backend(request):
    if request.param == 'ngspice':
        require_asap7_osdi()
    return request.param


# The 111.2.1 values were measured with the IIC-OSIC-TOOLS 2026.11 image
# install. The pinned pdksetup 0.3.2 recipe provides the 107 plug-in.
NGSPICE_REFERENCES = {
    '107': {
        'dc': (81.74e-12, 2.751e-6, 48.0e-6, 113.4e-6),
        'ac': (306.477e-6, 311.202e-6),
        'tran': (5.31e-12, 6.17e-12),
    },
    '111.2.1': {
        'dc': (53.95e-12, 1.806e-6, 42.21e-6, 107.4e-6),
        'ac': (313.051e-6, 316.823e-6),
        'tran': (5.57e-12, 6.33e-12),
    },
}
XYCE_REFERENCE = {
    'dc': (81.67e-12, 2.751e-6, 48.0e-6, 113.4e-6),
    'ac': (306.477e-6, 311.202e-6),
    'tran': (5.31e-12, 6.16e-12),
}


def assert_matches_reference(measured, backend, analysis, tolerances):
    references = NGSPICE_REFERENCES if backend == 'ngspice' else {'Xyce': XYCE_REFERENCE}
    expected = {
        version: tuple(pytest.approx(value, **tol) for value, tol in zip(reference[analysis], tolerances))
        for version, reference in references.items()
    }
    assert any(measured == group for group in expected.values()), (measured, expected)


def run_nmos_sweep(pdk, tmp_path, backend, name, analysis, **gate_params):
    dut, _ = make_dut(pdk, tmp_path, backend=backend)
    tb = dut.create_test(name)
    tb.add_module_under_test({'d': 'd', 'g': 'g', 's': '0'})
    tb.add_source(sources.VoltageSource('vd', positive='d', negative='0', dc=0.7))
    tb.add_source(sources.VoltageSource('vg', positive='g', negative='0', **gate_params))
    tb.add_sim_type(analysis)
    current = tb.probe('i(vd)', analysis=name)
    dut.run_test(name, corner='tt')
    return tb, current


def test_dc_sweep(tmp_path, backend):
    pdk = load_pdk('asap7')
    _bench, current = run_nmos_sweep(
        pdk, tmp_path, backend, 'dc', DC('vg', 0, 0.7, 0.05), dc=0,
    )
    assert current.x[0] == pytest.approx(0, abs=1e-12)
    assert current.x[-1] == pytest.approx(0.7, rel=1e-9, abs=0)
    # Query the verified endpoint directly to allow grid rounding.
    measured = tuple(-value_at(current, voltage) for voltage in (current.x[0], 0.3, 0.5, current.x[-1]))
    assert all(value > 0 for value in measured)
    assert_matches_reference(measured, backend, 'dc', [
        dict(rel=2e-2, abs=0), *[dict(rel=1e-3, abs=0)] * 3,
    ])
    if backend == 'ngspice':
        (op_id, _), _ = run_op(pdk, tmp_path / 'op', backend)
        assert measured[-1] == pytest.approx(op_id, rel=1e-3, abs=0)


def test_ac_sweep(tmp_path, backend):
    pdk = load_pdk('asap7')
    _bench, current = run_nmos_sweep(
        pdk, tmp_path, backend, 'ac', AC(variation='dec', points=5, fstart=1e3, fstop=1e12),
        dc=0.7, ac=1.0,
    )
    assert current.x[0] == pytest.approx(1e3, rel=1e-9, abs=0)
    assert current.x[-1] == pytest.approx(1e12, rel=1e-9, abs=0)
    low_frequency = value_at(current, current.x[0])
    assert low_frequency.real < 0
    measured = (abs(low_frequency), abs(value_at(current, 1e11)))
    assert_matches_reference(measured, backend, 'ac', [dict(rel=1e-3, abs=0)] * 2)
    if backend == 'ngspice':
        (_, op_gm), _ = run_op(pdk, tmp_path / 'op', backend)
        assert measured[0] == pytest.approx(op_gm, rel=1e-3, abs=0)


def test_inverter_transient(tmp_path, backend):
    pdk = load_pdk('asap7')
    dut = Module('asap7', str(tmp_path), 'inv.cir', pdk_details=pdk, module_name='inv')
    dut.define_module_ports({
        'vin': PortDir.IN, 'vout': PortDir.OUT, 'vdd': PortDir.POWER, 'vss': PortDir.GROUND,
    })
    dut.simulator = backend
    dut.add(pdk.nmos_rvt('MN', d='vout', g='vin', s='vss', b='vss', l=0.02, nfin=3))
    dut.add(pdk.pmos_rvt('MP', d='vout', g='vin', s='vdd', b='vdd', l=0.02, nfin=3))
    dut.add(elements.capacitor('CL', p='vout', n='vss', value=1e-15))
    tb = dut.create_test('tran')
    tb.add_module_under_test({'vin': 'vin', 'vout': 'vout', 'vdd': 'vdd', 'vss': '0'})
    tb.add_source(sources.VoltageSource('vdd', positive='vdd', negative='0', dc=0.7))
    pulse = sources.Pulse(v1=0, v2=0.7, td=20e-12, tr=5e-12, tf=5e-12, pw=100e-12, per=250e-12)
    tb.add_source(sources.VoltageSource('vin', positive='vin', negative='0', dc=0, pulse=pulse))
    tb.add_sim_type(Transient(step=0.1e-12, stop=250e-12))
    vin = tb.probe('vin', analysis='tran')
    vout = tb.probe('vout', analysis='tran')
    dut.run_test('tran', corner='tt')

    assert vout.x[-1] == pytest.approx(250e-12, rel=1e-9, abs=0)
    assert abs(vout.y.min()) <= 0.05
    assert abs(vout.y.max() - 0.7) <= 0.05
    tphl = propagation_delay(
        vin, vout, in_threshold=0.35, out_threshold=0.35,
        in_edge='rising', out_edge='falling', start=20e-12,
    )
    tplh = propagation_delay(
        vin, vout, in_threshold=0.35, out_threshold=0.35,
        in_edge='falling', out_edge='rising', start=125e-12,
    )
    assert_matches_reference((tphl, tplh), backend, 'tran', [dict(rel=0, abs=1e-12)] * 2)
