"""Build and characterize the ASAP7 common-source example."""
from math import isfinite
from pathlib import Path

import pytest

from silk.examples.cs_amp_asap7 import build_cs_amp_asap7
from tests._env import HAVE_XYCE, needs_osdi_runnable, needs_pdk_named


@pytest.fixture(autouse=True)
def isolate_output(monkeypatch, tmp_path):
    monkeypatch.setenv('SILK_EXAMPLES_OUT', str(tmp_path / 'examples'))


def test_build(monkeypatch, tmp_path):
    monkeypatch.setenv('PDK_ROOT', str(tmp_path / 'missing'))
    amp = build_cs_amp_asap7()
    assert amp.module_name == 'cs_amp_asap7'
    assert set(amp.elem_dict) == {'MN', 'MP', 'CL'}
    assert set(amp.pin_list) == {'VDD', 'VSS', 'VIN', 'VBP', 'VOUT'}
    assert set(amp.list_tests()) == {'op', 'ac'}
    assert {(spec.metric, spec.op) for spec in amp._specs} == {
        ('vout_dc', '>'), ('vout_dc', '<'), ('gain_dB', '>'), ('bw_hz', '>'),
    }
    deck = amp.generate_netlist()
    assert 'XMN VOUT VIN VSS VSS nmos_rvt l=20n nfin=3 m=1' in deck
    assert 'XMP VOUT VBP VDD VDD pmos_rvt l=20n nfin=3 m=1' in deck


@pytest.mark.parametrize('name', ['op', 'ac'])
def test_knobs_reach_bench(tmp_path, name):
    amp = build_cs_amp_asap7(nfin_in=2, nfin_load=4, c_load=2e-15,
                             vdd=0.65, vbp=0.25, vin_dc=0.38, simulator='xyce')
    bench = amp.get_test(name).netlist
    assert bench.simulator == 'xyce'
    assert Path(bench.dir_folder).is_relative_to(tmp_path / 'examples')
    deck = bench.elem_dict['dut']['device'].generate_netlist()
    assert 'nmos_rvt l=20n nfin=2 m=1' in deck
    assert 'pmos_rvt l=20n nfin=4 m=1' in deck
    assert 'CCL VOUT VSS 2f' in deck.splitlines()
    assert {key: src.dc for key, src in bench.sig_sources_dict.items()} == {
        'vdd': 0.65, 'vbp': 0.25, 'vin': 0.38,
    }


def test_keyword_only():
    with pytest.raises(TypeError):
        build_cs_amp_asap7(3)


# Tuple order: VOUT (V), gm (S), gds (S), gm/gds, gain (dB), bandwidth (Hz).
# The 111.2.1 plug-in came from the IIC-OSIC-TOOLS 2026.11 image.
_NGSPICE_REFERENCES = {
    '107': (0.3497794600, 192.8851368e-6, 4.930521208e-6, 39.12063830,
            23.90125098, 1.778279410e9),
    '111.2.1': (0.4951256770, 171.0555007e-6, 3.221355169e-6, 53.10047845,
                21.80994727, 1.995262315e9),
}
_XYCE_REFERENCE = (0.3497794518, 192.8851363e-6, 4.930521270e-6, 39.12063770,
                   23.90125086, 1.778279410e9)


@pytest.mark.slow
@pytest.mark.requires_asap7
@needs_pdk_named('asap7')
@pytest.mark.parametrize('simulator', [
    'ngspice',
    pytest.param('xyce', marks=[
        pytest.mark.requires_xyce,
        pytest.mark.skipif(not HAVE_XYCE, reason='needs Xyce (SILK_XYCE_BIN setting or Xyce on PATH)'),
    ]),
])
def test_characterizes_itself(simulator):
    if simulator == 'ngspice':
        gate = needs_osdi_runnable('asap7').mark
        if gate.args[0]:
            pytest.skip(gate.kwargs['reason'])

    amp = build_cs_amp_asap7(simulator=simulator)
    reports = amp.run_all_tests(corner='tt')
    op = reports['cs_amp_asap7.op']
    ac = reports['cs_amp_asap7.ac']
    for report in (op, ac):
        assert not isinstance(report, dict), report
        assert not report.metric_errors
        assert report.passed, report.summary()
    recon = amp.reconcile_specs()
    assert recon.pass_count == 4 and len(recon.outcomes) == 4, recon.summary()

    row = op.op_table()['dut.MN']
    op_values = tuple(op.metrics[key] for key in ('gm', 'gds', 'gm_gds'))
    assert op_values == pytest.approx((row.gm, row.gds, row.gm_gds), rel=1e-6, abs=0)

    bandwidth = ac.metrics['bw_hz']
    transfer = ac.sim_results.load_signal('vout') / ac.sim_results.load_signal('vin')
    assert isfinite(bandwidth) and 0 < transfer.x[0] < bandwidth < transfer.x[-1]
    assert transfer.y[0].real < 0

    measured = (op.metrics['vout_dc'], *op_values, ac.metrics['gain_dB'], bandwidth)
    if simulator == 'xyce':
        assert measured == pytest.approx(_XYCE_REFERENCE, rel=1e-3, abs=0)
    else:
        assert any(measured == pytest.approx(reference, rel=1e-3, abs=0)
                   for reference in _NGSPICE_REFERENCES.values()), measured
