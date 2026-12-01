"""Bias and characterize a single-stage common-source FinFET amplifier.

ASAP7 is a predictive, research-only preview PDK. Size its devices by
integer fin count with a fixed 20 nm channel length and m=1. Simulation
requires the IIC-OSIC-TOOLS layout at `$PDK_ROOT/asap7` (install with
`pdk install asap7` from pdksetup or use the IIC image). Netlist generation
uses the bundled catalog and needs no model install.

Use OSDI-capable ngspice 44 or newer compatible with the installed plug-in
(tested with 47). The BSIM-CMG 107 and 111 plug-ins yield different numbers.
Xyce uses its built-in 107 model.

The OP bench measures the input device's intrinsic gain, gm/gds. The
PMOS load adds output conductance, giving an approximate stage gain of
-gm_in/(gds_in + gds_load). The AC bench measures the full stage transfer.

Run with `MPLBACKEND=Agg .venv/bin/python -m silk.examples.cs_amp_asap7`.
"""
from silk import load_pdk, sources
from silk.circuit.circuit_elements import Port
from silk.circuit.modules import Module
from silk.elements import elements
from silk.examples import example_output_dir
from silk.metrics import bandwidth_3dB, dc_gain_dB, final_value
from silk.simulation import AC, Op

_NFIN_IN = 3
_NFIN_LOAD = 3
_C_LOAD = 1e-15
_VDD = 0.7
_VBP = 0.3
# A silk DC sweep at tt (ngspice 47, BSIM-CMG 107) swept VIN from 0.2 to
# 0.6 V in 0.1 mV steps at VBP = 0.3 V. VIN = 0.3763 V gave the closest
# output to mid-rail, 0.34978 V. With plug-in 111, the same bias gives 0.49513 V.
_VIN_DC = 0.3763


def build_cs_amp_asap7(*, nfin_in=_NFIN_IN, nfin_load=_NFIN_LOAD, c_load=_C_LOAD,
                       vdd=_VDD, vbp=_VBP, vin_dc=_VIN_DC, simulator='ngspice') -> Module:
    """Build the stage and embed OP and AC tests at the supplied bias."""
    amp = Module('asap7', example_output_dir('cs_amp_asap7'), 'cs_amp_asap7.cir',
                 pdk_details=load_pdk('asap7'), module_name='cs_amp_asap7')
    amp.simulator = simulator
    amp.define_module_ports({
        'VDD': Port.supply(), 'VSS': Port.ground(),
        'VIN': Port.analog_input(), 'VBP': Port.analog_input(),
        'VOUT': Port.analog_output(),
    })
    with amp:
        amp.pdk_details.nmos_rvt('MN', d='VOUT', g='VIN', s='VSS', b='VSS',
                                 l=0.02, nfin=nfin_in, m=1)
        amp.pdk_details.pmos_rvt('MP', d='VOUT', g='VBP', s='VDD', b='VDD',
                                 l=0.02, nfin=nfin_load, m=1)
        elements.capacitor('CL', p='VOUT', n='VSS', value=c_load)

    for name, analysis in [('op', Op()), ('ac', AC('dec', 40, 1e3, 1e12))]:
        tb = amp.create_test(name)
        tb.add_module_under_test({
            'VDD': 'vdd', 'VSS': '0', 'VIN': 'vin', 'VBP': 'vbp', 'VOUT': 'vout',
        })
        tb.netlist.simulator = simulator
        tb.add_source(sources.VoltageSource('vdd', positive='vdd', negative='0', dc=vdd))
        tb.add_source(sources.VoltageSource('vbp', positive='vbp', negative='0', dc=vbp))
        tb.add_source(sources.VoltageSource('vin', positive='vin', negative='0',
                                           dc=vin_dc, ac=1.0 if name == 'ac' else 0))
        tb.add_sim_type(analysis)

    op = amp.get_test('op')
    op.save_device_params = True
    gm = op.add_metric('gm', final_value, sig=op.probe('MN:gm'))
    gds = op.add_metric('gds', final_value, sig=op.probe('MN:gds'))
    op.add_metric('gm_gds', gm / gds)
    op.add_metric('vout_dc', final_value, sig=op.probe('vout'))
    op.add_spec('Output bias lower bound', 'vout_dc', '>', 0.2)
    op.add_spec('Output bias upper bound', 'vout_dc', '<', 0.55)

    ac = amp.get_test('ac')
    transfer = ac.probe('vout') / ac.probe('vin')
    ac.add_metric('gain_dB', dc_gain_dB, sig=transfer)
    ac.add_metric('bw_hz', bandwidth_3dB, sig=transfer)
    # At tt, the 107 plug-in and Xyce gave 23.90 dB and 1.78 GHz.
    # The 111 plug-in gave 21.81 dB and 2.00 GHz.
    ac.add_spec('Low-frequency gain (dB)', 'gain_dB', '>', 18.8)
    ac.add_spec('Bandwidth (Hz)', 'bw_hz', '>', 0.88e9)
    return amp


def main(*, simulator='ngspice'):
    """Run both benches and print their metrics and spec results."""
    amp = build_cs_amp_asap7(simulator=simulator)
    reports = amp.run_all_tests(corner='tt')
    for report in reports.values():
        if isinstance(report, dict):
            raise RuntimeError(report['error'])
        print(report.summary())
        for name, value in report.metrics.items():
            print(f"  {name} = {value:.12g}")
    row = reports['cs_amp_asap7.op'].op_table()['dut.MN']
    print(f'MN operating point: gm={row.gm:.6g} S, gds={row.gds:.6g} S, '
          f'gm/gds={row.gm_gds:.6g}')
    print(amp.reconcile_specs().summary())


if __name__ == '__main__':
    main()
