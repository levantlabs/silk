"""SPICE validation of the parasitic-loading feedback loop.

``tests/layout/test_parasitics.py`` pins the added elements, values, and
unchanged original terminal connections without a simulator. This module
checks the resulting added loading in SPICE. The bandwidth change does not
verify inter-terminal resistance, DC wire drop, branch-aware routing, or
extracted post-layout delay.

It builds the 5T OTA (``silk.examples.
ota_5t_guide.build_5t_ota``), whose VOUT is a high-impedance node (simple
current-mirror load, no explicit load cap — see the module's own
``BW_TARGET_HZ`` comment: "measured ~178 MHz at tt, no explicit load cap"),
runs an AC sweep before and after ``estimate_layout`` + ``inject_parasitics``,
and asserts that adding shunt routing capacitance on that high-Z node
*lowers* the -3 dB bandwidth by a margin too large to be numerical noise.

Requires ngspice + a real PDK ($PDK_ROOT) — gated with @pytest.mark.slow.

Run with:
    PDK_ROOT=$HOME/pdk .venv/bin/python -m pytest \
        tests/layout/test_parasitics_effect.py -m "slow or not slow"
"""
import pytest

from tests._env import HAVE_XYCE, needs_ngspice, needs_pdk

# ---------------------------------------------------------------------------
# Synthetic zero-fringe fixture for a deliberately large bandwidth effect.
def _routing_model():
    from silk.layout import RoutingModel
    return RoutingModel(
        sheet_resistance=0.08,   # ohm/sq
        cap_area_per_um2=1.0, cap_fringe_per_um=0,         # fF/um2 -- test stimulus
        j_max=1e-3,              # A/um
        min_width=0.14,          # um
        max_width=10.0,          # um
    )


def _build_ac_testbench(mod, name):
    """Wire a fresh AC testbench onto *mod* and return it.

    Separate benches isolate result files for each measurement. Each bench
    places the live DUT and sees its current capacitor connections.
    """
    from silk import sources
    from silk.simulation import AC

    tb = mod.create_test(name)
    tb.add_module_under_test({
        "VDD": "VDD", "VSS": "0", "VINP": "vinp",
        "VINM": "vinm", "VOUT": "vout", "IBIAS": "ibias",
    })
    tb.add_source(sources.VoltageSource("vdd", positive="VDD", negative="0", dc=1.8))
    tb.add_source(sources.VoltageSource("vbias", positive="ibias", negative="0", dc=0.9))
    tb.add_source(sources.VoltageSource("vinp", positive="vinp", negative="0", dc=0.9, ac=1.0))
    tb.add_source(sources.VoltageSource("vinm", positive="vinm", negative="0", dc=0.9))
    tb.add_sim_type(AC(variation="dec", points=20, fstart=1, fstop=1e9))
    return tb


def _measure_bw(mod, name, corner='tt'):
    """Build a fresh AC testbench on *mod*, run it, return the -3 dB BW (Hz)."""
    from silk.metrics import bandwidth_3dB
    tb = _build_ac_testbench(mod, name)
    report = tb.run(corner=corner)
    return bandwidth_3dB(report.sim_results.load_signal("vout"))


# Minimum relative bandwidth drop we require to call the effect "real,
# not noise". The measured drop with the RoutingModel above is ~20.6%
# (177.8 MHz -> 141.3 MHz); 10% leaves a healthy margin either side.
_MIN_RELATIVE_DROP = 0.10


@pytest.mark.slow
@needs_pdk
@needs_ngspice
def test_shunt_routing_capacitance_lowers_ota_bandwidth():
    """The core claim: estimate -> inject -> simulate changes a real result.

    VOUT on the 5T OTA is a high-impedance node (current-mirror load, no
    unity-gain feedback, no explicit load cap). Adding shunt routing
    capacitance there must push the dominant pole down and lower the -3 dB
    bandwidth — that's basic RC-pole physics, and it's the entire point of
    the estimate -> inject -> simulate loop: parasitics silk *estimates*
    from a statistical wirelength model actually change what
    ``module.simulate()`` reports, not just what elements sit in
    ``passives_dict``.
    """
    from silk.examples.ota_5t_guide import build_5t_ota
    from silk.layout import estimate_layout, inject_parasitics

    mod = build_5t_ota()

    bw_before = _measure_bw(mod, "ac_before_parasitics")
    assert bw_before > 0.0, "baseline AC sweep produced no measurable bandwidth"

    routing_model = _routing_model()
    estimate = estimate_layout(mod, routing_model, return_net='VSS')
    inject_parasitics(mod, estimate, mode='c_only', routing_model=routing_model)

    # Sanity: the loop actually put something on VOUT before we trust the
    # simulated consequence of it.
    assert 'VOUT' in estimate.nets
    assert estimate.nets['VOUT'].c > 0.0
    assert mod.passives_dict['__par_C_VOUT'].value == estimate.nets['VOUT'].c_farads

    bw_after = _measure_bw(mod, "ac_after_parasitics")

    # The physically-correct direction: more shunt C on a high-Z node -> lower BW.
    assert bw_after < bw_before, (
        f"expected shunt routing capacitance to LOWER bandwidth; "
        f"got bw_before={bw_before/1e6:.3f} MHz, bw_after={bw_after/1e6:.3f} MHz"
    )

    relative_drop = (bw_before - bw_after) / bw_before
    assert relative_drop > _MIN_RELATIVE_DROP, (
        f"bandwidth dropped by only {relative_drop:.1%}, too small to be "
        f"confidently distinguished from simulation noise "
        f"(bw_before={bw_before/1e6:.3f} MHz, bw_after={bw_after/1e6:.3f} MHz)"
    )


@pytest.mark.slow
@needs_pdk
@needs_ngspice
def test_reinjecting_parasitics_is_idempotent_end_to_end():
    """Calling inject_parasitics twice on the same estimate must not double
    up elements — cheap to check inline since we already have a live module
    and estimate from an ngspice-gated run of this suite."""
    from silk.examples.ota_5t_guide import build_5t_ota
    from silk.layout import estimate_layout, inject_parasitics

    mod = build_5t_ota()
    routing_model = _routing_model()
    estimate = estimate_layout(mod, routing_model, return_net='VSS')

    inject_parasitics(mod, estimate, mode='c_only', routing_model=routing_model)
    count_after_first = len(mod.passives_dict)
    par_nets_after_first = sorted(k for k in mod.net_dict if k.startswith('__par_'))

    inject_parasitics(mod, estimate, mode='c_only', routing_model=routing_model)
    count_after_second = len(mod.passives_dict)
    par_nets_after_second = sorted(k for k in mod.net_dict if k.startswith('__par_'))

    assert count_after_second == count_after_first
    assert par_nets_after_second == par_nets_after_first

    # And the re-injected circuit still simulates to the same bandwidth —
    # idempotent means the *simulated result* doesn't drift either.
    bw_first = _measure_bw(mod, "ac_after_first_inject")
    inject_parasitics(mod, estimate, mode='c_only', routing_model=routing_model)
    bw_second = _measure_bw(mod, "ac_after_second_inject")
    assert bw_first == pytest.approx(bw_second, rel=1e-9)


@pytest.mark.slow
@pytest.mark.parametrize('simulator', [
    pytest.param('ngspice', marks=needs_ngspice),
    pytest.param('xyce', marks=[pytest.mark.requires_xyce, pytest.mark.skipif(
        not HAVE_XYCE,
        reason='needs configured Xyce')]),
])
@pytest.mark.parametrize('return_net', ['0', 'vss'])
def test_injected_capacitor_step_follows_return(pdk, tmp_path, simulator, return_net):
    """A 1 kohm / 1 nF step charges by 1-exp(-1) after one microsecond.

    With a vss port, a 2 V parent return checks that loading follows the
    binding rather than silently going to global ground.
    """
    import numpy as np
    from silk.circuit.modules import Module
    from silk.elements import elements
    from silk.layout import LayoutEstimate, NetLayout, inject_parasitics
    from tests.layout.test_parasitics import _with_test_identity
    from silk.simulation import Transient
    from silk import sources

    child = Module('sky130', str(tmp_path), 'block.cir', pdk_details=pdk,
                   module_name='blk')
    child.define_module_ports({'inp': 'input', 'out': 'output', 'vss': 'inout'})
    child.add(elements.resistor('drive', p='inp', n='out', value=1000))
    estimate = LayoutEstimate(
        computation_mode='statistical', routing_model_id='test', timestamp=0,
        nets={'out': NetLayout(length=1, width=1, r=1, c=1e6,
                               equivalence_class=None, c_area=1e6, c_fringe=0)},
        devices={}, bounding_box=(1, 1), equivalence_classes={}, warnings=(),
        return_net=return_net, capacitance_basis='area_plus_fringe',
    )
    model = _routing_model()
    estimate = _with_test_identity(child, estimate, model)
    inject_parasitics(child, estimate, return_net=return_net, routing_model=model)
    mod = Module('sky130', str(tmp_path), 'step.cir', pdk_details=pdk)
    mod.simulator = simulator
    mod.add_element(child, 'dut', inp='vin', out='vout', vss='vneg')
    mod.add_source(sources.vpulse('step', positive='vin', negative='vneg',
                                 v1=0, v2=1, td=1e-7, tr=1e-9, tf=1e-9,
                                 pw=5e-6, per=10e-6))
    # Move the return as well: a local shunt follows its return; a global
    # shunt charges from zero in response to the full 3 V input step.
    mod.add_source(sources.vpulse('return', positive='vneg', negative='0',
                                 v1=0, v2=2, td=1e-7, tr=1e-9, tf=1e-9,
                                 pw=5e-6, per=10e-6))
    mod.add_sim_type(Transient(step=1e-9, stop=2e-6))
    mod.simulate()
    signal = mod.load_signal('vout')
    voltage = np.interp(1.1005e-6, signal.x, signal.y)
    expected = (2 + (1 - np.exp(-1))) if return_net == 'vss' else 3 * (1 - np.exp(-1))
    assert voltage == pytest.approx(expected, abs=0.006)


def test_default_injects_full_capacitance_into_ota(tmp_path, monkeypatch):
    from silk.examples.ota_5t_guide import build_5t_ota
    from silk.layout import RoutingModel, estimate_layout, inject_parasitics

    monkeypatch.setenv('SILK_EXAMPLES_OUT', str(tmp_path))
    ota = build_5t_ota()
    estimate = estimate_layout(ota, RoutingModel.from_pdk(ota.pdk_details),
                               return_net='VSS')
    inject_parasitics(ota, estimate)
    cap = ota.passives_dict['__par_C_VOUT']
    assert cap.nets == {'p': 'VOUT', 'n': 'VSS'}
    assert cap.value == estimate.nets['VOUT'].c_farads
