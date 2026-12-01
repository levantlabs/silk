"""Guards for ``silk/examples/design_loop_walkthrough_sg13g2.py`` — the
flagship design loop, adapted for a third, OSDI-model PDK (TASK-17, following
TASK-16's GF180MCU proof and TASK-18's OSDI bring-up).

Fast tests use the packaged catalog to check the metre-native netlist,
micron accessor, device footprints, both construction styles and the
current-annotation refusal during netlist generation. The slow test runs
with compiled models and checks the measured results, provenance and
pre-layout artifacts.
"""
import os
import subprocess
import sys

import pytest

from tests._env import needs_ngspice, needs_osdi_runnable
from tests._example_conditions import assert_walkthrough_temperatures

# Importing the example must not touch a PDK or a simulator.
from silk.examples import design_loop_walkthrough as dl
from silk.examples import design_loop_walkthrough_sg13g2 as sg

DEVICE_W = {'M1': 'w_in_um', 'M2': 'w_in_um', 'M3': 'w_load_um',
            'M4': 'w_load_um', 'M5': 'w_tail_um', 'M6': 'w_ref_um'}
DEVICE_L = {'M1': dl.L_INPUT_UM, 'M2': dl.L_INPUT_UM, 'M3': dl.L_LOAD_UM,
            'M4': dl.L_LOAD_UM, 'M5': dl.L_TAIL_UM, 'M6': dl.L_TAIL_UM}


# --------------------------------------------------------------------------- #
# fast, PDK-free
# --------------------------------------------------------------------------- #
def test_example_has_no_import_time_pdk_or_simulator_dependency():
    probe = subprocess.run(
        [sys.executable, '-c',
         'from silk.examples import design_loop_walkthrough as dl; '
         'from silk.examples import design_loop_walkthrough_sg13g2; '
         'assert not dl._PDK_CACHE, "import must not load a PDK"'],
        capture_output=True, text=True)
    assert probe.returncode == 0, probe.stderr


def test_persistence_steps_are_reimplemented_and_circuit_steps_stay_shared():
    """The SG13G2 variant shares circuit construction and measurements."""
    assert sg.SG13G2.pdk == 'sg13g2'
    assert sg.SG13G2.corner == 'typical'
    assert sg.SG13G2.nmos == 'nmos_lv' and sg.SG13G2.pmos == 'pmos_lv'
    assert dl.SKY130.corner == 'tt'
    changed = {k for k in sg.INTENT if sg.INTENT[k] != dl.INTENT[k]}
    assert changed == {'vdd_v', 'hot_vdd_v', 'gain_db_min', 'bw_hz_min'}
    assert sg.INTENT['hot_vdd_v'] == pytest.approx(0.9 * sg.INTENT['vdd_v'])
    # Shared definitions remain in the flagship.
    for step in ('build_sampling_buffer', 'wire_pre_layout_tests', 'wire_ac_test',
                 'run_test', 'size_from_intent', 'layout_feedback',
                 'demonstrate_mismatch'):
        assert not hasattr(sg, step), f'{step} should be imported from dl, not reimplemented'
    # Reimplemented, deliberately: the three steps whose flagship originals
    # assume stored current evidence, which no OSDI-PDK design ever has.
    for step in ('characterize_and_store', 'reopen_and_query', 'rebuild_and_restore'):
        assert callable(getattr(sg, step))


def test_sizing_is_the_same_design_rule_on_both_technologies():
    """Sizing depends on intent + grid only; sky130's knobs are unchanged
    (the flagship's own guard pins them) and SG13G2's come from the same
    rule with the same grid, so identical settling/load numbers give
    identical widths."""
    sky = dl.size_from_intent()
    sgk = dl.size_from_intent(sg.INTENT, sg.SG13G2)
    assert sgk == sky
    for key in ('w_in_um', 'w_load_um', 'w_tail_um', 'w_ref_um'):
        steps = sgk[key] / sg.SG13G2.width_grid_um
        assert abs(steps - round(steps)) < 1e-6, (key, sgk[key])


# --------------------------------------------------------------------------- #
# fast, catalog-only geometry and annotation boundary
# --------------------------------------------------------------------------- #
class TestGeometryOnMetreNativePdk:

    def test_netlist_is_in_metres_and_the_accessor_in_microns(self, tmp_path):
        knobs = dl.size_from_intent(sg.INTENT, sg.SG13G2)
        mod, _tests = dl.build_sampling_buffer(knobs, tech=sg.SG13G2,
                                               intent=sg.INTENT,
                                               work_dir=str(tmp_path))
        pdk = mod.pdk_details
        assert pdk.pdk_name == 'sg13g2'
        text = mod.generate_netlist()
        assert text.startswith('.subckt sampling_buffer ')
        assert 'sg13_lv_nmos' in text and 'sg13_lv_pmos' in text
        assert 'w=15.35u l=500n' in text                    # metres, suffixed
        assert 'w=15.35 ' not in text                       # not bare microns
        for name, key in DEVICE_W.items():
            W, L, M = pdk.device_geometry_um(mod.elem_dict[name]['device'])
            assert (W, L, M) == pytest.approx((knobs[key], DEVICE_L[name], 1.0))

    def test_manual_areas_equal_hand_computed_w_l_packing(self, tmp_path):
        """Every device area is W·L·M × packing — not 1e12 or 1e-12 off."""
        from silk.layout.area_model import compute_device_area, compute_module_bounding_box
        knobs = dl.size_from_intent(sg.INTENT, sg.SG13G2)
        mod, _tests = dl.build_sampling_buffer(knobs, tech=sg.SG13G2,
                                               intent=sg.INTENT,
                                               work_dir=str(tmp_path))
        for name, key in DEVICE_W.items():
            hand = knobs[key] * DEVICE_L[name] * 1 * 2.5
            area = compute_device_area(mod.elem_dict[name]['device'], packing_factor=2.5,
                                       pdk=mod.pdk_details)
            assert area == pytest.approx(hand), name
            assert 1.0 < area < 100.0, name
        assert 5.0 < compute_module_bounding_box(mod, packing_factor=2.5)[0] < 50.0

    def test_factory_and_add_element_styles_agree(self, tmp_path):
        knobs = dl.size_from_intent(sg.INTENT, sg.SG13G2)
        geometry = sg.prove_geometry_units(knobs, str(tmp_path))
        assert set(geometry) == set(DEVICE_W)
        for name, g in geometry.items():
            assert g['accessor_um'] == pytest.approx(g['twin_um'])
            assert g['area_um2'] == pytest.approx(g['twin_area_um2'])
            assert g['area_um2'] == pytest.approx(g['hand_um2'])
            assert g['netlist_w_m'] == pytest.approx(g['accessor_um'][0] * 1e-6)

    def test_current_annotation_boundary_is_real_and_documented(self, tmp_path):
        """The refusal happens during netlist generation, before any
        simulator is invoked, using the packaged SG13G2 device catalog."""
        knobs = dl.size_from_intent(sg.INTENT, sg.SG13G2)
        message = sg.prove_current_annotation_boundary(knobs, str(tmp_path))
        assert message == sg.CURRENT_BOUNDARY_MESSAGE
        assert 'OSDI' in message and 'save_device_currents' in message


# --------------------------------------------------------------------------- #
# slow — the documented command, in process (needs OSDI-capable ngspice)
# --------------------------------------------------------------------------- #
@pytest.mark.slow
@pytest.mark.requires_sg13g2
@needs_ngspice
@needs_osdi_runnable('sg13g2')
def test_sg13g2_walkthrough_end_to_end(tmp_path, monkeypatch):
    def unexpected_layout(*args, **kwargs):
        pytest.fail('SG13G2 attempted layout feedback')

    monkeypatch.setattr(dl, 'layout_feedback', unexpected_layout)
    summary = sg.main(str(tmp_path))
    assert_walkthrough_temperatures(summary, include_post_layout=False)
    assert summary['tech'] is sg.SG13G2
    knobs = summary['knobs']

    # Step 0a — every device: netlist metres == accessor microns; area by hand.
    for name, g in summary['geometry'].items():
        assert g['netlist_w_m'] == pytest.approx(knobs[DEVICE_W[name]] * 1e-6)
        assert g['area_um2'] == pytest.approx(
            knobs[DEVICE_W[name]] * DEVICE_L[name] * 2.5)
        assert g['area_um2'] == pytest.approx(g['twin_area_um2'])
    # Step 0b — the boundary is hit for real and the message is exact.
    assert summary['boundary_message'] == sg.CURRENT_BOUNDARY_MESSAGE

    # Steps 3+4 — physically sensible measured bands at SG13G2's 'typical'
    # corner, VDD 1.2 V, light load. The AC sweep is 200 pts/decade, so
    # bandwidth carries a stated +-1.2 % grid resolution (design_loop_
    # walkthrough.wire_ac_test); gain has no comparable sweep-grid quantization.
    metrics = summary['metrics']
    assert 15.0 < metrics['gain_dB'] < 35.0
    assert metrics['gain_dB'] > sg.INTENT['gain_db_min']
    assert 150e6 < metrics['bw_hz'] < 450e6
    assert metrics['bw_hz'] > sg.INTENT['bw_hz_min']
    assert 0.0 < metrics['t_settle_light_s'] < dl.INTENT['settle_light_s_max']
    assert 0.0 < metrics['t_settle_heavy_s'] < dl.INTENT['settle_heavy_s_max']

    # Steps 5+6 — every net's stored spec measurement is restored (all four
    # pre-layout specs); no current evidence exists to restore (the boundary),
    # demonstrated via the real EvidenceNotFoundError rather than skipped.
    assert summary['restored_count'] == 4
    assert summary['bw_pre_hz'] > sg.INTENT['bw_hz_min']
    assert 'routing data is unavailable' in summary['layout_unavailable']
    for key in ('layout', 'bw_post_hz', 'report_post', 'post_version_id'):
        assert key not in summary
    assert summary['mismatch'] == {'edited': 'EvidenceMismatchError'}

    out = summary['out_dir']
    for name in ('report_pre_layout.json', 'report_pre_layout.html', 'design_loop.db'):
        assert os.path.getsize(os.path.join(out, name)) > 0, name
    for name in ('report_post_layout.json', 'report_post_layout.html', 'pre_vs_post_layout.md'):
        assert not os.path.exists(os.path.join(out, name)), name
    recon = summary['report_pre'].spec_reconciliation
    statuses = {o.spec.key: o.status for o in recon.outcomes}
    assert statuses == {'settle_light': 'PASS', 'settle_heavy': 'PASS',
                        'gain': 'PASS', 'bw_pre_layout': 'PASS'}
    netlist = open(summary['netlist_path']).read()
    assert netlist.startswith('.subckt sampling_buffer ')
    assert 'XMM1 vint VINP tail VSS sg13_lv_nmos m=1 w=15.35u l=500n ng=1' in netlist
    assert '__par_' not in netlist


def test_geometry_proof_needs_no_routing_data(tmp_path, monkeypatch):
    def unexpected_layout(*args, **kwargs):
        pytest.fail('SG13G2 geometry proof attempted routing estimation')

    monkeypatch.setattr(sg, 'estimate_layout', unexpected_layout, raising=False)
    geometry = sg.prove_geometry_units(dl.size_from_intent(sg.INTENT, sg.SG13G2),
                                       str(tmp_path))
    assert set(geometry) == set(DEVICE_W)


def test_main_exports_pre_layout_design_without_routing(tmp_path, monkeypatch, capsys):
    def unexpected_layout(*args, **kwargs):
        pytest.fail('SG13G2 attempted layout estimation or injection')

    def characterize(mod, tests, knobs, db_path, out_dir):
        assert set(tests) == {dl.T_STEP_LIGHT, dl.T_STEP_HEAVY, dl.T_AC_PRE}
        return 'version', {}, {}, None

    def rebuild(knobs, db_path, version_id, contexts, work_dir):
        mod, tests = dl.build_sampling_buffer(
            knobs, tech=sg.SG13G2, intent=sg.INTENT, work_dir=work_dir)
        return mod, tests, 4

    monkeypatch.setattr(dl, 'estimate_layout', unexpected_layout)
    monkeypatch.setattr(dl, 'inject_parasitics', unexpected_layout)
    monkeypatch.setattr(dl, 'layout_feedback', unexpected_layout)
    monkeypatch.setattr(sg, 'characterize_and_store', characterize)
    monkeypatch.setattr(sg, 'reopen_and_query', lambda *args: 250e6)
    monkeypatch.setattr(sg, 'rebuild_and_restore', rebuild)
    monkeypatch.setattr(dl, 'demonstrate_mismatch', lambda *args, **kwargs: {})
    summary = sg.main(str(tmp_path))
    assert 'SG13G2 routing data is unavailable' in capsys.readouterr().out
    assert summary['layout_unavailable']
    assert summary['bw_pre_hz'] == 250e6
    assert 'bw_post_hz' not in summary
    netlist = tmp_path / 'sampling_buffer_pre_layout.cir'
    assert summary['netlist_path'] == str(netlist)
    assert '__par_' not in netlist.read_text()
