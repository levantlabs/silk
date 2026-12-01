"""Tests for layout section in CircuitReport / generate_report."""
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_amp(pdk, tmp_path):
    from silk.circuit.modules import Module
    amp = Module('PDK_skywater130', str(tmp_path), 'amp.cir',
                 pdk_details=pdk, module_name='amp')
    amp.add(pdk.nmos1p8('mn1', d='vout', g='vin', s='vss', b='vss', w=4, l=0.18, m=1))
    return amp


def _routing_model():
    from silk.layout.routing_model import RoutingModel
    return RoutingModel(sheet_resistance=0.1, cap_area_per_um2=0.04, cap_fringe_per_um=0,
                        j_max=1e-3, min_width=0.14, max_width=10.0)


def _run_estimate(module):
    from silk.layout.estimator import estimate_layout
    return estimate_layout(module, _routing_model(), return_net='vss')


# ---------------------------------------------------------------------------
# CircuitReport.layout_estimate field
# ---------------------------------------------------------------------------

class TestCircuitReportLayoutField:

    def test_layout_estimate_field_defaults_none(self, pdk, tmp_path):
        from silk.circuit.report import generate_report
        amp = _make_amp(pdk, tmp_path)
        report = generate_report(amp, auto_discover_config=False)
        assert report.layout_estimate is None

    def test_layout_estimate_field_set_when_passed(self, pdk, tmp_path):
        from silk.circuit.report import generate_report
        from silk.layout.estimator import LayoutEstimate
        amp = _make_amp(pdk, tmp_path)
        est = _run_estimate(amp)
        report = generate_report(amp, layout_estimate=est,
                                 auto_discover_config=False)
        assert isinstance(report.layout_estimate, LayoutEstimate)

    def test_layout_estimate_matches_passed_value(self, pdk, tmp_path):
        from silk.circuit.report import generate_report
        amp = _make_amp(pdk, tmp_path)
        est = _run_estimate(amp)
        report = generate_report(amp, layout_estimate=est,
                                 auto_discover_config=False)
        assert report.layout_estimate is est


# ---------------------------------------------------------------------------
# _to_markdown layout section
# ---------------------------------------------------------------------------

class TestLayoutMarkdownSection:

    def test_no_layout_section_when_none(self, pdk, tmp_path):
        from silk.circuit.report import generate_report
        amp = _make_amp(pdk, tmp_path)
        report = generate_report(amp, auto_discover_config=False)
        md = report._to_markdown()
        assert 'Layout' not in md

    def test_layout_section_present_when_estimate_set(self, pdk, tmp_path):
        from silk.circuit.report import generate_report
        amp = _make_amp(pdk, tmp_path)
        est = _run_estimate(amp)
        report = generate_report(amp, layout_estimate=est,
                                 auto_discover_config=False)
        md = report._to_markdown()
        assert '## Layout' in md

    def test_bounding_box_in_markdown(self, pdk, tmp_path):
        from silk.circuit.report import generate_report
        amp = _make_amp(pdk, tmp_path)
        est = _run_estimate(amp)
        report = generate_report(amp, layout_estimate=est,
                                 auto_discover_config=False)
        md = report._to_markdown()
        assert 'Bounding box' in md or 'bounding' in md.lower()

    def test_net_table_in_markdown(self, pdk, tmp_path):
        from silk.circuit.report import generate_report
        amp = _make_amp(pdk, tmp_path)
        est = _run_estimate(amp)
        report = generate_report(amp, layout_estimate=est,
                                 auto_discover_config=False)
        md = report._to_markdown()
        # Net names should appear
        for net_name in est.nets:
            assert net_name in md

    def test_warnings_in_markdown_when_present(self, pdk, tmp_path):
        from silk.circuit.report import generate_report
        amp = _make_amp(pdk, tmp_path)
        est = _run_estimate(amp)
        report = generate_report(amp, layout_estimate=est,
                                 auto_discover_config=False)
        if est.warnings:
            md = report._to_markdown()
            assert 'warning' in md.lower() or 'Warning' in md


# ---------------------------------------------------------------------------
# save_json layout section
# ---------------------------------------------------------------------------

class TestLayoutJsonSection:

    def test_save_json_without_layout(self, pdk, tmp_path):
        from silk.circuit.report import generate_report
        amp = _make_amp(pdk, tmp_path)
        report = generate_report(amp, auto_discover_config=False)
        out = tmp_path / 'report.json'
        report.save_json(str(out))
        import json
        d = json.loads(out.read_text())
        # layout key should be absent or null
        assert d.get('layout') is None

    def test_save_json_with_layout(self, pdk, tmp_path):
        from silk.circuit.report import generate_report
        amp = _make_amp(pdk, tmp_path)
        est = _run_estimate(amp)
        report = generate_report(amp, layout_estimate=est,
                                 auto_discover_config=False)
        out = tmp_path / 'report_layout.json'
        report.save_json(str(out))
        import json
        d = json.loads(out.read_text())
        assert d['layout'] is not None
        assert 'bounding_box' in d['layout']
        assert 'nets' in d['layout']

    def test_layout_json_nets_have_scalars(self, pdk, tmp_path):
        from silk.circuit.report import generate_report
        amp = _make_amp(pdk, tmp_path)
        est = _run_estimate(amp)
        report = generate_report(amp, layout_estimate=est,
                                 auto_discover_config=False)
        out = tmp_path / 'report_layout2.json'
        report.save_json(str(out))
        import json
        d = json.loads(out.read_text())
        nets = d['layout']['nets']
        for net_name, nl in est.nets.items():
            assert net_name in nets
            assert 'length' in nets[net_name]
            assert 'width' in nets[net_name]
            assert 'r' in nets[net_name]
            assert 'c' in nets[net_name]


# ---------------------------------------------------------------------------
# TASK-28 AC7: packing_factor/routing_overhead provenance is recorded and
# rendered INDEPENDENTLY — one may be present while the other is absent
# (a hand-built or legacy LayoutEstimate), and Markdown must not raise
# TypeError formatting a None heuristic with ':g'.
# ---------------------------------------------------------------------------

def _make_estimate(**provenance):
    from silk.layout.estimator import LayoutEstimate
    return LayoutEstimate(
        computation_mode='statistical',
        routing_model_id='rm',
        timestamp=0.0,
        nets={},
        devices={},
        bounding_box=(1.0, 1.0),
        equivalence_classes={},
        warnings=(),
        **provenance,
    )


class TestLayoutProvenanceMarkdown:

    def test_both_present_renders_both(self, pdk, tmp_path):
        from silk.circuit.report import generate_report
        amp = _make_amp(pdk, tmp_path)
        est = _make_estimate(packing_factor=2.5, routing_overhead=2.0)
        report = generate_report(amp, layout_estimate=est, auto_discover_config=False)
        md = report._to_markdown()
        assert 'packing factor 2.5' in md
        assert 'routing overhead 2' in md

    def test_packing_factor_only_does_not_raise(self, pdk, tmp_path):
        """A packing factor can be present without routing overhead.
        Formatting the report must handle the missing value."""
        from silk.circuit.report import generate_report
        amp = _make_amp(pdk, tmp_path)
        est = _make_estimate(packing_factor=1.5, routing_overhead=None)
        report = generate_report(amp, layout_estimate=est, auto_discover_config=False)
        md = report._to_markdown()   # must not raise
        assert 'packing factor 1.5' in md
        assert 'routing overhead' not in md

    def test_routing_overhead_only_does_not_raise(self, pdk, tmp_path):
        """The mirror case — packing_factor absent, routing_overhead set."""
        from silk.circuit.report import generate_report
        amp = _make_amp(pdk, tmp_path)
        est = _make_estimate(packing_factor=None, routing_overhead=3.0)
        report = generate_report(amp, layout_estimate=est, auto_discover_config=False)
        md = report._to_markdown()   # must not raise
        assert 'routing overhead 3' in md
        assert 'packing factor' not in md

    def test_both_absent_omits_heuristics_line(self, pdk, tmp_path):
        """A captured estimate (no provenance at all) prints no heuristics
        line rather than 'packing factor None'."""
        from silk.circuit.report import generate_report
        amp = _make_amp(pdk, tmp_path)
        est = _make_estimate(packing_factor=None, routing_overhead=None)
        report = generate_report(amp, layout_estimate=est, auto_discover_config=False)
        md = report._to_markdown()
        assert 'Area heuristics' not in md

    def test_save_html_does_not_raise_on_partial_provenance(self, pdk, tmp_path):
        """save_html does not raise on partial provenance (content: see the
        PDK-free reproduction test at the end of this file)."""
        from silk.circuit.report import generate_report
        amp = _make_amp(pdk, tmp_path)
        est = _make_estimate(packing_factor=1.5, routing_overhead=None)
        report = generate_report(amp, layout_estimate=est, auto_discover_config=False)
        out = tmp_path / 'partial.html'
        report.save_html(str(out))   # must not raise
        assert out.exists()


# ---------------------------------------------------------------------------
# TASK-28 AC7: JSON compatibility across provenance shapes — old files
# (written before packing_factor/routing_overhead existed), captured
# estimates (both null), complete (both present), and partial (one present).
# ---------------------------------------------------------------------------

def _layout_dict(**provenance):
    """A minimal on-disk 'layout' dict, as ``save_json`` would write it,
    with the given provenance keys/values (or omitted entirely)."""
    return {
        'computation_mode': 'statistical',
        'routing_model_id': 'rm',
        'timestamp': 0.0,
        'bounding_box': [1.0, 1.0],
        'nets': {},
        'devices': {},
        'warnings': [],
        **provenance,
    }


class TestLayoutProvenanceJsonCompatibility:

    def test_old_format_missing_keys(self, pdk, tmp_path):
        """A file written before packing_factor/routing_overhead existed:
        the keys are absent entirely, not null."""
        from silk.circuit.report import _layout_from_dict
        from silk.layout import inject_parasitics

        le = _layout_from_dict(_layout_dict())
        assert le.packing_factor is None
        assert le.routing_overhead is None
        assert le.return_net is None
        assert le.capacitance_basis is None
        with pytest.raises(ValueError, match="no complete wire-capacitance basis"):
            inject_parasitics(_make_amp(pdk, tmp_path), le)

    def test_captured_both_null(self):
        from silk.circuit.report import _layout_from_dict
        le = _layout_from_dict(_layout_dict(packing_factor=None, routing_overhead=None))
        assert le.packing_factor is None
        assert le.routing_overhead is None

    def test_complete_both_present(self):
        from silk.circuit.report import _layout_from_dict
        le = _layout_from_dict(_layout_dict(packing_factor=2.5, routing_overhead=2.0))
        assert le.packing_factor == 2.5
        assert le.routing_overhead == 2.0


# ---------------------------------------------------------------------------
# required_width_exceeds_max warning through the report paths (TASK-204 AC#9)
# ---------------------------------------------------------------------------

def _run_capped_estimate(module):
    """Same shape as the TASK-204 reproducer: 20 mA on a 1e-3 A/um,
    10 um max_width layer requires 20 um -> capped, with a warning."""
    from silk.layout.estimator import estimate_layout
    for net in module.net_dict.values():
        net.peak_current = 0.020
    return estimate_layout(module, _routing_model(), return_net='vss')


class TestRequiredWidthExceedsMaxReportPaths:

    def test_reason_severity_net_detail_in_markdown(self, pdk, tmp_path):
        from silk.circuit.report import generate_report
        amp = _make_amp(pdk, tmp_path)
        est = _run_capped_estimate(amp)
        w = next(w for w in est.warnings if w.reason == 'required_width_exceeds_max')
        report = generate_report(amp, layout_estimate=est, auto_discover_config=False)
        md = report._to_markdown()
        assert w.reason in md
        assert w.severity in md
        assert w.net_name in md
        assert w.detail in md

    def test_no_global_pass_fail_change(self, pdk, tmp_path):
        """AC#9: the warning must not alter report pass/fail status."""
        from silk.circuit.report import generate_report
        amp = _make_amp(pdk, tmp_path)
        est = _run_capped_estimate(amp)
        report = generate_report(amp, layout_estimate=est, auto_discover_config=False)
        assert report.interface_check_passed is True

    def test_survives_json_save_and_load(self, pdk, tmp_path):
        from silk.circuit.report import generate_report, _layout_from_dict
        amp = _make_amp(pdk, tmp_path)
        est = _run_capped_estimate(amp)
        w = next(w for w in est.warnings if w.reason == 'required_width_exceeds_max')
        report = generate_report(amp, layout_estimate=est, auto_discover_config=False)
        out = tmp_path / 'capped.json'
        report.save_json(str(out))
        import json
        d = json.loads(out.read_text())
        json_warnings = d['layout']['warnings']
        match = next(jw for jw in json_warnings if jw['reason'] == 'required_width_exceeds_max')
        assert match['severity'] == w.severity
        assert match['net_name'] == w.net_name
        assert match['detail'] == w.detail

        reloaded = _layout_from_dict(d['layout'])
        reloaded_match = next(rw for rw in reloaded.warnings
                              if rw.reason == 'required_width_exceeds_max')
        assert reloaded_match.severity == w.severity
        assert reloaded_match.net_name == w.net_name
        assert reloaded_match.detail == w.detail

    def test_partial_packing_factor_only(self):
        from silk.circuit.report import _layout_from_dict
        le = _layout_from_dict(_layout_dict(packing_factor=1.5, routing_overhead=None))
        assert le.packing_factor == 1.5
        assert le.routing_overhead is None

    def test_partial_routing_overhead_only(self):
        from silk.circuit.report import _layout_from_dict
        le = _layout_from_dict(_layout_dict(packing_factor=None, routing_overhead=3.0))
        assert le.packing_factor is None
        assert le.routing_overhead == 3.0

    def test_partial_provenance_survives_a_real_json_file_round_trip(self, pdk, tmp_path):
        """End-to-end: save_json -> load_json -> render, with only one
        heuristic recorded."""
        from silk.circuit.report import generate_report, CircuitReport
        amp = _make_amp(pdk, tmp_path)
        est = _make_estimate(packing_factor=1.5, routing_overhead=None)
        report = generate_report(amp, layout_estimate=est, auto_discover_config=False)
        out = str(tmp_path / 'partial_roundtrip.json')
        report.save_json(out)
        loaded = CircuitReport.load_json(out)
        assert loaded.layout_estimate.packing_factor == 1.5
        assert loaded.layout_estimate.routing_overhead is None
        md = loaded._to_markdown()   # must not raise
        assert 'packing factor 1.5' in md


def test_child_footprint_reaches_attached_markdown_and_json(pdk, tmp_path):
    """Report consumers receive the corrected hierarchy values unchanged."""
    import json
    import math

    from silk.circuit.modules import Module
    from silk.circuit.report import CircuitReport, _layout_from_dict, generate_report
    from silk.layout import estimate_layout

    child = _make_amp(pdk, tmp_path)
    child_est = _run_estimate(child)
    child_report = generate_report(child, layout_estimate=child_est, auto_discover_config=False)
    child_path = tmp_path / 'automatic.json'
    child_report.save_json(str(child_path))
    restored_child = CircuitReport.load_json(str(child_path)).layout_estimate
    assert restored_child.area_basis == 'pdk'
    assert restored_child.devices == child_est.devices
    assert restored_child.nets == child_est.nets
    assert restored_child.bounding_box == child_est.bounding_box
    child_area = math.prod(child_est.bounding_box)
    assert child_area == pytest.approx(2 * (4 + 0.57) * (0.18 + 0.57))
    assert child_est.area_basis == 'pdk'
    parent = Module('PDK_skywater130', str(tmp_path), 'parent.cir',
                    pdk_details=pdk)
    parent.add_module(child, 'xamp')
    instance = parent.elem_dict['xamp']['device']
    assert instance is child
    est = estimate_layout(parent, _routing_model(), return_net='0', packing_factor=7)
    side = math.sqrt(2 * child_area)
    assert est.bounding_box == pytest.approx((side, side))
    assert est.devices['xamp'].area == instance.estimated_area == pytest.approx(child_area)
    assert instance.bounding_box == child_est.bounding_box

    report = generate_report(parent, layout_estimate=est,
                             auto_discover_config=False)
    assert f'**Bounding box:** {side:.2f} × {side:.2f} μm' in report._to_markdown()
    out = tmp_path / 'hierarchy.json'
    report.save_json(str(out))
    layout = json.loads(out.read_text())['layout']
    assert layout['bounding_box'] == pytest.approx([side, side])
    assert layout['devices']['xamp']['area'] == pytest.approx(child_area)
    assert layout['packing_factor'] == 7
    assert layout['area_basis'] == 'manual'
    assert CircuitReport.load_json(str(out)).layout_estimate.area_basis == 'manual'
    del layout['area_basis']
    assert _layout_from_dict(layout).area_basis is None
    assert layout['routing_overhead'] == 2
    assert CircuitReport.load_json(str(out)).layout_estimate.child_footprints == est.child_footprints
    del layout['child_footprints']
    assert _layout_from_dict(layout).child_footprints == {}


def test_attached_estimate_and_warning_reach_markdown_json_and_html(tmp_path):
    """PDK-free repro: overlapping match pairs -> matching_conflict_large_class
    must appear in every format; no estimate -> no layout section."""
    import json
    from silk import Module, generate_report
    from silk.elements import ElementLibrary
    from silk.layout import RoutingModel, estimate_layout

    ckt = Module(None, str(tmp_path), 'review.cir',
                 pdk_details=None, module_name='layout_review')
    elements = ElementLibrary()
    with ckt:
        elements.resistor('r1', p='n1', n='vss', value=1000.0)
        elements.resistor('r2', p='n2', n='vss', value=1000.0)
        elements.resistor('r3', p='n3', n='vss', value=1000.0)
    ckt.declare_match_pair('pair12', 'r1', 'r2')
    ckt.declare_match_pair('pair23', 'r2', 'r3')
    estimate = estimate_layout(ckt, RoutingModel(
        sheet_resistance=0.1, cap_area_per_um2=0.04, cap_fringe_per_um=0,
        j_max=1e-3, min_width=0.14, max_width=10.0,
    ), return_net='vss')
    report = generate_report(ckt, layout_estimate=estimate,
                             auto_discover_config=False)
    plain = generate_report(ckt, auto_discover_config=False)
    md_path, html_path, json_path = (str(tmp_path / n) for n in
                                     ('r.md', 'r.html', 'r.json'))
    report.save(md_path)
    report.save_html(html_path)
    report.save_json(json_path)
    md = open(md_path, encoding='utf-8').read()
    html_text = open(html_path, encoding='utf-8').read()
    js = open(json_path, encoding='utf-8').read()
    assert estimate.warnings
    assert 'matching_conflict_large_class' in md
    assert 'matching_conflict_large_class' in js
    json.loads(js)
    for needle in ('Layout Estimate', 'Layout Warnings',
                   'matching_conflict_large_class', 'Bounding box',
                   'Length (μm)', 'n1', 'n3', 'Equivalence class has 3 members'):
        assert needle in html_text, needle
    # Detail text contains quotes/brackets: must be escaped, not raw.
    assert "[&#x27;n1&#x27;" in html_text or "['n1'" not in html_text
    assert 'Layout Estimate' not in plain._to_html()
    assert 'Layout Estimate' not in plain._to_markdown()
    ckt.close()


def test_sourced_layout_round_trip_preserves_injectable_evidence(pdk, tmp_path):
    from dataclasses import replace

    from silk.circuit.report import CircuitReport, generate_report
    from silk.layout import RoutingModel, estimate_layout, inject_parasitics

    amp = _make_amp(pdk, tmp_path)
    metal = RoutingModel.from_pdk('sky130')
    estimate = estimate_layout(amp, metal, return_net='VSS')
    estimate = replace(estimate, child_footprints={'child': (4.0, 'estimated')})
    report = generate_report(amp, layout_estimate=estimate, auto_discover_config=False)
    path = tmp_path / 'layout.json'
    report.save_json(path)
    reloaded = CircuitReport.load_json(path)
    assert reloaded.layout_estimate == estimate
    for rendered in (reloaded._to_html(), reloaded._to_markdown()):
        for label in ('Area C', 'Fringe C', 'Strip R', 'Return net', 'Child Footprints',
                      'vss', 'area plus fringe', 'substrate'):
            assert label in rendered
    inject_parasitics(amp, reloaded.layout_estimate, 'c_only', routing_model=metal)
    assert amp.passives_dict['__par_C_vout'].nets['n'] == 'vss'


def test_qualified_report_records_assertions(pdk, tmp_path):
    from silk import RoutingModel, estimate_layout
    from silk.circuit.report import CircuitReport, generate_report

    amp = _make_amp(pdk, tmp_path)
    amp.net_dict['vout'].rms_current = 0.0061
    estimate = estimate_layout(amp, RoutingModel.from_pdk('sky130'), return_net='vss',
                               current_statistic='rms', current_temperature=90,
                               current_direction='bidirectional')
    report = generate_report(amp, layout_estimate=estimate, auto_discover_config=False)
    markdown = report._to_markdown()
    assert 'Caller-asserted current temperature' in markdown
    assert 'Caller-asserted current direction' in markdown
    assert 'Governing current check' in report._render_layout_html()
    path = str(tmp_path / 'report.json')
    report.save_json(path)
    assert 'nominal_current' not in (tmp_path / 'report.json').read_text()
    restored = CircuitReport.load_json(path).layout_estimate
    assert restored.current_temperature == 90
    assert restored.current_direction == 'bidirectional'
    assert restored.nets == estimate.nets


def test_qualified_width_domain_governs_in_report_and_json(pdk, tmp_path):
    from dataclasses import replace
    from silk import RoutingModel, estimate_layout
    from silk.circuit.report import CircuitReport, generate_report

    amp = _make_amp(pdk, tmp_path)
    amp.net_dict['vout'].avg_current = 0.002
    amp.net_dict['vout'].rms_current = 0.001
    model = replace(RoutingModel.from_pdk('sky130'), _current_limits=(
        ('average', 'annotated', 0.001, 'A/um', 90, None, 0.14, None, ()),
        ('rms', 'annotated', 0.001, 'A/um', 90, None, 3, None, ()),
    ))
    for statistic, width in (('average', 2), ('rms', 3), ('worst', 3)):
        estimate = estimate_layout(amp, model, return_net='vss',
                                   current_statistic=statistic, current_temperature=90)
        assert estimate.nets['vout'].width == pytest.approx(width)
    assert estimate.nets['vout'].current_governing_check == 'rms'

    report = generate_report(amp, layout_estimate=estimate, auto_discover_config=False)
    path = tmp_path / 'qualified-width-domain.json'
    report.save_json(path)
    reloaded = CircuitReport.load_json(path)
    assert reloaded.layout_estimate.nets['vout'].current_governing_check == 'rms'
    for rendered in (report, reloaded):
        assert '| average, rms | rms | peak |' in rendered._to_markdown()
        assert '<td>average, rms</td><td>rms</td><td>peak</td>' in rendered._render_layout_html()


def test_matched_groups_round_trip(pdk, tmp_path):
    import json

    from silk.circuit.report import CircuitReport, _layout_from_dict, generate_report

    amp = _make_amp(pdk, tmp_path)
    amp.add(pdk.nmos1p8('mn2', d='dn', g='gn', s='vss', b='vss', w=4, l=0.18))
    amp.declare_match_pair('pair', 'mn1', 'mn2')
    estimate = _run_estimate(amp)
    assert len(estimate.equivalence_classes) == 2
    report = generate_report(amp, layout_estimate=estimate, auto_discover_config=False)
    path = tmp_path / 'groups.json'
    report.save_json(str(path))
    saved = json.loads(path.read_text())
    layout = saved['layout']
    assert layout['equivalence_classes'] == {
        key: list(members) for key, members in estimate.equivalence_classes.items()
    }
    assert saved['schema_version'] == 5
    for restored in (_layout_from_dict(layout), CircuitReport.load_json(str(path)).layout_estimate):
        assert list(restored.equivalence_classes.items()) == list(estimate.equivalence_classes.items())
        assert restored.nets == estimate.nets
    del layout['equivalence_classes']
    assert _layout_from_dict(layout).equivalence_classes == {}
    layout['equivalence_classes'] = {}
    assert _layout_from_dict(layout).equivalence_classes == {}


def test_layout_identity_json_allows_checked_injection_and_explicit_old_replay(tmp_path):
    import json

    from silk.circuit.report import CircuitReport, generate_report
    from silk.layout import RoutingModel, capture_layout, estimate_layout, inject_parasitics
    from silk.pdk import load_pdk

    pdk = load_pdk('sky130')
    dut = _make_amp(pdk, tmp_path)
    model = RoutingModel.from_pdk(pdk, layer='met2', reference_layer='met1')
    estimate = estimate_layout(dut, model, return_net='vss', current_temperature=90,
                               current_direction='unidirectional')
    report = generate_report(dut, layout_estimate=estimate, auto_discover_config=False)
    path = tmp_path / 'report.json'
    report.save_json(str(path))
    payload = json.loads(path.read_text())
    assert payload['schema_version'] == 5
    layout = payload['layout']
    assert layout['structure_scheme'] == 'silk.structure/v4'
    assert layout['structure_hash'] == estimate.structure_hash
    assert layout['routing_files'] == [{
        'routing_model_id': model.id,
        'file_sha256': model.routing_file_sha256,
        'layer': 'met2',
        'reference_layer': 'met1',
    }]
    assert model.routing_file_sha256 is not None
    assert layout['caller_asserted_current_temperature_c'] == 90
    assert layout['caller_asserted_current_direction'] == 'unidirectional'
    del model

    reloaded = CircuitReport.load_json(str(path)).layout_estimate
    assert reloaded.digest() == estimate.digest()
    inject_parasitics(dut, reloaded)
    assert dut.passives_dict['__par_C_vout'].value == estimate.nets['vout'].c_farads

    for key in ('structure_scheme', 'structure_hash', 'routing_files'):
        del layout[key]
    path.write_text(json.dumps(payload))
    legacy = CircuitReport.load_json(str(path)).layout_estimate
    assert legacy.structure_scheme is legacy.structure_hash is legacy.routing_files is None
    with pytest.raises(ValueError, match='no supported source-design identity'):
        inject_parasitics(dut, legacy)
    inject_parasitics(dut, legacy, historical_replay=True)
    assert dut._parasitics_stamp['historical_replay'] is True
    assert dut._parasitics_stamp['routing_files'] is None

    captured_report = generate_report(dut, layout_estimate=capture_layout(dut),
                                      auto_discover_config=False)
    captured_report.save_json(str(path))
    capture = CircuitReport.load_json(str(path)).layout_estimate
    with pytest.raises(ValueError, match='no complete wire-capacitance basis'):
        inject_parasitics(dut, capture, historical_replay=True)


def test_applied_parasitics_provenance_round_trips_and_renders_safely(pdk, tmp_path):
    from dataclasses import replace

    from silk.circuit.report import CircuitReport, generate_report
    from silk.circuit.report_diff import diff_reports
    from silk.simulation.provenance import RunProvenance

    stamp = {
        'owner_path': '$/child<img>',
        'estimate_sha256': 'a' * 64,
        'routing_model_id': 'b' * 16,
        'routing_files': None,
        'mode': 'c_only',
        'element_counts': {'C': 3, 'R': 0},
        'historical_replay': True,
    }
    record = RunProvenance.from_dict({
        'scheme': 'silk.provenance/v4', 'run_origin': 'silk-launch',
        'parasitics': [stamp],
    })
    report = generate_report(_make_amp(pdk, tmp_path), auto_discover_config=False)
    report.provenance = [record]
    path = tmp_path / 'report.json'
    report.save_json(str(path))
    loaded = CircuitReport.load_json(str(path))
    assert loaded.provenance[0].to_dict()['parasitics'] == [stamp]
    without_injection = replace(loaded, provenance=[replace(record, parasitics=[])])
    diff = diff_reports(without_injection, loaded)
    assert diff.provenance_diff.changed == [
        {'record': 0, 'field': 'parasitics', 'a': [], 'b': [stamp]},
    ]
    markdown, html = loaded._to_markdown(), loaded._to_html()
    assert r'\$/child&lt;img&gt;' in markdown
    assert '$/child&lt;img&gt;' in html
    for output in (markdown, html):
        assert 'Applied parasitics' in output
        assert 'a' * 64 in output
        assert 'historical replay' in output
        assert '<img>' not in output
