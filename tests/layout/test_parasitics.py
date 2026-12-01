"""Tests for silk.layout.parasitics — inject_parasitics."""
import pytest

from silk.exceptions import CircuitError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_amp(pdk, tmp_path):
    from silk.circuit.modules import Module
    amp = Module('PDK_skywater130', str(tmp_path), 'amp.cir',
                 pdk_details=pdk, module_name='amp')
    amp.define_module_ports({'vin': 'input', 'vout': 'output', 'vss': 'inout'})
    amp.add(pdk.nmos1p8('mn1', d='vout', g='vin', s='vss', b='vss', w=4, l=0.18, m=1))
    return amp


def _routing_model():
    from silk.layout.routing_model import RoutingModel
    return RoutingModel(sheet_resistance=0.1, cap_area_per_um2=0.04, cap_fringe_per_um=0,
                        j_max=1e-3, min_width=0.14, max_width=10.0)


def _run_estimate(module, *, return_net):
    from silk.layout.estimator import estimate_layout
    return estimate_layout(module, _routing_model(), return_net=return_net)


# ---------------------------------------------------------------------------
# c_only mode
# ---------------------------------------------------------------------------

class TestInjectParasiticsCapOnly:

    def test_adds_shunt_capacitors(self, pdk, tmp_path):
        from silk.layout.parasitics import inject_parasitics
        amp = _make_amp(pdk, tmp_path)
        est = _run_estimate(amp, return_net='vss')
        with pytest.raises(ValueError, match="cannot be verified from the module's loaded PDK"):
            inject_parasitics(amp, est)
        inject_parasitics(amp, est, mode='c_only', routing_model=_routing_model())
        par_caps = [k for k in amp.passives_dict if k.startswith('__par_C_')]
        assert len(par_caps) > 0

    def test_capacitor_for_each_net(self, pdk, tmp_path):
        from silk.layout.parasitics import inject_parasitics
        amp = _make_amp(pdk, tmp_path)
        est = _run_estimate(amp, return_net='vss')
        inject_parasitics(amp, est, mode='c_only', routing_model=_routing_model())
        assert set(amp.passives_dict) == {
            f'__par_C_{name}' for name in est.nets if name != 'vss'
        }

    def test_capacitor_value_matches_estimate(self, pdk, tmp_path):
        from silk.layout.parasitics import inject_parasitics
        amp = _make_amp(pdk, tmp_path)
        est = _run_estimate(amp, return_net='vss')
        inject_parasitics(amp, est, mode='c_only', routing_model=_routing_model())
        for net_name in est.nets.keys() - {'vss'}:
            nl = est.nets[net_name]
            cap = amp.passives_dict[f'__par_C_{net_name}']
            # capacitance stored in F = c (fF) * 1e-15
            assert cap.value == pytest.approx(nl.c * 1e-15)

    def test_no_midpoint_nets_created(self, pdk, tmp_path):
        from silk.layout.parasitics import inject_parasitics
        amp = _make_amp(pdk, tmp_path)
        est = _run_estimate(amp, return_net='vss')
        inject_parasitics(amp, est, mode='c_only', routing_model=_routing_model())
        par_nets = [k for k in amp.net_dict if k.startswith('__par_')]
        assert len(par_nets) == 0

    def test_no_resistors_created(self, pdk, tmp_path):
        from silk.layout.parasitics import inject_parasitics
        amp = _make_amp(pdk, tmp_path)
        est = _run_estimate(amp, return_net='vss')
        inject_parasitics(amp, est, mode='c_only', routing_model=_routing_model())
        par_rs = [k for k in amp.passives_dict if k.startswith('__par_R_')]
        assert len(par_rs) == 0


# ---------------------------------------------------------------------------
# Idempotency / re-injection
# ---------------------------------------------------------------------------

class TestInjectParasiticsIdempotent:

    def test_reinject_replaces_not_duplicates(self, pdk, tmp_path):
        """Calling inject_parasitics twice should not duplicate passives."""
        from silk.layout.parasitics import inject_parasitics
        amp = _make_amp(pdk, tmp_path)
        est = _run_estimate(amp, return_net='vss')
        inject_parasitics(amp, est, mode='c_only', routing_model=_routing_model())
        count_after_first = len(amp.passives_dict)
        inject_parasitics(amp, est, mode='c_only', routing_model=_routing_model())
        assert len(amp.passives_dict) == count_after_first

    def test_invalid_mode_raises(self, pdk, tmp_path):
        from silk.layout.parasitics import inject_parasitics
        amp = _make_amp(pdk, tmp_path)
        est = _run_estimate(amp, return_net='vss')
        with pytest.raises(ValueError, match='mode'):
            inject_parasitics(amp, est, mode='invalid', routing_model=_routing_model())


@pytest.mark.parametrize('load_count', [1, 2], ids=['two-pins', 'three-pins'])
@pytest.mark.parametrize('mode', [None, 'c_only'], ids=['default', 'c-only'])
def test_injection_preserves_original_terminals(pdk, tmp_path, load_count, mode):
    """Pin the loading contract through public bindings and emitted SPICE.

    The PDK fixture loads only the packaged catalog and a stub library path;
    ideal resistors and netlist emission need no simulator or real models.
    """
    from silk.circuit.modules import Module
    from silk.elements import elements
    from silk.layout import LayoutEstimate, NetLayout, inject_parasitics

    ckt = Module('PDK_skywater130', str(tmp_path), 'loading.cir',
                 pdk_details=pdk, module_name='loading')
    ckt.define_module_ports({'vin': 'input', 'vss': 'inout'})
    connections = {'driver': ('vin', 'out')}
    connections.update({f'load_{i}': ('out', 'vss') for i in range(load_count)})
    for name, (pos, neg) in connections.items():
        ckt.add(elements.resistor(name, p=pos, n=neg, value=1e3))

    original_nets = set(ckt.net_dict)
    original_bindings = {
        (net.name, pin.instance, pin.port, pin.net)
        for net in ckt.net_dict.values() for pin in net.pins
    }
    assert len(ckt.net_dict['out'].pins) == load_count + 1
    original_lines = {
        line.split()[0]: line for line in ckt.generate_netlist().splitlines()
        if line.startswith('R')
    }
    assert set(original_lines) == {f'R{name}' for name in connections}

    net_estimate = NetLayout(length=12.0, width=0.5, r=37.0, c=24.0, c_area=24.0, c_fringe=0,
                             equivalence_class=None)
    estimate = LayoutEstimate(
        computation_mode='statistical', routing_model_id='supplied',
        timestamp=0.0, nets={'out': net_estimate}, devices={},
        bounding_box=(10.0, 10.0), equivalence_classes={}, warnings=(),
        return_net='0', capacitance_basis='area_plus_fringe',
    )
    model = _routing_model()
    estimate = _with_test_identity(ckt, estimate, model)
    if mode is None:
        inject_parasitics(ckt, estimate, routing_model=model)
    else:
        inject_parasitics(ckt, estimate, mode=mode, routing_model=model)

    assert {
        name: (ckt.elem_dict[name]['device'].nets['p'], ckt.elem_dict[name]['device'].nets['n'])
        for name in connections
    } == connections
    assert {
        (net.name, pin.instance, pin.port, pin.net)
        for net in ckt.net_dict.values() for pin in net.pins
        if pin.instance in connections
    } == original_bindings

    lines = ckt.generate_netlist().splitlines()
    emitted = {line.split()[0]: line for line in lines if line.strip()}
    assert {name: emitted[name] for name in original_lines} == original_lines
    injected = {
        name: passive for name, passive in ckt.passives_dict.items()
        if name not in connections
    }
    total_c = sum(p.value for p in injected.values()
                  if isinstance(p, elements.capacitor))
    # Zero absolute tolerance matters at fF scale: zero must never pass.
    assert total_c == pytest.approx(24e-15, rel=1e-12, abs=0)

    mid = '__par_out_mid'
    assert set(injected) == {'__par_C_out'}
    assert set(ckt.net_dict) == original_nets | {'0'}
    assert not any(isinstance(p, elements.resistor) for p in injected.values())
    assert not any(mid in line.split() for line in lines)
    assert emitted['C__par_C_out'].split()[1:3] == ['out', '0']
    cap = injected['__par_C_out']
    assert (cap.nets['p'], cap.nets['n']) == ('out', '0')


def _with_test_identity(module, estimate, model):
    """Attach current identities to a numerical fixture with prescribed R/C."""
    from dataclasses import replace

    from silk.layout.estimator import _routing_file_records
    from silk.layout.parasitics import _authored_structure_identity

    scheme, fingerprint = _authored_structure_identity(module)
    return replace(estimate, structure_scheme=scheme, structure_hash=fingerprint,
                   routing_model_id=model.id, routing_files=_routing_file_records((model,)))


def _estimate_for(module, *nets, return_net):
    from silk.layout import LayoutEstimate, NetLayout
    estimate = LayoutEstimate(
        computation_mode='statistical', routing_model_id='test', timestamp=0,
        nets={n: NetLayout(length=1, width=1, r=1, c=1e6, c_area=1e6, c_fringe=0,
                           equivalence_class=None) for n in nets},
        devices={}, bounding_box=(1, 1), equivalence_classes={}, warnings=(),
        return_net=return_net, capacitance_basis='area_plus_fringe',
    )

    return _with_test_identity(module, estimate, _routing_model())


def _snapshot(module):
    return (dict(module.passives_dict), dict(module.net_dict),
            {n: list(net.pins) for n, net in module.net_dict.items()},
            dict(module._element_mgr._pin_to_net))


@pytest.mark.parametrize('return_net', ['0', 'vss', 'vin'])
def test_return_net_and_self_branch(pdk, tmp_path, return_net):
    from silk.layout import inject_parasitics
    from silk.elements import elements
    amp = _make_amp(pdk, tmp_path)
    amp.add_net('0')
    estimate = _estimate_for(amp, 'vout', return_net, return_net=return_net)
    inject_parasitics(amp, estimate, return_net=return_net, routing_model=_routing_model())
    caps = [p for p in amp.passives_dict.values() if isinstance(p, elements.capacitor)]
    assert len(caps) == 1
    assert all(p.nets['n'] == return_net and p.nets['p'] != return_net for p in caps)
    assert f'__par_{return_net}_mid' not in amp.net_dict
    assert f'__par_R_{return_net}' not in amp.passives_dict
    assert 'gnd' not in amp.net_dict


@pytest.mark.parametrize('bad', ['mode', 'return', 'estimate'])
def test_invalid_injection_preserves_everything(pdk, tmp_path, bad):
    from silk.layout import inject_parasitics
    from silk.exceptions import UndeclaredNetError
    amp = _make_amp(pdk, tmp_path)
    estimate = _estimate_for(amp, 'vout', return_net='0')
    inject_parasitics(amp, estimate, routing_model=_routing_model())
    before = _snapshot(amp)
    kwargs = {'mode': 'invalid'} if bad == 'mode' else {}
    if bad == 'return':
        kwargs['return_net'] = 'missing'
    if bad == 'estimate':
        estimate = _estimate_for(amp, 'vout', 'missing', return_net='0')
    with pytest.raises(ValueError if bad == 'mode' else UndeclaredNetError):
        inject_parasitics(amp, estimate, routing_model=_routing_model(), **kwargs)
    assert _snapshot(amp) == before


def test_return_is_keyword_only(pdk, tmp_path):
    from silk.layout import inject_parasitics
    amp = _make_amp(pdk, tmp_path)
    with pytest.raises(TypeError):
        inject_parasitics(amp, _estimate_for(amp, 'vout', return_net='0'), 'c_only', 'vss')


@pytest.mark.parametrize('legacy_names', [False, True])
def test_reinjection_matches_fresh_including_pins(pdk, tmp_path, legacy_names):
    from silk.layout import inject_parasitics
    amp = _make_amp(pdk, tmp_path / 'repeat')
    fresh = _make_amp(pdk, tmp_path / 'fresh')
    estimate = _estimate_for(amp, 'vout', return_net='0')
    inject_parasitics(amp, estimate, routing_model=_routing_model())
    if legacy_names:
        amp._parasitic_ownership = tuple(set(entries) for entries in amp._parasitic_ownership)
    assert '0' in amp.net_dict
    inject_parasitics(amp, _estimate_for(amp, 'vout', return_net='vss'), routing_model=_routing_model())
    inject_parasitics(fresh, _estimate_for(fresh, 'vout', return_net='vss'), routing_model=_routing_model())
    assert '0' not in amp.net_dict
    assert amp.generate_netlist() == fresh.generate_netlist()
    assert set(amp.net_dict) == set(fresh.net_dict)
    assert {n: net.pins for n, net in amp.net_dict.items()} == {
        n: net.pins for n, net in fresh.net_dict.items()}
    assert amp._element_mgr._pin_to_net == fresh._element_mgr._pin_to_net


def test_reinjection_cleans_up_legacy_rc_loading(pdk, tmp_path):
    from silk.elements import elements
    from silk.layout import inject_parasitics

    amp = _make_amp(pdk, tmp_path / 'legacy')
    fresh = _make_amp(pdk, tmp_path / 'fresh')
    midpoint = '__par_vout_mid'
    amp.add_net(midpoint)
    amp.add_net('0')
    legacy_passives = (
        elements.resistor('__par_R_vout', p='vout', n=midpoint, value=1),
        elements.capacitor('__par_C1_vout', p='vout', n='0', value=5e-10),
        elements.capacitor('__par_C2_vout', p=midpoint, n='0', value=5e-10),
    )
    for passive in legacy_passives:
        amp.add_passive(passive)
    amp._parasitic_ownership = ({p.name for p in legacy_passives}, {midpoint, '0'})

    inject_parasitics(amp, _estimate_for(amp, 'vout', return_net='vss'), routing_model=_routing_model())
    inject_parasitics(fresh, _estimate_for(fresh, 'vout', return_net='vss'), routing_model=_routing_model())
    assert set(amp.passives_dict) == {'__par_C_vout'}
    assert amp.generate_netlist() == fresh.generate_netlist()
    assert {name: net.pins for name, net in amp.net_dict.items()} == {
        name: net.pins for name, net in fresh.net_dict.items()}
    assert amp._element_mgr._pin_to_net == fresh._element_mgr._pin_to_net


def test_unrecorded_objects_survive(pdk, tmp_path):
    from silk.layout import inject_parasitics
    from silk.elements.passives import Capacitor
    amp = _make_amp(pdk, tmp_path)
    for net in ('gnd', '0', '__par_user_mid'):
        amp.add_net(net)
    user_cap = Capacitor('__par_user', pos='vin', neg='gnd', capacitance=1e-12)
    amp.add_passive(user_cap)
    estimate = _estimate_for(amp, 'vout', return_net='0')
    inject_parasitics(amp, estimate, routing_model=_routing_model())
    inject_parasitics(amp, _estimate_for(amp, 'vout', return_net='vss'), routing_model=_routing_model())
    assert {'gnd', '0', '__par_user_mid'} <= set(amp.net_dict)
    assert amp.passives_dict['__par_user'] is user_cap


def test_explicit_global_return_works_with_strict_nets(pdk, tmp_path):
    from silk.layout import inject_parasitics
    amp = _make_amp(pdk, tmp_path)
    amp.strict_nets = True
    inject_parasitics(amp, _estimate_for(amp, 'vout', return_net='0'), routing_model=_routing_model())
    assert '0' in amp.net_dict


@pytest.mark.parametrize('when', [
    'before',
    'instance',
])
def test_return_port_follows_parent_binding(pdk, tmp_path, when):
    from silk.circuit.modules import Module
    from silk.elements import elements
    from silk.layout import inject_parasitics
    child = Module('sky130', str(tmp_path), 'child.cir',
                   pdk_details=pdk, module_name='blk')
    child.define_module_ports({'inp': 'input', 'out': 'output', 'vss': 'inout'})
    child.add(elements.resistor('r', p='inp', n='out', value=1000))
    parent = Module('sky130', str(tmp_path), 'parent.cir',
                    pdk_details=pdk, module_name='parent')
    parent.define_module_ports({})
    estimate = _estimate_for(child, 'out', return_net='vss')
    if when == 'before':
        inject_parasitics(child, estimate, return_net='vss', routing_model=_routing_model())
    parent.add_element(child, 'dut', inp='vin', out='vout', vss='vneg')
    if when == 'instance':
        placed = next(parent.iter_instances()).module
        assert placed is child
        inject_parasitics(placed, estimate, return_net='vss', routing_model=_routing_model())
        assert child.passives_dict
    deck = parent.generate_netlist()
    assert 'xdut vin vout vneg blk' in deck
    caps = [line.split() for line in deck.splitlines() if line.startswith('C__par_')]
    assert len(caps) == 1
    assert all(tokens[2] == 'vss' for tokens in caps)


@pytest.mark.parametrize('strict', [False, True])
def test_injection_inside_module_context(pdk, tmp_path, strict):
    from silk.layout import inject_parasitics
    amp = _make_amp(pdk, tmp_path)
    amp.strict_nets = strict
    estimate = _estimate_for(amp, 'vout', return_net='0')
    with amp:
        inject_parasitics(amp, estimate, routing_model=_routing_model())
        inject_parasitics(amp, estimate, routing_model=_routing_model())
    inject_parasitics(amp, _estimate_for(amp, 'vout', return_net='vss'), 'c_only', routing_model=_routing_model())
    assert '0' not in amp.net_dict
    assert '__par_vout_mid' not in amp.net_dict
    assert set(amp.passives_dict) == {'__par_C_vout'}


def test_injection_does_not_touch_active_outer_module(pdk, tmp_path):
    from silk.layout import inject_parasitics
    from silk.circuit._module_base import _active_module
    outer = _make_amp(pdk, tmp_path / 'outer')
    target = _make_amp(pdk, tmp_path / 'target')
    before = _snapshot(outer)
    with outer:
        with outer:
            inject_parasitics(target, _estimate_for(target, 'vout', return_net='0'), routing_model=_routing_model())
            assert _active_module() is outer
    assert _snapshot(outer) == before
    assert target.passives_dict


@pytest.mark.parametrize('collision', ['case', 'cross_registry'])
def test_name_preflight_preserves_previous_injection(pdk, tmp_path, collision):
    from silk.elements import elements
    from silk.elements.passives import Capacitor
    from silk.exceptions import DuplicateNameError
    from silk.layout.parasitics import inject_parasitics
    amp = _make_amp(pdk, tmp_path)
    inject_parasitics(amp, _estimate_for(amp, 'vin', return_net='0'), routing_model=_routing_model())
    estimate = _estimate_for(amp, 'vin', 'vout', return_net='0')
    name = '__par_C_vout'
    if collision == 'case':
        amp.add_passive(Capacitor(name.upper(), 'vout', '0', 1e-12))
    else:
        amp.add(elements.capacitor(name, p='vout', n='0', value=1e-12))
    before = dict(amp.passives_dict)
    ownership = amp._parasitic_ownership
    pins = {n: tuple(net.pins) for n, net in amp.net_dict.items()}
    reverse = dict(amp._element_mgr._pin_to_net)
    with pytest.raises(DuplicateNameError):
        inject_parasitics(amp, estimate, routing_model=_routing_model())
    assert amp.passives_dict == before
    assert amp._parasitic_ownership == ownership
    assert amp._element_mgr._pin_to_net == reverse
    assert {n: tuple(net.pins) for n, net in amp.net_dict.items()} == pins
    assert all(amp.passives_dict[n] is p for n, p in before.items())


def test_reinjection_replaces_index_entries(pdk, tmp_path):
    from silk.layout.parasitics import inject_parasitics
    amp = _make_amp(pdk, tmp_path)
    estimate = _run_estimate(amp, return_net='vss')
    inject_parasitics(amp, estimate, routing_model=_routing_model())
    old = dict(amp.passives_dict)
    inject_parasitics(amp, estimate, mode='c_only', routing_model=_routing_model())
    for registry, slot, obj in amp._element_mgr._instance_names.values():
        if registry == 'passives_dict':
            assert amp.passives_dict[slot] is obj
            assert obj is not old.get(slot)


def test_batch_preflight_is_atomic(pdk, tmp_path):
    from dataclasses import replace
    from silk.exceptions import DuplicateNameError
    from silk.layout.parasitics import inject_parasitics
    amp = _make_amp(pdk, tmp_path)
    estimate = _run_estimate(amp, return_net='vss')
    inject_parasitics(amp, estimate, routing_model=_routing_model())
    before = dict(amp.passives_dict)
    index = dict(amp._element_mgr._instance_names)
    pins = {n: tuple(net.pins) for n, net in amp.net_dict.items()}
    ownership = amp._parasitic_ownership
    nl = estimate.nets['vout']
    duplicate = replace(estimate, nets={'vout': nl, 'VOUT': nl})
    with pytest.raises(DuplicateNameError):
        inject_parasitics(amp, duplicate, mode='c_only', routing_model=_routing_model())
    assert amp.passives_dict == before
    assert amp._element_mgr._instance_names == index
    assert amp._parasitic_ownership == ownership
    assert {n: tuple(net.pins) for n, net in amp.net_dict.items()} == pins


def _indexed_module(tmp_path):
    from silk import Module
    from silk.elements import elements
    module = Module(None, str(tmp_path), 'indexed.cir', None, module_name='indexed')
    module.define_module_ports(dict.fromkeys(
        ('data', 'data[3]', 'data[03]', 'data_3', 'data_mid[3]')))
    for i, name in enumerate(module.pin_list):
        module.add(elements.resistor(f'load_{i}', p=name, n='0', value=1000))
    return module


def test_indexed_injection_reinjection_and_cleanup(tmp_path):
    from silk.layout import inject_parasitics
    module = _indexed_module(tmp_path / 'repeat')
    fresh = _indexed_module(tmp_path / 'fresh')
    original = set(module.net_dict)
    estimate = _estimate_for(module, *module.pin_list, return_net='0')
    inject_parasitics(module, estimate, routing_model=_routing_model())
    assert set(module.net_dict) == original
    assert module.passives_dict['__par_C_data[3]'].nets == {'p': 'data[3]', 'n': '0'}
    assert any(line.startswith('C__par_C_data<3> data[3] 0 ')
               for line in module.generate_netlist().splitlines())
    old = dict(module.passives_dict)
    inject_parasitics(module, estimate, routing_model=_routing_model())
    inject_parasitics(fresh, estimate, routing_model=_routing_model())
    assert module.generate_netlist() == fresh.generate_netlist()
    assert {n: net.pins for n, net in module.net_dict.items()} == {
        n: net.pins for n, net in fresh.net_dict.items()}
    assert all(module.passives_dict[n] is not obj for n, obj in old.items())
    inject_parasitics(module, _estimate_for(module, 'data', return_net='0'), routing_model=_routing_model())
    assert set(module.net_dict) == original
    assert set(module.passives_dict) == {'__par_C_data'}
    assert all(not pin.instance.startswith('__par_') for pin in module.net_dict['data[3]'].pins)


def test_indexed_collision_preserves_previous_injection(tmp_path):
    from silk.layout import inject_parasitics
    from silk.elements import elements
    from silk.exceptions import DuplicateNameError
    module = _indexed_module(tmp_path)
    inject_parasitics(module, _estimate_for(module, 'data', return_net='0'), routing_model=_routing_model())
    module.add(elements.capacitor('__par_C_data[3]', p='data[3]', n='0', value=1e-12))
    before = _snapshot(module)
    index = dict(module._element_mgr._instance_names)
    ownership = module._parasitic_ownership
    with pytest.raises(DuplicateNameError):
        inject_parasitics(module, _estimate_for(module, 'data', 'data[3]', return_net='0'), routing_model=_routing_model())
    assert _snapshot(module) == before
    assert module._element_mgr._instance_names == index
    assert module._parasitic_ownership == ownership


def test_indexed_invalid_later_branch_is_atomic(tmp_path):
    from dataclasses import replace
    from silk.layout import inject_parasitics
    module = _indexed_module(tmp_path)
    estimate = _estimate_for(module, 'data[3]', return_net='0')
    inject_parasitics(module, estimate, routing_model=_routing_model())
    before = _snapshot(module)
    index = dict(module._element_mgr._instance_names)
    ownership = module._parasitic_ownership
    layout = estimate.nets['data[3]']
    bad = replace(estimate, nets={'data': layout, 'data[3]': replace(layout, c_area=None)})
    with pytest.raises(ValueError, match='capacitance'):
        inject_parasitics(module, bad, routing_model=_routing_model())
    assert _snapshot(module) == before
    assert module._element_mgr._instance_names == index
    assert module._parasitic_ownership == ownership


def test_injection_and_reinjection_emit_no_deprecation_warning(pdk, tmp_path):
    import warnings
    from silk.layout import inject_parasitics

    amp = _make_amp(pdk, tmp_path)
    estimate = _run_estimate(amp, return_net='vss')
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        inject_parasitics(amp, estimate, routing_model=_routing_model())
        deck = amp.generate_netlist()
        inject_parasitics(amp, estimate, routing_model=_routing_model())
        assert amp.generate_netlist() == deck

    # Compare the complete deck with the former constructors, including order
    # and formatting, while suppressing only this explicit compatibility oracle.
    from silk.elements import elements
    from silk.elements.passives import Capacitor, Resistor
    legacy = _make_amp(pdk, tmp_path / 'legacy')
    for name in amp.net_dict:
        if name not in legacy.net_dict:
            legacy.add_net(name)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        for passive in amp.passives_dict.values():
            constructor = Capacitor if isinstance(passive, elements.capacitor) else Resistor
            legacy.add_passive(constructor(passive.name, passive.nets['p'],
                                           passive.nets['n'], passive.value))
    assert legacy.generate_netlist() == deck


def test_explicit_zero_fringe_estimate_and_injected_deck_are_stable(tmp_path):
    import hashlib

    from silk import load_pdk
    from silk.layout.estimator import estimate_layout
    from silk.layout.parasitics import inject_parasitics
    from silk.layout.routing_model import RoutingModel

    pdk = load_pdk('sky130', pdk_root=str(tmp_path))
    amp = _make_amp(pdk, tmp_path)
    metal = RoutingModel(sheet_resistance=0.125, cap_area_per_um2=0.04,
                         cap_fringe_per_um=0, j_max=0.78e-3, min_width=0.14, max_width=10)
    estimate = estimate_layout(amp, metal, return_net='0', packing_factor=2.5)
    assert {name: net.c for name, net in estimate.nets.items()} == pytest.approx(
        dict.fromkeys(('vout', 'vin', 'vss'), 0.010518463766159012))
    inject_parasitics(amp, estimate, routing_model=metal)
    assert hashlib.sha256(amp.generate_netlist().encode()).hexdigest() == (
        'aa6f65c2f997e65e008c6a18c3ebc60b45ced2c88019f2ffb679429498dbdc65')

@pytest.mark.parametrize('reference', ['VSS', '0'])
def test_sourced_injection_uses_recorded_reference(pdk, tmp_path, reference):
    from dataclasses import replace

    from silk.exceptions import UndeclaredNetError
    from silk.layout import RoutingModel, capture_layout, estimate_layout, inject_parasitics

    amp = _make_amp(pdk, tmp_path)
    model = RoutingModel.from_pdk('sky130')
    before = _snapshot(amp)
    with pytest.raises(ValueError, match="Net 'vss' connects"):
        estimate_layout(amp, model)
    with pytest.raises(UndeclaredNetError):
        estimate_layout(amp, model, return_net='undeclared')
    assert _snapshot(amp) == before
    assert amp.bounding_box is None

    estimate = estimate_layout(amp, model, return_net=reference)
    for _ in range(2):
        inject_parasitics(amp, estimate, mode='c_only', routing_model=model)
    cap = amp.passives_dict['__par_C_vout']
    assert cap.nets['n'] == reference.lower()
    assert cap.value == pytest.approx(estimate.nets['vout'].c_farads, abs=0)
    assert ('__par_C_vss' in amp.passives_dict) == (reference == '0')

    before = _snapshot(amp)
    with pytest.raises(ValueError, match='wire endpoints'):
        inject_parasitics(amp, estimate, mode='rc', routing_model=model)
    with pytest.raises(ValueError, match='recorded reference'):
        inject_parasitics(amp, estimate, 'c_only', return_net='vin')
    with pytest.raises(ValueError, match='no complete wire-capacitance basis'):
        inject_parasitics(amp, replace(estimate, computation_mode='captured'), 'c_only')
    with pytest.raises(ValueError, match='no complete wire-capacitance basis'):
        incomplete = replace(capture_layout(amp), capacitance_basis=estimate.capacitance_basis)
        inject_parasitics(amp, incomplete, 'c_only')
    with pytest.raises(ValueError, match='no complete wire-capacitance basis'):
        inject_parasitics(amp, replace(estimate, capacitance_basis=None), 'c_only')
    invalid_nets = dict(estimate.nets)
    invalid_nets['vout'] = replace(estimate.nets['vout'], c_fringe=float('nan'))
    with pytest.raises(ValueError, match='no complete wire-capacitance basis'):
        inject_parasitics(amp, replace(estimate, nets=invalid_nets), 'c_only')
    assert _snapshot(amp) == before


def test_capture_cannot_be_injected(pdk, tmp_path):
    from silk.layout import capture_layout, inject_parasitics

    amp = _make_amp(pdk, tmp_path)
    estimate = _run_estimate(amp, return_net='vss')
    capture = capture_layout(amp)
    assert capture.capacitance_basis is None
    assert capture.return_net is None
    assert capture.nets['vout'].c == estimate.nets['vout'].c
    before = _snapshot(amp)
    with pytest.raises(ValueError, match="no complete wire-capacitance basis"):
        inject_parasitics(amp, capture)
    with pytest.raises(ValueError, match='no complete wire-capacitance basis'):
        inject_parasitics(amp, capture, historical_replay=True)
    assert _snapshot(amp) == before


def test_sourced_child_return_binds_in_both_placements(pdk, tmp_path):
    from silk.circuit.modules import Module
    from silk.elements import elements
    from silk.layout import RoutingModel, estimate_layout, inject_parasitics

    child = Module('sky130', str(tmp_path), 'child.cir',
                   pdk_details=pdk, module_name='blk')
    child.define_module_ports({'out': 'output', 'VSS': 'inout'})
    child.add(elements.resistor('r', p='out', n='VSS', value=1000))
    parent = Module('sky130', str(tmp_path), 'parent.cir',
                    pdk_details=pdk, module_name='parent')
    parent.define_module_ports({})
    parent.add_module(child, 'first', out='out1', VSS='ref1')
    parent.add_module(child, 'second', out='out2', VSS='ref2')

    metal = RoutingModel.from_pdk('sky130')
    with pytest.raises(ValueError, match='No unique body-connected reference net was found'):
        estimate_layout(child, metal)
    estimate = estimate_layout(child, metal, return_net='vss')
    inject_parasitics(child, estimate, 'c_only', return_net='VSS', routing_model=metal)
    deck = parent.generate_netlist()
    assert 'xfirst out1 ref1 blk' in deck
    assert 'xsecond out2 ref2 blk' in deck
    assert [line.split()[1:3] for line in deck.splitlines()
            if line.startswith('C__par_')] == [['out', 'VSS']]


def test_capacitance_only_default_and_rc_refusal(pdk, tmp_path):
    from silk.layout import inject_parasitics

    amp = _make_amp(pdk, tmp_path)
    estimate = _run_estimate(amp, return_net='vss')
    assert estimate.capacitance_basis == 'area_plus_fringe'
    inject_parasitics(amp, estimate, routing_model=_routing_model())
    assert set(amp.passives_dict) == {
        f'__par_C_{net}' for net in estimate.nets if net != 'vss'
    }
    original = amp.generate_netlist()
    with pytest.raises(ValueError) as caught:
        inject_parasitics(amp, estimate, mode='rc', routing_model=_routing_model())
    assert str(caught.value) == (
        "inject_parasitics: mode='rc' needs wire endpoints from a placement-based "
        "estimate; zero-order estimates provide capacitance only. Use mode='c_only'."
    )
    assert amp.generate_netlist() == original


def test_reinjection_preserves_a_return_net_used_by_retained_wiring(pdk, tmp_path):
    from silk.elements import elements
    from silk.layout import inject_parasitics

    amp = _make_amp(pdk, tmp_path)
    estimate = _estimate_for(amp, 'vout', return_net='0')
    inject_parasitics(amp, estimate, routing_model=_routing_model())
    ground = amp.net_dict['0']
    retained = elements.capacitor('user_cap', p='vin', n='0', value=1e-12)
    amp.add_passive(retained)
    pins = [pin for pin in ground.pins if pin.instance == retained.name]

    inject_parasitics(amp, _estimate_for(amp, 'vout', return_net='vss'), routing_model=_routing_model())
    assert amp.net_dict['0'] is ground
    assert ground.pins == pins
    assert amp._element_mgr._pin_to_net[(retained.name, 'neg')] == '0'
    assert amp.passives_dict[retained.name] is retained
    assert '0' not in amp._parasitic_ownership[1]


def test_reinjection_preserves_a_redeclared_return_net(pdk, tmp_path):
    from silk.layout import inject_parasitics

    amp = _make_amp(pdk, tmp_path)
    estimate = _estimate_for(amp, 'vout', return_net='0')
    inject_parasitics(amp, estimate, routing_model=_routing_model())
    amp.remove_net('0')
    declared = amp.add_net('0')

    inject_parasitics(amp, _estimate_for(amp, 'vout', return_net='vss'), routing_model=_routing_model())
    assert amp.net_dict['0'] is declared


@pytest.mark.parametrize('fixed', [False, True])
@pytest.mark.parametrize('ownership', ['live', 'copy', 'deepcopy', 'pickle', 'legacy'])
def test_estimate_inject_cycles_preserve_design(pdk, tmp_path, fixed, ownership):
    import copy
    import pickle
    from dataclasses import replace

    from silk.circuit.circuit_elements import PortRole
    from silk.layout import estimate_layout, inject_parasitics, set_footprint

    amp = _make_amp(pdk, tmp_path)
    amp.add(pdk.nmos1p8('mn2', d='dn', g='gn', s='vss', b='vss', w=4, l=0.18))
    amp.declare_match_pair('pair', 'mn1', 'mn2')
    amp.net_dict['dn'].classification = PortRole.CLOCK
    amp.net_dict['dn'].peak_current = 0.002
    if fixed:
        set_footprint(amp, (10, 10))
    initial = _run_estimate(amp, return_net='0')
    assert len(initial.equivalence_classes) == 2
    assert '0' not in initial.nets
    inject_parasitics(amp, initial, routing_model=_routing_model())
    if ownership == 'copy':
        amp = copy.copy(amp)
    elif ownership == 'deepcopy':
        amp = copy.deepcopy(amp)
    elif ownership == 'pickle':
        amp = pickle.loads(pickle.dumps(amp))
    elif ownership == 'legacy':
        amp._parasitic_ownership = tuple(map(set, amp._parasitic_ownership))
    for _ in range(2):
        before = _snapshot(amp)
        live_fanout = amp.net_dict['dn'].fanout
        assert '0' in amp.net_dict
        with pytest.raises(ValueError, match='no qualified current-sizing check'):
            estimate_layout(amp, _routing_model(), return_net='0', current_statistic='worst')
        assert _snapshot(amp) == before
        repeated = _run_estimate(amp, return_net='0')
        assert replace(repeated, timestamp=initial.timestamp) == initial
        assert _snapshot(amp) == before
        assert amp.net_dict['dn'].fanout == live_fanout
        assert amp.net_dict['dn'].classification == PortRole.CLOCK
        assert amp.net_dict['dn'].peak_current == 0.002
        inject_parasitics(amp, repeated, routing_model=_routing_model())


@pytest.mark.parametrize('width', [0, -0.0, -1, float('inf'), float('nan'), True, None])
def test_invalid_width_preserves_previous_injection(pdk, tmp_path, width):
    from dataclasses import replace

    from silk.layout import inject_parasitics

    amp = _make_amp(pdk, tmp_path)
    valid = _estimate_for(amp, 'vout', return_net='0')
    inject_parasitics(amp, valid, routing_model=_routing_model())
    before = _snapshot(amp)
    invalid = replace(valid, nets={'vout': replace(valid.nets['vout'], width=width)})
    with pytest.raises(ValueError, match='no complete wire-capacitance basis'):
        inject_parasitics(amp, invalid, routing_model=_routing_model())
    assert _snapshot(amp) == before


def test_positive_width_accepts_zero_rc(pdk, tmp_path):
    from dataclasses import replace

    from silk.layout import inject_parasitics

    amp = _make_amp(pdk, tmp_path)
    estimate = _estimate_for(amp, 'vout', return_net='0')
    zero_rc = replace(estimate.nets['vout'], r=0, c=0, c_area=0, c_fringe=0)
    inject_parasitics(amp, replace(estimate, nets={'vout': zero_rc}), routing_model=_routing_model())
    assert amp.passives_dict['__par_C_vout'].value == 0


def test_authored_connections_survive_ownership_filter(pdk, tmp_path):
    from silk.elements import elements
    from silk.layout import capture_layout, inject_parasitics

    amp = _make_amp(pdk, tmp_path)
    amp.add_passive(elements.capacitor('bias_load', p='vin', n='vout', value=1e-12))
    before = _run_estimate(amp, return_net='0')
    inject_parasitics(amp, before, routing_model=_routing_model())
    # Model a registry slot replaced by a user object with the same terminals.
    owner = amp.passives_dict['__par_C_vout']
    replacement = elements.capacitor(owner.name, p='vout', n='0', value=1e-12)
    amp.passives_dict[owner.name] = replacement
    amp.add_passive(elements.capacitor('user', p='vin', n='__par_authored', value=1e-12))
    after = _run_estimate(amp, return_net='0')
    assert after.nets['vout'].length > before.nets['vout'].length
    assert after.nets['vin'].length > before.nets['vin'].length
    assert {'0', '__par_authored'} <= after.nets.keys()
    assert capture_layout(amp).nets.keys() == after.nets.keys()
    assert amp.passives_dict[owner.name] is replacement
    assert before.structure_hash != after.structure_hash


def test_capture_excludes_only_injection_only_nets(pdk, tmp_path):
    from silk.layout import capture_layout, inject_parasitics

    amp = _make_amp(pdk, tmp_path)
    amp.add_net('ref')
    inject_parasitics(amp, _estimate_for(amp, 'vout', return_net='ref'), routing_model=_routing_model())
    # Model an older injection that created a local return net.
    amp._parasitic_ownership[1]['ref'] = amp.net_dict['ref']
    # Capture can encounter stale estimates written by an older estimator.
    amp.net_dict['ref'].estimated_length = 123
    assert 'ref' not in capture_layout(amp).nets
    assert 'ref' not in _run_estimate(amp, return_net='0').nets
    amp.define_module_ports({'ref': 'inout'})
    assert 'ref' in capture_layout(amp).nets
    assert 'ref' in _run_estimate(amp, return_net='ref').nets


def test_stale_design_does_not_retire_existing_injection(pdk, tmp_path):
    from silk.layout import RoutingModel, estimate_layout, inject_parasitics

    from silk.pdk import load_pdk

    pdk = load_pdk("sky130")
    amp = _make_amp(pdk, tmp_path)
    estimate = estimate_layout(amp, RoutingModel.from_pdk(pdk), return_net='0')
    inject_parasitics(amp, estimate)
    before = _snapshot(amp)
    amp.elem_dict['mn1']['device'].w = 5
    with pytest.raises(ValueError, match='circuit structure changed'):
        inject_parasitics(amp, estimate)
    assert _snapshot(amp) == before
    assert amp._parasitics_stamp['estimate_sha256'] == estimate.digest()


def test_file_backed_model_modified_after_loading_requires_explicit_model(pdk, tmp_path):
    from dataclasses import replace

    from silk.layout import RoutingModel, estimate_layout, inject_parasitics

    from silk.pdk import load_pdk

    pdk = load_pdk("sky130")
    amp = _make_amp(pdk, tmp_path)
    base = RoutingModel.from_pdk(pdk)
    modified = replace(base, cap_fringe_per_um=base.cap_fringe_per_um * 2)
    estimate = estimate_layout(amp, modified, return_net='vss')
    with pytest.raises(ValueError, match='routing model changed'):
        inject_parasitics(amp, estimate)
    inject_parasitics(amp, estimate, routing_model=modified)
    assert amp.passives_dict['__par_C_vout'].value == estimate.nets['vout'].c_farads


def test_old_estimate_requires_deliberate_historical_replay(pdk, tmp_path):
    from silk.layout import inject_parasitics

    from silk.pdk import load_pdk

    pdk = load_pdk("sky130")
    amp = _make_amp(pdk, tmp_path)
    from dataclasses import replace

    old = replace(_estimate_for(amp, 'vout', return_net='0'),
                  structure_scheme=None, structure_hash=None, routing_files=None)
    with pytest.raises(ValueError, match='historical_replay must be a bool'):
        inject_parasitics(amp, old, historical_replay=1)
    with pytest.raises(ValueError, match='no supported source-design identity'):
        inject_parasitics(amp, old)
    inject_parasitics(amp, old, historical_replay=True)
    assert amp._parasitics_stamp['routing_files'] is None
    assert amp._parasitics_stamp['historical_replay'] is True


def test_checked_injection_uses_captured_file_and_all_stack_selectors(tmp_path):
    from silk.layout import RoutingModel, estimate_layout, inject_parasitics
    from silk.pdk import load_pdk
    from silk.layout.routing_model import _read_routing_details
    from tests.layout.test_routing_model import _write_routing

    path = _write_routing(tmp_path / 'routing.yaml')
    pdk = load_pdk('sky130')
    pdk._routing_details = _read_routing_details(path)
    amp = _make_amp(pdk, tmp_path)
    wire = RoutingModel.from_pdk(pdk, 'second', reference_layer='first')
    unused = RoutingModel.from_pdk(pdk, 'first')
    stack = [wire, unused, unused]
    estimate = estimate_layout(amp, stack, return_net='vss')
    assert estimate.routing_model_id.split(';') == [wire.id, unused.id, unused.id]
    with pytest.raises(ValueError, match='routing model changed'):
        inject_parasitics(amp, estimate, routing_model=stack[::-1])
    inject_parasitics(amp, estimate)

    original = amp._parasitics_stamp
    path.write_bytes(path.read_bytes() + b'# private-source-revision\n')
    inject_parasitics(amp, estimate)
    assert amp._parasitics_stamp == original
    reloaded = load_pdk('sky130')
    reloaded._routing_details = _read_routing_details(path)
    amp.pdk_details = reloaded
    before = _snapshot(amp)
    with pytest.raises(ValueError, match=': routing file changed\\.') as error:
        inject_parasitics(amp, estimate)
    assert 'private-source-revision' not in str(error.value)
    assert _snapshot(amp) == before
    assert amp._parasitics_stamp == original


def test_outside_stack_models_are_checked_without_replaying_callback(tmp_path):
    from silk.layout import RoutingModel, estimate_layout, inject_parasitics
    from silk.pdk import load_pdk

    pdk = load_pdk('sky130')
    amp = _make_amp(pdk, tmp_path)
    first = RoutingModel.from_pdk(pdk, 'met1')
    second = RoutingModel.from_pdk(pdk, 'met2')
    outside = RoutingModel.from_pdk(pdk, 'met3')
    calls = []

    def escalate(peak, layers):
        calls.append((peak, layers))
        return outside

    estimate = estimate_layout(amp, [first, second], return_net='vss', escalation_rule=escalate)
    assert len(calls) == len(estimate.nets)
    assert estimate.routing_model_id.split(';') == [first.id, second.id, outside.id]
    inject_parasitics(amp, estimate)
    with pytest.raises(ValueError, match='routing model changed'):
        inject_parasitics(amp, estimate, routing_model=[first, second])
    inject_parasitics(amp, estimate, routing_model=[first, second, outside])
    assert len(calls) == len(estimate.nets)


def test_authored_identity_tracks_repeated_child_wiring_and_values(tmp_path):
    from copy import deepcopy

    from silk import Module, load_pdk
    from silk.elements import elements
    from silk.layout import RoutingModel, estimate_layout, inject_parasitics
    from silk.sources import VoltageSource

    pdk = load_pdk('sky130')
    model = RoutingModel.from_pdk(pdk)

    def build():
        child = _make_amp(pdk, tmp_path)
        child.variants = True
        root = Module('sky130', str(tmp_path), 'root.cir', pdk_details=pdk)
        root.add_module(child, 'first', vin='in', vout='out1', vss='vss')
        root.add_module(child, 'second', vin='in', vout='out2', vss='vss')
        resist = elements.resistor('load', p='out1', n='0', value=1000)
        root.add_passive(resist)
        source = VoltageSource('src', positive='in', negative='0', dc=1)
        root.add_source(source)
        return root, child, resist, source

    root, child, _, _ = build()
    estimate = estimate_layout(root, model, return_net='0')
    stamps = [(entry['device'], entry.get('module_name'), entry.get('structural_name'))
              for entry in root.elem_dict.values()]
    inject_parasitics(child, estimate_layout(child, model, return_net='0'))
    copied = deepcopy(root)
    rebuilt, _, resist, source = build()
    for equivalent in (root, copied, rebuilt):
        inject_parasitics(equivalent, estimate)
        assert equivalent.passives_dict['__par_C_out1'].value == estimate.nets['out1'].c_farads
    assert [(entry['device'], entry.get('module_name'), entry.get('structural_name'))
            for entry in root.elem_dict.values()] == stamps

    resist.value = 2000
    with pytest.raises(ValueError, match='circuit structure changed'):
        inject_parasitics(rebuilt, estimate)
    resist.value = 1000
    source.dc = 2
    with pytest.raises(ValueError, match='circuit structure changed'):
        inject_parasitics(rebuilt, estimate)
    source.dc = 1
    rebuilt.connect_module('second', vout='out1')
    with pytest.raises(ValueError, match='circuit structure changed'):
        inject_parasitics(rebuilt, estimate)


def test_registration_failure_restores_previous_injection(pdk, tmp_path, monkeypatch):
    from silk.layout import inject_parasitics

    amp = _make_amp(pdk, tmp_path)
    model = _routing_model()
    first = _estimate_for(amp, 'vin', return_net='vss')
    inject_parasitics(amp, first, routing_model=model)
    before = _snapshot(amp)
    stamp = amp._parasitics_stamp
    owned = amp._parasitic_ownership
    register = amp.add_passive

    def fail_second(passive):
        if passive.name == '__par_C_vout':
            raise RuntimeError('registration failed')
        register(passive)

    monkeypatch.setattr(amp, 'add_passive', fail_second)
    second = _estimate_for(amp, 'vin', 'vout', return_net='0')
    with pytest.raises(RuntimeError, match='registration failed'):
        inject_parasitics(amp, second, routing_model=model)
    assert _snapshot(amp) == before
    assert amp._parasitics_stamp is stamp
    assert amp._parasitic_ownership is owned


def test_uncopyable_source_does_not_gain_detached_wiring_holder(pdk, tmp_path):
    from threading import Lock

    from silk.layout import inject_parasitics
    from silk.sources import VoltageSource

    amp = _make_amp(pdk, tmp_path)
    source = VoltageSource('vs', positive='vin', negative='vss', dc=1)
    amp.add_source(source)
    estimate = _run_estimate(amp, return_net='vss')
    source.attachment = Lock()
    before = _snapshot(amp)
    holders = list(source._wiring_holders)
    with pytest.raises(CircuitError, match='independently copyable|Cannot fingerprint'):
        inject_parasitics(amp, estimate, routing_model=_routing_model())
    assert _snapshot(amp) == before
    assert list(source._wiring_holders) == holders


def test_injection_accepts_numpy_routing_scalars(pdk, tmp_path):
    from dataclasses import replace

    import numpy as np

    from silk.layout import estimate_layout, inject_parasitics

    amp = _make_amp(pdk, tmp_path)
    model = replace(_routing_model(), min_width=np.float32(0.14),
                    cap_area_per_um2=np.float32(0.04))
    estimate = estimate_layout(amp, model, return_net='vss')
    inject_parasitics(amp, estimate, routing_model=model)

    layout = estimate.nets['vout']
    assert isinstance(layout.width, np.float32)
    assert amp.passives_dict['__par_C_vout'].value == layout.c_farads
    assert amp._parasitics_stamp['estimate_sha256'] == estimate.digest()
