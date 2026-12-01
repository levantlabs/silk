"""Catalog-driven fingers and derived mismatch multiplicity contracts."""
import copy
from pathlib import Path

import pytest

from silk import load_pdk
from silk.circuit.modules import Module
from silk.circuit.variable import Variable
from silk.exceptions import CircuitError, NotSupportedError

FAMILIES = ('nmos1p8', 'nmos1p8_lvt', 'nmos3p3_native', 'nmos5v',
            'nmos5v_native', 'pmos1p8', 'pmos1p8_lvt', 'pmos1p8_hvt', 'pmos5v')


@pytest.fixture
def pdk():
    return load_pdk('sky130', junction_geometry='pdk_default')


def device(pdk, family='nmos1p8', name='mn', **params):
    pins = {p: ('d' if p == 'd' else 'g' if p == 'g' else '0')
            for p in getattr(pdk, family)._pin_names}
    return getattr(pdk, family)(name, **pins, **params)


def deck(mod, **kwargs):
    return Path(mod.generate_netlist(**kwargs)).read_text()


def bench(tmp_path, pdk, **params):
    mod = Module('sky130', str(tmp_path), 'fingers', pdk)
    mod.add(device(pdk, **params))
    return mod


@pytest.mark.parametrize('family', FAMILIES)
def test_optional_fingers_and_derived_multiplicity(pdk, family):
    old = device(pdk, family).to_spice()
    assert ' nf=' not in old and ' mult=' not in old
    explicit = device(pdk, family, nf=1).to_spice()
    assert explicit == old.rstrip() + ' nf=1\n'
    multi = device(pdk, family, nf=2, m=4).to_spice()
    assert ' m=4 ' in multi and multi.endswith(' nf=2 mult=4\n')
    with pytest.raises(TypeError, match='mult'):
        device(pdk, family, mult=1)


@pytest.mark.parametrize('value', [0, -1, 1.5, float('inf'), float('nan'), True, False])
def test_invalid_fingers_fail_at_emission(pdk, value):
    dev = device(pdk, nf=value)
    with pytest.raises(CircuitError, match='nf'):
        dev.to_spice()


def test_live_variable_mutation_and_literal(pdk):
    m = Variable('parallel', value=2)
    dev = device(pdk, m=m)
    assert dev.to_spice().endswith(' mult=2\n')
    m.value = 4
    assert dev.to_spice().endswith(' mult=4\n')
    dev.params['nf'] = 1
    assert dev.to_spice().endswith(' nf=1 mult=4\n')
    dev.nf = 2
    assert dev.to_spice().endswith(' nf=2 mult=4\n')
    assert ' nf={fingers}' in device(pdk, nf='{fingers}').to_spice()
    assert device(pdk).nf == 1


@pytest.mark.parametrize('family', ['nmos_esd', 'pmos_esd', 'nmos20v',
                                    'nmos20v_native', 'nmos20v_zvt',
                                    'nmos20v_iso', 'pmos20v'])
def test_other_families_stay_unsupported(pdk, family):
    for param in ('nf', 'mult'):
        with pytest.raises(TypeError, match=param):
            device(pdk, family, **{param: 2})


@pytest.mark.parametrize('values, tail', [([1, 1, .15], 'm=1 w=1 l=0.15'),
                                         ([4, 1, .15], 'm=4 w=1 l=0.15 mult=4'),
                                         ([1, 1, .15, 2], 'm=1 w=1 l=0.15 nf=2')])
def test_legacy_positional_lists(tmp_path, pdk, values, tail):
    mod = Module('sky130', str(tmp_path), 'legacy', pdk)
    mod.add_element(pdk.nmos1p8, 'mn', nets={'d': 'd', 'g': 'g', 's': '0', 'b': '0'}, parameters=values)
    assert next(s for s in deck(mod).splitlines() if s.startswith('XMmn ')).endswith(tail)


@pytest.mark.parametrize('explicit', [None, 0, 1])
def test_conditional_option_and_caller_precedence(tmp_path, pdk, explicit):
    mod = bench(tmp_path, pdk, nf=1)
    if explicit is not None:
        mod.set_simulator_options(wnflag=explicit)
    out = deck(mod)
    assert out.count('wnflag=') == 1
    assert f'wnflag={1 if explicit is None else explicit}' in out
    mod.elem_dict['mn']['device'].params.pop('nf')
    if explicit is None:
        assert 'wnflag=' not in deck(mod)


@pytest.mark.parametrize('value', [2, '{fingers}', Variable('fingers', value=2)])
def test_xyce_refuses_unprovable_or_multifinger(tmp_path, pdk, value):
    mod = bench(tmp_path, pdk, nf=value)
    mod.simulator = 'xyce'
    with pytest.raises(NotSupportedError, match='nf.*[Xx]yce|[Xx]yce.*nf'):
        deck(mod)


@pytest.mark.parametrize('value', [None, 1])
def test_xyce_single_finger_remains_supported(tmp_path, pdk, value):
    mod = bench(tmp_path, pdk, **({} if value is None else {'nf': value}))
    mod.simulator = 'xyce'
    assert 'wnflag' not in deck(mod)


@pytest.mark.parametrize('reverse', [False, True])
def test_ammeter_forwarding_independent_of_instance_order(tmp_path, pdk, reverse):
    mod = Module('sky130', str(tmp_path), 'amm', pdk)
    devices = [device(pdk, name='a'), device(pdk, name='b', nf=2, m=4)]
    for dev in devices[::-1] if reverse else devices:
        mod.add(dev)
    from silk.simulation import Transient
    mod.add_sim_type(Transient(step=1e-9, stop=1e-8))
    mod.save_device_currents = True
    mod.terminal_current_method = 'ammeter_wrapper'
    out = deck(mod)
    header = next(s for s in out.splitlines() if s.startswith('.subckt amm_'))
    assert 'nf=1' in header and 'mult=1' in header
    inner = next(s for s in out.splitlines() if s.startswith('XMdev '))
    assert 'nf={nf}' in inner and 'mult={mult}' in inner
    a = next(s for s in out.splitlines() if s.startswith('XMa '))
    b = next(s for s in out.splitlines() if s.startswith('XMb '))
    assert 'nf=' not in a and 'mult=' not in a
    assert b.endswith('nf=2 mult=4')


def test_schema_preserves_optional_semantics(pdk):
    from silk.elements.schema import export_schema
    entry = export_schema(pdk, include_metadata=False)['nmos1p8']
    nf = next(p for p in entry['parameters'] if p['name'] == 'nf')
    assert nf['emit_if_supplied'] is True
    assert entry['derivedParams'] == {'mult': {'from': 'm', 'omit_when': 1}}
    assert 'param_nf' not in entry['code_template']
    assert 'param_mult' not in entry['code_template']


@pytest.mark.parametrize('api', ['factory', 'legacy'])
def test_nested_requirements_wrappers_and_effective_values(tmp_path, pdk, api):
    from silk import Port
    from silk.simulation import Transient
    child = Module('sky130', str(tmp_path / 'child'), 'child', pdk, module_name='child')
    child.define_module_ports({'d': Port.analog_output(), 'g': Port.analog_input()})
    if api == 'factory':
        child.add(device(pdk, nf=2, m=4))
    else:
        child.add_element(pdk.nmos1p8, 'mn', nets={'d': 'd', 'g': 'g', 's': '0', 'b': '0'},
                          parameters={'nf': Variable('f', value=2), 'm': Variable('m', value=4)})
    top = bench(tmp_path / 'top', pdk)
    top.add_module(child, 'u', d='d', g='g')
    top.add_sim_type(Transient(step=1e-9, stop=1e-8))
    top.save_device_currents = True
    top.terminal_current_method = 'ammeter_wrapper'
    out = deck(top)
    assert out.count('wnflag=1') == 1
    assert 'nf={nf} mult={mult}' in out
    top.simulator = 'xyce'
    with pytest.raises(NotSupportedError, match='nf'):
        deck(top)
    # A previous parent export must not leak its accumulator or backend.
    assert 'nf=2 mult=4' in child.generate_netlist()


@pytest.mark.parametrize('api', ['factory', 'legacy'])
def test_fault_native_overrides_retain_presence_and_validation(pdk, api):
    from types import SimpleNamespace
    from silk.circuit.spice_netlister import _derive_faulted_instance, _derive_faulted_pdk_device
    fault = SimpleNamespace(name=None, nets={}, params={'nf': 2, 'm': 4})
    if api == 'factory':
        source = device(pdk)
        emit = lambda f: _derive_faulted_instance(source, f).to_spice()
    else:
        source = copy.deepcopy(pdk._devices['nmos1p8'])
        for p, net in zip(source.pin_list, ('d', 'g', '0', '0')):
            source.pin_list[p].net = net
        emit = lambda f: pdk.generate_netlist_entry('mn', {'device': _derive_faulted_pdk_device(source, f)})
    assert emit(fault).endswith('nf=2 mult=4\n')
    fault.params['nf'] = 0
    with pytest.raises(CircuitError, match='nf'):
        emit(fault)


def test_legacy_update_can_omit_optional_trailing_parameter(tmp_path, pdk):
    mod = Module('sky130', str(tmp_path), 'legacy', pdk)
    mod.add_element(pdk.nmos1p8, 'mn', nets={'d': 'd', 'g': 'g', 's': '0', 'b': '0'})
    params = list(mod.elem_dict['mn']['device'].param_list)
    mod._element_mgr.update_element('mn', params, [4, 1, .15])
    assert 'm=4 w=1 l=0.15 mult=4' in deck(mod)


@pytest.mark.parametrize('derived', [
    {'m': {'from': 'm', 'omit_when': 1}},
    {'extra': {'from': 'missing', 'omit_when': 1}},
    {'bad-name': {'from': 'm', 'omit_when': 1}},
    {'extra': {'from': 'm'}},
])
def test_invalid_derived_catalog_rejected_at_load(tmp_path, derived):
    import yaml
    from silk.pdk import BasePDK
    from silk.exceptions import PDKError
    spec = {'demo': {'PDKDevice': 'demo', 'pinList': {'p': 'plus'},
                     'paramList': {'m': {'minval': 1, 'maxval': -1}},
                     'derivedParams': derived}}
    path = tmp_path / 'invalid.yaml'
    path.write_text(yaml.safe_dump(spec))
    with pytest.raises(PDKError, match='derivedParams'):
        BasePDK(str(path), library_location='')


def test_derived_metadata_is_generic_and_uses_live_values(tmp_path):
    import yaml
    from silk.pdk import BasePDK
    spec = {'demo': {'PDKDevice': 'demo', 'pinList': {'p': 'plus'},
                     'paramList': {'copies': {'minval': 1, 'maxval': -1}},
                     'derivedParams': {'area_scale': {'from': 'copies', 'omit_when': 1}}}}
    path = tmp_path / 'devices.yaml'
    path.write_text(yaml.safe_dump(spec))
    pdk = BasePDK(str(path), library_location='')
    dev = pdk.demo('x', p='0')
    assert dev.to_spice() == 'XMx 0 demo copies=1\n'
    dev.copies = 3
    assert dev.to_spice() == 'XMx 0 demo copies=3 area_scale=3\n'


def test_caller_option_precedence_is_case_insensitive(tmp_path, pdk):
    mod = bench(tmp_path, pdk, nf=2)
    mod.set_simulator_options(WNFLAG=0)
    out = deck(mod)
    assert 'wnflag=1' not in out
    assert 'WNFLAG=0' in out


def test_legacy_readonly_derived_parameter_refusal(tmp_path, pdk):
    mod = Module('sky130', str(tmp_path), 'legacy', pdk)
    with pytest.raises(TypeError, match='mult'):
        mod.add_element(pdk.nmos1p8, 'mn', nets={'d': 'd', 'g': 'g', 's': '0', 'b': '0'},
                        parameters={'mult': 4})


def test_derived_source_cannot_itself_be_omitted(tmp_path):
    import yaml
    from silk.pdk import BasePDK
    from silk.exceptions import PDKError
    spec = {'demo': {'PDKDevice': 'demo', 'pinList': {'p': 'plus'},
                     'paramList': {'copies': {'minval': 1, 'maxval': -1,
                                              'emit_if_supplied': True}},
                     'derivedParams': {'scale': {'from': 'copies', 'omit_when': 1}}}}
    path = tmp_path / 'invalid.yaml'
    path.write_text(yaml.safe_dump(spec))
    with pytest.raises(PDKError, match='derivedParams.*source'):
        BasePDK(str(path), library_location='')


def test_strict_optional_parameter_accepts_string_catalog_bounds(tmp_path):
    import yaml
    from silk.pdk import BasePDK
    spec = {'demo': {'PDKDevice': 'demo', 'pinList': {'p': 'plus'},
                     'paramList': {'count': {'minval': '1', 'maxval': '-1',
                                            'default': 1, 'strict': True,
                                            'emit_if_supplied': True}}}}
    path = tmp_path / 'devices.yaml'
    path.write_text(yaml.safe_dump(spec))
    pdk = BasePDK(str(path), library_location='')
    assert pdk.demo('x', p='0', count=2).to_spice() == 'XMx 0 demo count=2\n'


@pytest.mark.parametrize('nf', [None, 1, 2])
def test_generated_circuit_preserves_omission_and_live_multiplier(tmp_path, nf):
    from silk.codegen.generator import Generator
    params = {'m': {'variable': 'copies'}, 'w': 4, 'l': .15}
    if nf is not None:
        params['nf'] = nf
    spec = {'circuit_name': 'fingers', 'pdk': 'sky130', 'output_dir': str(tmp_path),
            'ports': {'d': {'dir': 'inout'}, 'g': {'dir': 'inout'}},
            'variables': [{'name': 'copies', 'value': 4}],
            'devices': [{'type': 'nmos1p8', 'instance': 'mn',
                         'nets': {'d': 'd', 'g': 'g', 's': '0', 'b': '0'},
                         'params': params}]}
    namespace = {}
    exec(compile(Generator().generate(spec), '<generated>', 'exec'), namespace)
    mod = namespace['mod']
    text = mod.generate_netlist()
    assert (' nf=' in text) == (nf is not None)
    assert 'mult=4' in text
    namespace['copies'].value = 2
    assert 'mult=2' in mod.generate_netlist()


def test_omitted_fingers_are_not_missing_required_lint_parameters(tmp_path, pdk):
    from silk.lint.rules.structural import MissingParamRule
    mod = bench(tmp_path, pdk)
    assert list(MissingParamRule().check(mod)) == []


def test_removing_required_parameter_remains_visible_to_lint(tmp_path, pdk):
    from silk.lint.rules.structural import MissingParamRule
    mod = bench(tmp_path, pdk)
    dev = mod.elem_dict['mn']['device']
    dev.params.pop('w')
    assert dev.w is None
    findings = list(MissingParamRule().check(mod))
    assert len(findings) == 1 and "'w'" in findings[0].message


@pytest.mark.parametrize('nf, m', [('{1 + 1}', '{2 + 2}'), ("'1 + 1'", "'2 + 2'")])
def test_ammeter_forwarding_preserves_spaced_literal_expressions(tmp_path, pdk, nf, m):
    from silk.simulation import Transient
    mod = bench(tmp_path, pdk, nf=nf, m=m)
    mod.add(device(pdk, name='second'))
    mod.add_sim_type(Transient(step=1e-9, stop=1e-8))
    mod.save_device_currents = True
    mod.terminal_current_method = 'ammeter_wrapper'
    out = deck(mod)
    assert ('XMdev d_i g_i s_i b_i sky130_fd_pr__nfet_01v8 '
            'm={m} w={w} l={l} nf={nf} mult={mult}\n') in out
    assert ('XMmn d g 0 0 amm_sky130_fd_pr__nfet_01v8 '
            f'm={m} w=1 l=0.15 nf={nf} mult={m}\n') in out
    header = next(s for s in out.splitlines() if s.startswith('.subckt amm_'))
    assert header.endswith(f'm={m} w=1 l=0.15 nf=1 mult=1')


@pytest.mark.parametrize('api', ['factory', 'legacy'])
def test_derived_destination_refused_on_attribute_assignment(pdk, api):
    dev = device(pdk) if api == 'factory' else copy.deepcopy(pdk._devices['nmos1p8'])
    with pytest.raises(TypeError, match='mult.*derived'):
        dev.mult = 8


@pytest.mark.parametrize('api', ['factory', 'legacy'])
@pytest.mark.parametrize('operation', ['item', 'update', 'setdefault', 'union', 'replace'])
def test_derived_destination_refused_on_mapping_assignment(pdk, api, operation):
    dev = device(pdk) if api == 'factory' else copy.deepcopy(pdk._devices['nmos1p8'])
    attr = 'params' if api == 'factory' else 'param_list'
    values = getattr(dev, attr)
    with pytest.raises(TypeError, match='mult.*derived'):
        if operation == 'item':
            values['mult'] = 8
        elif operation == 'update':
            values.update(mult=8)
        elif operation == 'setdefault':
            values.setdefault('mult', 8)
        elif operation == 'union':
            values |= {'mult': 8}
        else:
            setattr(dev, attr, {**values, 'mult': 8})


@pytest.mark.parametrize('api', ['factory', 'legacy'])
@pytest.mark.parametrize('raw', ['mapping', 'attribute'])
def test_emission_refuses_bypassed_derived_assignment(pdk, api, raw):
    dev = device(pdk) if api == 'factory' else copy.deepcopy(pdk._devices['nmos1p8'])
    if raw == 'attribute':
        vars(dev)['mult'] = 8
    else:
        values = dev.params if api == 'factory' else dev.param_list
        dict.__setitem__(values, 'mult', 8)
    if api == 'legacy':
        for p, net in zip(dev.pin_list, ('d', 'g', '0', '0')):
            dev.pin_list[p].net = net
    with pytest.raises(TypeError, match='mult.*derived'):
        if api == 'factory':
            dev.to_spice()
        else:
            pdk.generate_netlist_entry('mn', {'device': dev})


@pytest.mark.parametrize('api', ['factory', 'legacy', 'factory_variable', 'legacy_variable'])
@pytest.mark.parametrize('scalar', ['int64', 'float32', 'float64', 'fraction'])
def test_real_scalar_one_omits_derived_multiplicity(pdk, api, scalar):
    import numpy as np
    from fractions import Fraction
    value = Fraction(1) if scalar == 'fraction' else getattr(np, scalar)(1)
    if api.endswith('_variable'):
        value = Variable('copies', value=value)
    if api.startswith('factory'):
        text = device(pdk, m=value).to_spice()
    else:
        dev = copy.deepcopy(pdk._devices['nmos1p8'])
        dev.param_list['m'].value = value
        for p, net in zip(dev.pin_list, ('d', 'g', '0', '0')):
            dev.pin_list[p].net = net
        text = pdk.generate_netlist_entry('mn', {'device': dev})
    assert ' mult=' not in text


@pytest.mark.parametrize('api', ['factory', 'legacy'])
@pytest.mark.parametrize('pdk_name,family,param', [
    ('sky130', 'nmos1p8', 'w'),
    ('sky130', 'nmos1p8', 'm'),
    ('gf180mcu', 'nmos3p3', 'w'),
    ('sky130', 'res_hpo', 'w'),
])
def test_missing_required_parameter_refused(pdk_name, family, param, api):
    pdk = load_pdk(pdk_name)
    if api == 'factory':
        dev = device(pdk, family=family)
        dev.params.pop(param)
        emit = dev.to_spice
    else:
        dev = copy.deepcopy(pdk._devices[family])
        for pin in dev.pin_list.values():
            pin.net = '0'
        dev.param_list.pop(param)
        emit = lambda: pdk.generate_netlist_entry('mn', {'device': dev})
    with pytest.raises(CircuitError, match=f'mn.*{param}.*required.*restore'):
        emit()


@pytest.mark.parametrize('api', ['factory', 'legacy'])
def test_missing_optional_parameter_remains_allowed(pdk, api):
    if api == 'factory':
        dev = device(pdk, nf=2)
        dev.params.pop('nf')
        text = dev.to_spice()
    else:
        dev = copy.deepcopy(pdk._devices['nmos1p8'])
        for pin in dev.pin_list.values():
            pin.net = '0'
        dev.param_list.pop('nf')
        text = pdk.generate_netlist_entry('mn', {'device': dev})
    assert ' nf=' not in text and ' mult=' not in text


@pytest.mark.parametrize('api', ['factory', 'legacy'])
@pytest.mark.parametrize('transport', ['deepcopy', 'pickle'])
def test_derived_mapping_guard_survives_copy_and_pickle(pdk, api, transport):
    import pickle
    dev = device(pdk, m=4) if api == 'factory' else copy.deepcopy(pdk._devices['nmos1p8'])
    if api == 'legacy':
        dev.param_list['m'].value = 4
    restored = copy.deepcopy(dev) if transport == 'deepcopy' else pickle.loads(pickle.dumps(dev))
    values = restored.params if api == 'factory' else restored.param_list
    with pytest.raises(TypeError, match='mult.*derived'):
        values['mult'] = 8
    if api == 'legacy':
        for p, net in zip(restored.pin_list, ('d', 'g', '0', '0')):
            restored.pin_list[p].net = net
        text = pdk.generate_netlist_entry('mn', {'device': restored})
    else:
        text = restored.to_spice()
    assert text.endswith('mult=4\n')


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('nf, expected', [
    (1, (1.16, 1.16, 8.58, 8.58)),
    (2, (.58, 1.16, 4.58, 9.16)),
    (3, (.7733333333333333, .7733333333333333, 6.493333333333333, 6.493333333333333)),
    (4, (.58, .87, 5.16, 7.74)),
])
def test_junction_geometry(family, nf, expected):
    dev = device(load_pdk('sky130'), family, w=4, nf=nf)
    keys = ('ad', 'as', 'pd', 'ps')
    assert not dev.params.keys() & set(keys)
    params = dict(token.split('=') for token in dev.to_spice().split() if '=' in token)
    assert tuple(float(params[key]) for key in keys) == pytest.approx(expected)


@pytest.mark.parametrize('api', ['factory', 'legacy'])
@pytest.mark.parametrize('units, width, area, length', [
    ('u', 4, .25, .75), ('si', 4e-6, .25e-12, .75e-6),
])
@pytest.mark.parametrize('policy', ['estimate', 'pdk_default'])
def test_junction_overrides_and_live_width(tmp_path, api, units, width, area, length, policy):
    pdk = load_pdk('sky130', user_units=units, junction_geometry=policy)
    w = Variable('width', value=width)
    params = dict(w=w, nf=4, ad=0, ps=length, **{'as': area})
    mod = Module('sky130', str(tmp_path), 'geom', pdk)
    if api == 'factory':
        mod.add(device(pdk, **params))
    else:
        mod.add_element(pdk.nmos1p8, 'mn', nets=dict(d='d', g='g', s='0', b='0'),
                        parameters=params)

    def line():
        return next(s for s in deck(mod).splitlines() if s.startswith('XMmn '))

    assert 'ad=0 as=0.25 ps=0.75' in line()
    if policy == 'estimate':
        assert line().endswith(' pd=5.16')
        w.value = width / 2
        assert line().endswith(' pd=3.16')
    else:
        assert ' pd=' not in line()


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('api', ['factory', 'legacy'])
@pytest.mark.parametrize('pdk_name, family', [
    ('sky130', 'nmos1p8'), ('gf180mcu', 'nmos6p0_nvt'),
])
def test_junction_policy_survives_transfers(reverse, api, pdk_name, family):
    import pickle
    modes = ['estimate', 'pdk_default']
    if reverse:
        modes.reverse()
    built = []
    for mode in modes:
        pdk = load_pdk(pdk_name, junction_geometry=mode)
        if api == 'factory':
            dev = device(pdk, family, w=4, nf=4)
        else:
            dev = copy.deepcopy(pdk._devices[family])
            for p, net in zip(dev.pin_list, ('d', 'g', '0', '0')):
                dev.pin_list[p].net = net
        built.append((mode, dev))
    for mode, original in built:
        for dev in (copy.copy(original), copy.deepcopy(original), pickle.loads(pickle.dumps(original))):
            line = (dev.to_spice() if api == 'factory'
                    else pdk.generate_netlist_entry('mn', {'device': dev}))
            assert (' ad=' in line) == (mode == 'estimate')


@pytest.mark.parametrize('api', ['factory', 'legacy'])
@pytest.mark.parametrize('pdk_name, family, width, tail', [
    ('sky130', 'nmos1p8', 4, ' ad=0 as=0.87 pd=5.16 ps=7.74\n'),
    ('gf180mcu', 'nmos6p0_nvt', 4e-6, ' ad=0 as=540f pd=4.72u ps=7.08u\n'),
])
def test_junction_geometry_tracks_fault_width(api, pdk_name, family, width, tail):
    from types import SimpleNamespace
    from silk.circuit.spice_netlister import _derive_faulted_instance, _derive_faulted_pdk_device
    pdk = load_pdk(pdk_name)
    fault = SimpleNamespace(name=None, nets={}, params={'w': width, 'nf': 4})
    if api == 'factory':
        original = device(pdk, family, ad=0)
        line = _derive_faulted_instance(original, fault).to_spice()
    else:
        original = copy.deepcopy(pdk._devices[family])
        for p, net in zip(original.pin_list, ('d', 'g', '0', '0')):
            original.pin_list[p].net = net
        original.param_list['ad'].value = 0
        line = pdk.generate_netlist_entry('mn', {'device': _derive_faulted_pdk_device(original, fault)})
    assert line.endswith(tail)


@pytest.mark.parametrize('reverse', [False, True])
def test_mixed_junction_policies_use_neutral_wrapper_defaults(tmp_path, reverse):
    from silk.simulation import Transient
    estimated = load_pdk('sky130')
    native = load_pdk('sky130', junction_geometry='pdk_default')
    mod = Module('sky130', str(tmp_path), 'junction', estimated)
    devices = [device(estimated, name='estimated', w=4, nf=4),
               device(native, name='native')]
    for dev in devices[::-1] if reverse else devices:
        mod.add(dev)
    mod.add_sim_type(Transient(step=1e-9, stop=1e-8))
    mod.save_device_currents = True
    mod.terminal_current_method = 'ammeter_wrapper'
    lines = deck(mod).splitlines()
    header = next(line for line in lines if line.startswith('.subckt amm_'))
    inner = next(line for line in lines if line.startswith('XMdev '))
    assert 'ad=0 as=0 pd=0 ps=0' in header
    assert 'ad={ad} as={as} pd={pd} ps={ps}' in inner
    assert 'ad=0.58 as=0.87 pd=5.16 ps=7.74' in next(
        line for line in lines if line.startswith('XMestimated '))
    assert ' ad=' not in next(line for line in lines if line.startswith('XMnative '))


def test_junction_rule_and_policy_schema():
    from silk.elements.schema import export_schema
    from silk.pdk import BasePDK

    opt_out = load_pdk('sky130', junction_geometry='pdk_default')
    with pytest.raises(ValueError, match='junction_geometry'):
        load_pdk('sky130', junction_geometry='off')
    with pytest.raises(ValueError, match='junction_geometry'):
        BasePDK(opt_out.model_list, opt_out.library_location, junction_geometry=None)
    schema = export_schema(opt_out)
    assert schema['_library']['junction_geometry'] == 'pdk_default'
    assert {k for k, v in schema.items() if v.get('junctionGeometry', {}).get('mode') == 'expressions'} == set(FAMILIES)
    assert {k for k, v in schema.items() if v.get('junctionGeometry', {}).get('mode') == 'model'} == {
        'nmos20v', 'nmos20v_native', 'nmos20v_zvt', 'nmos20v_iso', 'pmos20v'}
    assert {k for k, v in export_schema(load_pdk('sg13g2')).items()
            if v.get('junctionGeometry', {}).get('mode') == 'model'} == {
                'nmos_lv', 'pmos_lv', 'nmos_hv', 'pmos_hv'}
    geo = {p['name']: p for p in schema['nmos1p8']['parameters']}
    assert geo['as']['default'] is None
    assert geo['as']['quantity'] == 'area'
    assert geo['ps']['quantity'] == 'length'


@pytest.mark.parametrize('bad', [
    {'constants': []}, {'expressions': {}},
    {'inputs': {'no_such_param': 'positive_length'}}, {'length_unit': 'n'}, {'inputs': []},
])
def test_invalid_junction_catalog(tmp_path, pdk, bad):
    import yaml
    from silk.exceptions import PDKError
    from silk.pdk import BasePDK

    device_spec = yaml.safe_load(Path(pdk.model_list).read_text())['nmos1p8']
    device_spec['junctionGeometry'].update(bad)
    path = tmp_path / 'catalog.yaml'
    path.write_text(yaml.safe_dump({'nmos1p8': device_spec}, sort_keys=False))
    with pytest.raises(PDKError, match='junctionGeometry'):
        BasePDK(path, '/dev/null')


@pytest.mark.parametrize('backend', ['ngspice', 'xyce'])
@pytest.mark.parametrize('nf', [None, 1])
def test_junction_deck_keeps_optional_nf(tmp_path, backend, nf):
    mod = bench(tmp_path, load_pdk('sky130'), w=4, **({} if nf is None else {'nf': nf}))
    mod.simulator = backend
    text = deck(mod)
    line = next(s for s in text.splitlines() if s.startswith('XMmn '))
    assert line.endswith(' ad=1.16 as=1.16 pd=8.58 ps=8.58')
    assert (' nf=' in line) == (nf is not None)
    assert ('wnflag=' in text) == (backend == 'ngspice' and nf is not None)


@pytest.mark.parametrize('api', ['factory', 'legacy'])
def test_junction_spice_expressions(tmp_path, api):
    pdk = load_pdk('sky130', user_units='si')
    params = dict(w='{2 * width}', nf="'n + 1'", **{'as': '{source_area}'})
    mod = Module('sky130', str(tmp_path), 'symbolic', pdk)
    if api == 'factory':
        mod.add(device(pdk, **params))
    else:
        with pytest.warns(DeprecationWarning):
            mod.add_element(pdk.nmos1p8, 'mn', nets=dict(d='d', g='g', s='0', b='0'),
                            parameters=params)
    line = next(s for s in deck(mod).splitlines() if s.startswith('XMmn '))
    assert ' w={2 * width} ' in line
    assert ' as={source_area} ' in line
    assert ' ad={floor(((n + 1)+1)/2)*((2 * width)/(n + 1))*0.29}' in line
    assert ' ps={2*floor(((n + 1)+2)/2)*(((2 * width)/(n + 1))+0.29)}' in line


def _worker_junction_policy(pickled, pdk_name, worker_policy):
    import pickle

    load_pdk(pdk_name, junction_geometry=worker_policy)
    return pickle.loads(pickled).to_spice()


@pytest.mark.parametrize('mode, worker_policy', [
    ('estimate', 'pdk_default'), ('pdk_default', 'estimate'),
])
@pytest.mark.parametrize('pdk_name, family', [
    ('sky130', 'nmos1p8'), ('gf180mcu', 'nmos6p0_nvt'),
])
def test_junction_policy_crosses_spawn_worker(mode, worker_policy, pdk_name, family):
    import multiprocessing
    import pickle
    from concurrent.futures import ProcessPoolExecutor

    original = device(load_pdk(pdk_name, junction_geometry=mode), family, w=4, nf=4)
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn')) as pool:
        future = pool.submit(_worker_junction_policy, pickle.dumps(original),
                             pdk_name, worker_policy)
        line = future.result(timeout=30)
    assert line == original.to_spice()


@pytest.mark.parametrize('pdk_name, family', [
    ('sky130', 'nmos1p8'), ('gf180mcu', 'nmos6p0_nvt'),
])
def test_same_name_junction_policy_conflict_refuses_merge(tmp_path, pdk_name, family):
    top = Module(pdk_name, str(tmp_path), 'top', load_pdk(pdk_name))
    for i, policy in enumerate(('estimate', 'pdk_default')):
        pdk = load_pdk(pdk_name, junction_geometry=policy)
        child = Module(pdk_name, str(tmp_path), 'child', pdk, module_name='child')
        child.define_module_ports({'d': 'out', 'g': 'in'})
        child.add(device(pdk, family))
        top.add_module(child, f'u{i}', d=f'd{i}', g='g')
    with pytest.raises(CircuitError, match='u0.*u1|u1.*u0'):
        deck(top)


@pytest.mark.parametrize('policy', ['estimate', 'pdk_default'])
@pytest.mark.parametrize('api', ['factory', 'legacy'])
@pytest.mark.parametrize('value', ['{-1}', '1e309', True, 10**350])
def test_invalid_junction_overrides_fail_in_both_modes(tmp_path, policy, api, value):
    pdk = load_pdk('sky130', junction_geometry=policy, user_units='si')
    mod = Module('sky130', str(tmp_path), 'geometry', pdk)
    if api == 'factory':
        mod.add(device(pdk, **{'as': value}))
    else:
        with pytest.warns(DeprecationWarning):
            mod.add_element(pdk.nmos1p8, 'mn', nets=dict(d='d', g='g', s='0', b='0'))
        mod.elem_dict['mn']['device'].param_list['as'].value = value
    with pytest.raises(CircuitError, match=r'mn.*\bas\b'):
        deck(mod)



@pytest.mark.parametrize('scalar', ['float16', 'float32'])
def test_junction_estimate_preserves_numpy_width_token(scalar):
    import numpy as np

    number = getattr(np, scalar)
    for mode in ('estimate', 'pdk_default'):
        pdk = load_pdk('sky130', junction_geometry=mode)
        line = device(pdk, w=number(1.8), ad=number(.25)).to_spice()
        assert ' w=1.8 ' in line and ' ad=0.25' in line
        if mode == 'estimate':
            assert line.endswith(' as=0.522 pd=4.18 ps=4.18\n')


def test_junction_estimate_uses_exact_numpy_si_tokens():
    import numpy as np

    pdk = load_pdk('sky130', user_units='si')
    line = device(pdk, w=np.float32(4e-6), ad=np.float32(.25e-12)).to_spice()
    assert line.endswith(' w=4 l=0.15 ad=0.25 as=1.16 pd=8.58 ps=8.58\n')


@pytest.mark.parametrize('api', ['factory', 'legacy'])
@pytest.mark.parametrize('units, expected_width', [('u', '4'), ('si', None)])
@pytest.mark.parametrize('mode', ['estimate', 'pdk_default'])
def test_decimal_junction_geometry_tokens(tmp_path, api, units, expected_width, mode):
    from decimal import Decimal

    pdk = load_pdk('sky130', user_units=units, junction_geometry=mode)
    mod = Module('sky130', str(tmp_path), 'decimal', pdk)
    width = Decimal('4' if units == 'u' else '0.000004')
    area = Decimal('0.25' if units == 'u' else '0.00000000000025')
    if api == 'factory':
        mod.add(device(pdk, w=width, ad=area))
    else:
        with pytest.warns(DeprecationWarning):
            mod.add_element(pdk.nmos1p8, 'mn', nets=dict(d='d', g='g', s='0', b='0'),
                            parameters={'w': width, 'ad': area})
    line = next(row for row in deck(mod).splitlines() if row.startswith('XMmn '))
    if expected_width is None:
        expected_width = '0.000004' if api == 'factory' else '4'
    assert f' w={expected_width} ' in line and ' ad=0.25' in line
    if mode == 'estimate':
        source_area = '1.16' if expected_width == '4' else '1.16u'
        assert f' as={source_area} ' in line


@pytest.mark.parametrize('policy', ['estimate', 'pdk_default'])
def test_junction_geometry_leaves_layout_area_based_on_channel(policy):
    from silk.layout.area_model import compute_device_area

    pdk = load_pdk('sky130', junction_geometry=policy)
    dev = device(pdk, w=4, l=.5, nf=4, m=3, ad=0, ps=100)
    assert compute_device_area(dev, packing_factor=2, pdk=pdk) == pytest.approx(12)


@pytest.mark.parametrize('catalog, family', [('sky130', 'nmos20v'), ('sg13g2', 'nmos_lv')])
def test_model_owned_junctions_add_no_parameters(catalog, family):
    for policy in ('estimate', 'pdk_default'):
        pdk = load_pdk(catalog, junction_geometry=policy)
        tokens = device(pdk, family).to_spice().split()
        assert not {'ad', 'as', 'pd', 'ps'} & {t.partition('=')[0] for t in tokens}


@pytest.mark.parametrize('api', ['factory', 'legacy'])
@pytest.mark.parametrize('parameter', ['w', 'ad'])
@pytest.mark.parametrize('literal', ['NaN', 'Infinity'])
def test_nonfinite_decimal_junction_input_is_refused(tmp_path, api, parameter, literal):
    from decimal import Decimal

    pdk = load_pdk('sky130')
    mod = Module('sky130', str(tmp_path), 'decimal', pdk)
    value = Decimal(literal)
    if api == 'factory':
        mod.add(device(pdk, **{parameter: value}))
    else:
        with pytest.warns(DeprecationWarning):
            mod.add_element(pdk.nmos1p8, 'mn', nets=dict(d='d', g='g', s='0', b='0'),
                            parameters={parameter: value})
    with pytest.raises(CircuitError, match=rf'mn.*\b{parameter}\b'):
        deck(mod)


_PRIVATE_FACTOR = 'private_junction_sentinel_ld'


def _private_junction_spec():
    """One self-contained catalog entry with independently chosen equations."""
    native = dict(minval=0, maxval=-1, default=1, pdk_unit='u')
    area = dict(minval=0, maxval=-1, default=None, pdk_unit='p',
                quantity='area', emit_if_supplied=True)
    perimeter = dict(area, pdk_unit='u', quantity='length')
    return {
        'PDKDevice': 'private_fet', 'pinList': dict(d='d', g='g', s='s', b='b'),
        'paramList': {'wide': native,
                      'fins': dict(minval=1, maxval=-1, default=2,
                                   emit_if_supplied=True, strict=True),
                      'ad': area, 'as': area, 'pd': perimeter, 'ps': perimeter},
        'junctionGeometry': {
            'mode': 'expressions', 'source': 'private-symbol:10-13',
            'length_unit': 'u', 'inputs': dict(wide='positive_length', fins='positive_integer'),
            'constants': {_PRIVATE_FACTOR: dict(value=.5, quantity='length', pdk_unit='u')},
            'expressions': {
                'ps': f'floor((fins+1)/2)*wide+{_PRIVATE_FACTOR}',
                'pd': f'wide+2*{_PRIVATE_FACTOR}',
                'as': f'(wide+{_PRIVATE_FACTOR})*{_PRIVATE_FACTOR}',
                'ad': f'3*wide*{_PRIVATE_FACTOR}/fins',
            },
        },
    }


def _write_private_catalog(path, entries=None):
    import yaml

    path.write_text(yaml.safe_dump(entries or {'generic_fet': _private_junction_spec()}, sort_keys=False))
    return path


@pytest.mark.parametrize('api', ['factory', 'legacy'])
@pytest.mark.parametrize('units, width', [('u', 4), ('si', 4e-6)])
def test_private_junction_catalog_is_generic_and_uses_live_units(tmp_path, api, units, width):
    from silk.pdk import BasePDK

    pdk = BasePDK(_write_private_catalog(tmp_path / 'private.yaml'), '/dev/null', user_units=units)
    mod = Module('private', str(tmp_path), 'generic', pdk)
    w = Variable('dimension', value=width)
    kwargs = {'wide': w, 'as': 0}
    nets = dict(d='d', g='g', s='0', b='0')
    if api == 'factory':
        mod.add(pdk.generic_fet('mn', **nets, **kwargs))
    else:
        with pytest.warns(DeprecationWarning):
            mod.add_element(pdk.generic_fet, 'mn', nets=nets, parameters=kwargs)
    prefix = 'XMmn d g 0 0 private_fet'
    assert prefix + ' wide=4 as=0 ad=3 pd=5 ps=4.5\n' in deck(mod)
    w.value = width / 2
    assert prefix + ' wide=2 as=0 ad=1.5 pd=3 ps=2.5\n' in deck(mod)


@pytest.mark.parametrize('width, fins, expected', [
    ('{w_param}', 4, 'ad={3*(w_param)*0.5/4} as={((w_param)+0.5)*0.5} '
     'pd={(w_param)+2*0.5} ps={2*(w_param)+0.5}'),
    ('4u', 4, 'ad=1.5u as=0.250002 pd=1.000004 ps=0.500008'),
    (4, '{finger_count}', 'ad={3*4.0*0.5/(finger_count)} as=2.25 pd=5 '
     'ps={floor(((finger_count)+1)/2)*4.0+0.5}'),
])
def test_private_junction_numeric_and_symbolic_tokens(tmp_path, width, fins, expected):
    from silk.pdk import BasePDK

    pdk = BasePDK(_write_private_catalog(tmp_path / 'private.yaml'), '/dev/null')
    assert pdk.generic_fet('mn', d='d', g='g', s='0', b='0', wide=width, fins=fins).to_spice().endswith(
        f' {expected}\n')


@pytest.mark.parametrize('field, expression, kwargs', [
    ('ad', f'wide*{_PRIVATE_FACTOR}/(fins-2)', dict(wide=4, fins=2)),
    ('ps', '1e308*wide', dict(wide=4)),
    ('pd', '-wide', dict(wide=4)),
    ('wide', None, dict(wide='0')),
    ('fins', None, dict(fins='1.5')),
])
def test_private_junction_runtime_errors_name_field(tmp_path, field, expression, kwargs):
    from silk.pdk import BasePDK

    entry = _private_junction_spec()
    if expression is not None:
        entry['junctionGeometry']['expressions'][field] = expression
    pdk = BasePDK(_write_private_catalog(tmp_path / 'private.yaml', {'generic_fet': entry}), '/dev/null')
    dev = pdk.generic_fet('mn', d='d', g='g', s='0', b='0', **kwargs)
    with pytest.raises(CircuitError, match=rf'mn.*\b{field}\b'):
        dev.to_spice()


def test_symbolic_geometry_keeps_large_integral_floor_exact():
    dev = device(load_pdk('sky130'), w='{width}', nf='20000000000000000')
    assert dev.to_spice().endswith(
        ' ad={10000000000000000*((width)/20000000000000000)*0.29}'
        ' as={10000000000000001*((width)/20000000000000000)*0.29}'
        ' pd={2*10000000000000000*(((width)/20000000000000000)+0.29)}'
        ' ps={2*10000000000000001*(((width)/20000000000000000)+0.29)}\n')


def test_private_junction_literal_spelling_in_symbolic_card(tmp_path):
    from silk.pdk import BasePDK

    entry = _private_junction_spec()
    entry['junctionGeometry']['expressions']['ad'] = f'(0x3+1_000)*wide*{_PRIVATE_FACTOR}/fins'
    path = _write_private_catalog(tmp_path / 'private.yaml', {'generic_fet': entry})
    pdk = BasePDK(path, '/dev/null')
    dev = pdk.generic_fet('mn', d='d', g='g', s='0', b='0', wide='{width}')
    assert ' ad={(3+1000)*(width)*0.5/2} ' in dev.to_spice()


def _private_layout_spec():
    return {
        'PDKDevice': 'private_transistor',
        'pinList': {'d': 'drain', 'g': 'gate', 's': 'source', 'b': 'bulk'},
        'paramList': {
            name: {'default': 1.0, 'minval': 0, 'maxval': -1, 'pdk_unit': 'u'}
            for name in ('w', 'l')
        },
        'layoutGeometry': {
            'mode': 'expressions',
            'source': 'private-layout-source',
            'length_unit': 'u',
            'inputs': {'w': 'positive_length', 'l': 'positive_length'},
            'constants': {'private_landing': {'value': 0.789123, 'quantity': 'length', 'pdk_unit': 'u'}},
            'expressions': {'area': 'w * (l + private_landing)'},
        },
    }


@pytest.mark.parametrize('api', ['factory', 'legacy'])
@pytest.mark.parametrize('policy', ['estimate', 'pdk_default'])
@pytest.mark.parametrize('param, number', [
    ('w', .3), ('w', .42), ('w', -1), ('l', 0), ('m', 1.5), ('w', 1e6),
])
def test_numpy_generic_constraints_match_python(tmp_path, capsys, api, policy, param, number):
    import numpy as np

    pdk = load_pdk('sky130', junction_geometry=policy)

    def result(value):
        mod = Module('sky130', str(tmp_path), 'scalar', pdk)
        if api == 'factory':
            mod.add(device(pdk, **{param: value}))
        else:
            with pytest.warns(DeprecationWarning):
                mod.add_element(pdk.nmos1p8, 'mn', nets=dict(d='d', g='g', s='0', b='0'),
                                parameters={param: value})
        capsys.readouterr()
        try:
            outcome = next(line for line in deck(mod).splitlines() if line.startswith('XMmn '))
        except CircuitError as exc:
            outcome = (type(exc), str(exc))
        warnings = [line for line in capsys.readouterr().out.splitlines()
                    if line.startswith('WARNING:')]
        return outcome, warnings

    assert result(np.float32(number)) == result(number)


@pytest.mark.parametrize('api', ['factory', 'legacy'])
@pytest.mark.parametrize('units', ['u', 'si'])
@pytest.mark.parametrize('kind', ['float16', 'float32', 'float64', 'int32', 'uint64'])
@pytest.mark.parametrize('entry', ['direct', 'variable', 'update'])
def test_numpy_parameter_emission_and_storage(tmp_path, api, units, kind, entry):
    import numpy as np

    from silk.db.structure_tracker import CircuitStructureTracker

    pdk = load_pdk('sky130', user_units=units, junction_geometry='pdk_default')
    dtype = getattr(np, kind)
    # Integral SI widths are valid because the catalog leaves width unbounded above.
    value = dtype(4e-6 if units == 'si' and kind.startswith('float') else 4)
    if kind in ('float16', 'float32'):
        native = float(str(value))
    elif kind == 'float64':
        native = float(value)
    else:
        native = int(value)

    def build(width):
        mod = Module('sky130', str(tmp_path), 'scalar', pdk)
        supplied = {} if entry == 'update' else {
            'w': Variable('width', width) if entry == 'variable' else width,
        }
        if api == 'factory':
            mod.add(device(pdk, **supplied))
        else:
            with pytest.warns(DeprecationWarning):
                mod.add_element(pdk.nmos1p8, 'mn', nets=dict(d='d', g='g', s='0', b='0'),
                                parameters=supplied)
        if entry == 'update':
            mod._element_mgr.update_element('mn', ['w'], [width])
        return mod

    actual, expected = build(value), build(native)
    dev = actual.elem_dict['mn']['device']
    stored = dev.params['w'] if api == 'factory' else dev.param_list['w'].value
    wraps_numeric = api == 'legacy' and isinstance(value, (int, float))
    assert isinstance(stored, Variable) == (entry == 'variable' or wraps_numeric)
    assert type(stored.value if isinstance(stored, Variable) else stored) is dtype
    assert [line for line in deck(actual).splitlines() if line.startswith('XMmn ')] == [
        line for line in deck(expected).splitlines() if line.startswith('XMmn ')
    ]
    tracker = CircuitStructureTracker(None, None)
    assert tracker.extract_structure(actual) == tracker.extract_structure(expected)


def test_layout_refuses_boolean_width(pdk):
    import numpy as np

    from silk.layout.area_model import compute_device_area
    from silk.pdk.basepdk import ValidationError

    for width in (True, np.bool_(True)):
        with pytest.raises(ValidationError, match='requires resolved, finite positive W'):
            compute_device_area(device(pdk, w=width), packing_factor=2, pdk=pdk)
