"""Tests for RoutingModel frozen dataclass."""
import hashlib
from dataclasses import replace
from pathlib import Path
import re

import pytest
from silk.layout.routing_model import RoutingModel
from tests._env import needs_pdk_named


def _default():
    return RoutingModel(
        sheet_resistance=0.1,
        cap_area_per_um2=0.04, cap_fringe_per_um=0,
        j_max=1e-3,
        min_width=0.14,
        max_width=10.0,
    )


class TestRoutingModelConstruction:

    def test_required_fields_stored(self):
        rm = _default()
        assert rm.sheet_resistance == pytest.approx(0.1)
        assert rm.cap_area_per_um2 == pytest.approx(0.04)
        assert rm.j_max == pytest.approx(1e-3)
        assert rm.min_width == pytest.approx(0.14)
        assert rm.max_width == pytest.approx(10.0)

    def test_thickness_defaults(self):
        rm = _default()
        assert rm.thickness is None

    def test_thickness_can_be_set(self):
        rm = RoutingModel(
            sheet_resistance=0.1, cap_area_per_um2=0.04, cap_fringe_per_um=0, j_max=1e-3,
            min_width=0.14, max_width=10.0, thickness=0.5,
        )
        assert rm.thickness == pytest.approx(0.5)

    def test_frozen_raises_on_mutation(self):
        rm = _default()
        with pytest.raises(Exception):
            rm.sheet_resistance = 0.2

    def test_same_layer_names_pair_without_coefficients(self):
        with pytest.raises(ValueError) as error:
            replace(_default(), layer='wire', reference_layer='wire')
        assert str(error.value) == (
            "RoutingModel: wire layer 'wire' and reference layer 'wire' must be different layers"
        )


class TestRoutingModelId:

    def test_id_is_string(self):
        assert isinstance(_default().id, str)

    def test_id_deterministic(self):
        a = _default()
        b = _default()
        assert a.id == b.id

    def test_id_changes_with_sheet_resistance(self):
        a = _default()
        b = RoutingModel(
            sheet_resistance=0.2, cap_area_per_um2=0.04, cap_fringe_per_um=0, j_max=1e-3,
            min_width=0.14, max_width=10.0,
        )
        assert a.id != b.id

    def test_id_and_repr_hide_coefficients(self):
        rm = _default()
        assert len(rm.id) == 64
        assert '0.04' not in repr(rm)


# ---------------------------------------------------------------------------
# RoutingModel.from_pdk / stack_from_pdk (TASK-25 — manifest-sourced stack)
# ---------------------------------------------------------------------------

class TestRoutingModelFromPdk:

    def test_from_pdk_by_name_returns_default_layer(self):
        rm = RoutingModel.from_pdk('sky130')
        assert isinstance(rm, RoutingModel)
        assert rm.sheet_resistance == pytest.approx(0.125)
        assert rm.layer == 'met1'
        assert rm.min_width == pytest.approx(0.14)
        assert rm.max_width is None
        assert rm.thickness is None

    def test_from_pdk_explicit_layer_matches_default(self):
        rm_default = RoutingModel.from_pdk('sky130')
        rm_named = RoutingModel.from_pdk('sky130', layer='met1')
        assert rm_named.id == rm_default.id

    def test_from_pdk_accepts_pdk_object(self):
        from silk import load_pdk
        assert RoutingModel.from_pdk(load_pdk('sky130')).layer == 'met1'

    def test_name_only_object_does_not_bypass_captured_data(self):
        class _FakePdk:
            pdk_name = 'sky130'

        with pytest.raises(ValueError, match='loaded PDK'):
            RoutingModel.from_pdk(_FakePdk())
        fake = _FakePdk()
        fake._routing_details = _routing_document()
        with pytest.raises(ValueError, match='loaded PDK'):
            RoutingModel.from_pdk(fake)

    def test_from_pdk_unknown_layer_raises(self):
        with pytest.raises(ValueError, match="met6"):
            RoutingModel.from_pdk('sky130', layer='met6')

    def test_from_pdk_gf180_has_independent_routing(self):
        rm = RoutingModel.from_pdk('gf180mcu')
        assert rm.cap_area_per_um2 == pytest.approx(0.029304)
        assert rm.cap_fringe_per_um == pytest.approx(0.039431)

    def test_from_pdk_unknown_pdk_raises(self):
        with pytest.raises(Exception):
            RoutingModel.from_pdk('not_a_real_pdk')

    def test_from_pdk_object_with_no_pdk_name_raises(self):
        class _Nameless:
            pass

        with pytest.raises(ValueError):
            RoutingModel.from_pdk(_Nameless())

    def test_stack_from_pdk_returns_ordered_mapping(self):
        stack = RoutingModel.stack_from_pdk('sky130')
        assert list(stack) == ['li1', 'met1', 'met2', 'met3', 'met4', 'met5']
        assert isinstance(stack['met1'], RoutingModel)
        assert stack['met1'].id == RoutingModel.from_pdk('sky130').id

    def test_stack_from_pdk_no_routing_section_raises(self):
        with pytest.raises(ValueError, match="no captured routing_details"):
            RoutingModel.stack_from_pdk('sg13g2')


def _routing_document():
    return {
        'version': 1,
        'stack': 'private_stack',
        'units': {'length': 'um', 'capacitance': 'fF', 'resistance': 'ohm', 'current': 'A'},
        'order': ['first', 'second'],
        'default_layer': 'first',
        'sources': {'private_source': {'reference': '/private/source', 'revision': 'private_revision'}},
        'layers': {
            name: {
                'min_width': 0.23,
                'sheet_resistance': {'value': 0.09, 'source': 'private_source'},
                'substrate': {'area': 0.123456, 'fringe': 0, 'source': 'private_source'},
            }
            for name in ('first', 'second')
        },
        'interlayer': [{
            'lower': 'first', 'upper': 'second', 'area': 0.1,
            'fringe_lower_wire': 0.2, 'fringe_upper_wire': 0.3,
            'source': 'private_source', 'geometry': 'narrow_wire_facing_broad_conductor',
        }],
    }


def _write_routing(path, data=None):
    import yaml

    path.write_text(yaml.safe_dump(_routing_document() if data is None else data))
    return path


def test_routing_accepts_explicit_zero_and_separates_aliases(tmp_path):
    from silk.layout.routing_model import _read_routing_details

    data = _routing_document()
    data['layers']['second'] = data['layers']['first']
    path = _write_routing(tmp_path / 'routing.yaml', data)
    assert '&id' in path.read_text()
    captured = _read_routing_details(path)
    assert captured.pop('_file_sha256') == hashlib.sha256(path.read_bytes()).hexdigest()
    assert captured == data
    captured['layers']['first']['substrate']['fringe'] = 1
    assert captured['layers']['second']['substrate']['fringe'] == 0


@pytest.mark.parametrize(('keys', 'value', 'field'), [
    (('version',), True, 'version'),
    (('version',), 2, 'version'),
    (('units', 'length'), 'nm', 'units.length'),
    (('order',), ['first', 'first'], 'order'),
    (('order',), ['second', 'first'], 'interlayer[0]'),
    (('default_layer',), 'private_unknown_layer', 'default_layer'),
    (('sources', 'private_source'), {'reference': 'private_source'}, 'revision'),
    (('layers', 'first'), [], 'layers[0]'),
    (('layers', 'first', 'min_width'), 0, 'min_width'),
    (('layers', 'first', 'sheet_resistance', 'value'), False, 'sheet_resistance.value'),
    (('layers', 'first', 'sheet_resistance', 'value'), 0, 'sheet_resistance.value'),
    (('layers', 'first', 'substrate', 'fringe'), None, 'substrate.fringe'),
    (('layers', 'first', 'substrate', 'fringe'), -1, 'substrate.fringe'),
    (('layers', 'first', 'substrate', 'area'), float('nan'), 'substrate.area'),
    (('layers', 'first', 'substrate', 'area'), float('inf'), 'substrate.area'),
    (('layers', 'first', 'substrate', 'source'), 'private_unknown_source', 'substrate.source'),
    (('layers', 'first', 'substrate'), {'area': 0, 'source': 'private_source'}, 'substrate.fringe'),
    (('layers', 'first', 'max_width'), 0.1, 'max_width'),
    (('layers', 'first', 'thickness'), -1, 'thickness'),
    (('layers', 'first', 'j_max'), 0, 'j_max'),
    (('layers', 'first', 'private_unknown_field'), 1, 'unsupported key'),
    (('interlayer', 0, 'geometry'), 'private_geometry', 'geometry'),
    (('interlayer', 0, 'upper'), 'first', 'interlayer[0]'),
    (('interlayer', 0, 'upper'), 'private_unknown_layer', 'upper'),
    (('interlayer', 0, 'fringe_upper_wire'), True, 'fringe_upper_wire'),
])
def test_routing_rejects_invalid_fields(tmp_path, keys, value, field):
    from silk.exceptions import PDKError
    from silk.layout.routing_model import _read_routing_details

    data = _routing_document()
    target = data
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value
    path = _write_routing(tmp_path / 'routing.yaml', data)
    with pytest.raises(PDKError) as failure:
        _read_routing_details(path)
    message = str(failure.value)
    assert field in message
    assert 'routing.yaml' in message
    assert 'private_' not in message
    assert str(tmp_path) not in message


@pytest.mark.parametrize('reverse', [False, True])
def test_routing_rejects_duplicate_and_reversed_pairs(tmp_path, reverse):
    from silk.exceptions import PDKError
    from silk.layout.routing_model import _read_routing_details

    data = _routing_document()
    second = data['interlayer'][0].copy()
    if reverse:
        second['lower'], second['upper'] = second['upper'], second['lower']
    data['interlayer'].append(second)
    with pytest.raises(PDKError, match=r'interlayer\[1\]'):
        _read_routing_details(_write_routing(tmp_path / 'routing.yaml', data))


@pytest.mark.parametrize('document', [
    None, 'directory', b'private_key: [', b'private_key: 1\nprivate_key: 2\n', b'\xff',
])
def test_routing_read_errors_discard_the_parser_and_os_chain(tmp_path, document):
    from silk.exceptions import PDKError
    from silk.layout.routing_model import _read_routing_details

    path = tmp_path / 'routing.yaml'
    if document == 'directory':
        path.mkdir()
    elif document is not None:
        path.write_bytes(document)
    with pytest.raises(PDKError, match='routing.yaml: document') as failure:
        _read_routing_details(path)
    assert failure.value.__cause__ is None
    assert failure.value.__context__ is None
    assert str(tmp_path) not in repr(failure.value)
    assert 'private_key' not in repr(failure.value)


def test_sourced_model_uses_independent_coefficients():
    metal = RoutingModel.from_pdk('sky130')
    assert metal.cap_area_per_um2 == pytest.approx(0.02578)
    assert metal.cap_fringe_per_um == pytest.approx(0.04057)
    assert metal.j_max is None

def test_private_interlayer_uses_wire_orientation_and_complete_coverage(tmp_path):
    from silk.pdk import BasePDK

    catalog = tmp_path / 'devices.yaml'
    catalog.write_text('{}')
    data = _routing_document()
    path = _write_routing(tmp_path / 'routing.yaml', data)
    pdk = BasePDK(catalog, '/dev/null', pdk_name='sky130', routing_details=path)
    first = RoutingModel.from_pdk(pdk, 'first', reference_layer='second')
    second = RoutingModel.from_pdk(pdk, 'second', reference_layer='first')
    assert first.cap_fringe_per_um == 0.2
    assert second.cap_fringe_per_um == 0.3
    assert first.cap_area_per_um2 == second.cap_area_per_um2 == 0.1
    assert list(RoutingModel.stack_from_pdk(pdk)) == ['first', 'second']
    assert RoutingModel.stack_from_pdk(pdk, reference_layer='first') == {'second': second}
    with pytest.raises(ValueError, match='different layers'):
        RoutingModel.from_pdk(pdk, 'first', reference_layer='first')

    data['interlayer'] = []
    _write_routing(path, data)
    missing = BasePDK(catalog, '/dev/null', pdk_name='sky130', routing_details=path)
    with pytest.raises(ValueError, match='no interlayer pair'):
        RoutingModel.stack_from_pdk(missing, reference_layer='first')


def test_area_and_fringe_constructor_requires_both():
    kwargs = dict(sheet_resistance=0.1, min_width=0.14)
    with pytest.raises(TypeError, match='cap_fringe_per_um'):
        RoutingModel(**kwargs, cap_area_per_um2=0.04)
    with pytest.raises(TypeError, match='cap_area_per_um2'):
        RoutingModel(**kwargs, cap_fringe_per_um=0)
    assert RoutingModel(**kwargs, cap_area_per_um2=0.04, cap_fringe_per_um=0).cap_fringe_per_um == 0


def test_removed_constructor_forms():
    with pytest.raises(TypeError):
        RoutingModel(0.1, 0.04, 0.001, 0.14, 10)
    with pytest.raises(TypeError, match='cap_per_um2'):
        RoutingModel(sheet_resistance=0.1, cap_per_um2=0.04, j_max=0.001,
                     min_width=0.14, max_width=10)


@pytest.mark.parametrize('field, value', [
    ('unit', 'private_unexpected_value'),
    ('temperature', {'relation': 'at_most', 'celsius': 90}),
    ('width', {'min': 1.0, 'max': 0.5}),
    ('source', '/private/undeclared'),
])
def test_qualified_current_rows_validate_without_disclosing_data(tmp_path, field, value):
    from silk.exceptions import PDKError
    from silk.layout.routing_model import _read_routing_details

    data = _routing_document()
    row = dict(statistic='rms', measure='annotated', unit='A/um', value=0.0061,
               temperature=dict(relation='exact', celsius=90), direction=None,
               width=dict(min=0.23, max=None), source='private_source')
    data['layers']['first']['current_limits'] = [row]
    row[field] = value
    with pytest.raises(PDKError, match=rf'current_limits\[0\]\.{field}') as error:
        _read_routing_details(_write_routing(tmp_path / 'routing.yaml', data))
    assert 'private' not in str(error.value)


# Each row is (public name, extraction types/plane, DRC rule, width,
# sheet resistance, substrate area, substrate fringe).
_SKY130 = (
    ('li1', 'allli locali', 'li.1', 0.17, 12.8, 0.03699, 0.04070),
    ('met1', 'allm1 metal1', 'met1.1', 0.14, 0.125, 0.02578, 0.04057),
    ('met2', 'allm2 metal2', 'met2.1', 0.14, 0.125, 0.01750, 0.03776),
    ('met3', 'allm3 metal3', 'met3.1', 0.30, 0.047, 0.01237, 0.04099),
    ('met4', 'allm4 metal4', 'met4.1', 0.30, 0.047, 0.00842, 0.03668),
    ('met5', 'allm5 metal5', 'met5.1', 1.60, 0.029, 0.00632, 0.03885),
)
_GF180 = (
    ('metal1', 'allm1 metal1', 'M1.1', 0.23, 0.090, 0.029304, 0.039431),
    ('metal2', 'allm2 metal2', 'M2.1', 0.28, 0.090, 0.015016, 0.033298),
    ('metal3', 'allm3 metal3', 'M3.1', 0.28, 0.090, 0.010094, 0.030021),
    ('metal4', 'allm4 metal4', 'M4.1', 0.23, 0.090, 0.007602, 0.028153),
    ('metal5', 'allm5 metal5', 'MT.1', 0.36, 0.060, 0.005798, 0.030386),
)
# Adjacent pairs in stack order, with area, lower-wire fringe, upper-wire fringe.
_SKY130_PAIRS = (
    (0.11420, 0.03470, 0.05950),
    (0.13386, 0.04819, 0.06705),
    (0.08619, 0.04443, 0.06985),
    (0.08403, 0.04264, 0.07052),
    (0.06833, 0.04698, 0.08282),
)
_GF180_PAIRS = (
    (0.059027, 0.032048, 0.047566),
    (0.059027, 0.036626, 0.049011),
    (0.059027, 0.039964, 0.047871),
    (0.039351, 0.034954, 0.052692),
)


@pytest.mark.parametrize('pdk,layers', [('sky130', _SKY130), ('gf180mcu', _GF180)])
def test_shipped_substrate_stack(pdk, layers):
    stack = RoutingModel.stack_from_pdk(pdk)
    assert list(stack) == [row[0] for row in layers]
    for name, _, _, *expected in layers:
        model = stack[name]
        assert (model.min_width, model.sheet_resistance,
                model.cap_area_per_um2, model.cap_fringe_per_um) == tuple(expected)


def test_shipped_sky130_current_limits():
    from silk import load_pdk

    details = load_pdk('sky130')._routing_details
    source = details['sources']['nominal_current']
    assert source['reference'] == (
        'libs.ref/sky130_fd_sc_hd/techlef/sky130_fd_sc_hd__nom.tlef, met1-met5'
    )
    assert source['revision'] == (
        'sha256:5de46c6f7c2cf82599b93d30a6459465f770f63c85b36182c672782219938519'
    )
    densities = {
        'li1': (),
        'met1': (2.8, 6.1),
        'met2': (2.8, 6.1),
        'met3': (6.8, 14.9),
        'met4': (6.8, 14.9),
        'met5': (10.17, 22.34),
    }
    for layer, _, _, width, *_ in _SKY130:
        assert details['layers'][layer].get('current_limits', []) == [
            {
                'statistic': statistic,
                'measure': 'annotated',
                'value': pytest.approx(density / 1000),
                'unit': 'A/um',
                'temperature': {'relation': 'exact', 'celsius': 90},
                'direction': direction,
                'width': {'min': width, 'max': None},
                'source': 'nominal_current',
            }
            for statistic, direction, density in zip(
                ('average', 'rms'), ('unidirectional', None), densities[layer],
            )
        ]


def test_shipped_gf180_current_limits():
    from silk import load_pdk

    details = load_pdk('gf180mcu')._routing_details
    source = details['sources']['manual_current']
    assert source['reference'] == (
        'GF180MCU Design Manual section 14.2, Electro-migration, Table 14.3 '
        '(Maximum Line Current Density per Drawn Width), '
        'docs/physical_verification/design_manual/tables_clear/54_Electro-migration1_150.csv'
    )
    assert source['revision'] == (
        'gf180mcu-pdk de3240d7 '
        'sha256:de1989602a90b1f56b250ebe536c3e32062793ad97c602ca0e3092f1622dffb8'
    )
    for layer, _, _, width, *_ in _GF180:
        densities = (4.5, 2.2, 1.5) if layer == 'metal5' else (2.09, 1.0, 0.67)
        assert details['layers'][layer]['current_limits'] == [
            {
                'statistic': 'average',
                'measure': 'annotated',
                'value': pytest.approx(density / 1000),
                'unit': 'A/um',
                'temperature': {'relation': 'exact', 'celsius': temperature},
                'direction': 'unidirectional',
                'width': {'min': width, 'max': None},
                'source': 'manual_current',
            }
            for temperature, density in zip((85, 110, 125), densities)
        ]


@pytest.mark.parametrize('pdk,layers,pairs', [
    ('sky130', _SKY130, _SKY130_PAIRS), ('gf180mcu', _GF180, _GF180_PAIRS),
])
def test_shipped_pair_orientation(pdk, layers, pairs):
    for lower, upper, (area, lower_fringe, upper_fringe) in zip(layers, layers[1:], pairs):
        low = RoutingModel.from_pdk(pdk, lower[0], reference_layer=upper[0])
        high = RoutingModel.from_pdk(pdk, upper[0], reference_layer=lower[0])
        assert (low.layer, low.reference_layer) == (lower[0], upper[0])
        assert (high.layer, high.reference_layer) == (upper[0], lower[0])
        assert low.cap_area_per_um2 == high.cap_area_per_um2 == area
        assert low.cap_fringe_per_um == lower_fringe
        assert high.cap_fringe_per_um == upper_fringe


@pytest.mark.parametrize('pdk,reference,nonadjacent', [
    ('sky130', 'li1', 'met2'), ('gf180mcu', 'metal1', 'metal3'),
])
def test_shipped_pair_refusals(pdk, reference, nonadjacent):
    with pytest.raises(ValueError, match=f"no interlayer pair.*{nonadjacent!r}.*{reference!r}"):
        RoutingModel.from_pdk(pdk, nonadjacent, reference_layer=reference)
    with pytest.raises(ValueError, match=f"no interlayer pair.*{nonadjacent!r}.*{reference!r}"):
        RoutingModel.stack_from_pdk(pdk, reference_layer=reference)
    with pytest.raises(ValueError) as error:
        RoutingModel.from_pdk(pdk, reference, reference_layer=reference)
    assert str(error.value) == (
        f'RoutingModel: wire layer {reference!r} and reference layer {reference!r} '
        'must be different layers'
    )


@pytest.mark.slow
@pytest.mark.parametrize('name,layers,pairs', [
    pytest.param('sky130', _SKY130, _SKY130_PAIRS, marks=needs_pdk_named('sky130')),
    pytest.param('gf180mcu', _GF180, _GF180_PAIRS, marks=[
        needs_pdk_named('gf180mcu'), pytest.mark.requires_gf180,
    ]),
])
def test_shipped_values_match_installed_source(name, layers, pairs):
    from silk import load_pdk, settings

    details = load_pdk(name)._routing_details
    source = details['sources']['nominal_extract']
    assert [(pair['lower'], pair['upper']) for pair in details['interlayer']] == [
        (lower[0], upper[0]) for lower, upper in zip(layers, layers[1:])
    ]
    assert all(pair['source'] == 'nominal_extract' for pair in details['interlayer'])
    path = Path(settings.get('PDK_ROOT')) / details['stack'] / source['reference'].split()[0]
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if not source['revision'].endswith(f'sha256:{digest}'):
        pytest.skip('installed technology file differs from the pinned routing source')

    tech = content.decode()
    # Both resistance and capacitance have their own nominal variants block.
    nominal_blocks = re.findall(r'^variants \(\)[^\n]*\n(.*?)(?=^variants )', tech, re.M | re.S)
    nominal = '\n'.join(nominal_blocks)

    def coefficient(text, prefix, suffix=''):
        match = re.search(r'^[ \t]*' + prefix + r'\s+([\d.]+)' + suffix, text, re.M)
        assert match is not None, prefix
        # Source units are nm, mΩ/square, aF/µm² and aF/µm.
        return float(match[1]) / 1000

    for layer, selector, rule, *expected in layers:
        assert details['layers'][layer]['sheet_resistance']['source'] == 'nominal_extract'
        assert details['layers'][layer]['substrate']['source'] == 'nominal_extract'
        types, plane = selector.split()
        installed = (
            coefficient(tech, r'width\s+\S+', r'[^\n]*\(' + re.escape(rule) + r'\)'),
            coefficient(nominal, r'resist\s+' + re.escape(f'({types})/{plane}')),
            coefficient(nominal, r'defaultareacap\s+' + selector),
            coefficient(nominal, r'defaultperimeter\s+' + selector),
        )
        assert tuple(expected) == pytest.approx(installed)

    for lower, upper, expected in zip(layers, layers[1:], pairs):
        down = f'{upper[1]} {lower[1]}'
        up = f'{lower[1]} {upper[1]}'
        installed = (
            coefficient(nominal, r'defaultoverlap\s+' + down),
            coefficient(nominal, r'defaultsideoverlap\s+' + up),
            coefficient(nominal, r'defaultsideoverlap\s+' + down),
        )
        assert expected == pytest.approx(installed)


def test_unknown_layer_lists_choices_in_stack_order():
    assert RoutingModel.from_pdk('gf180mcu', 'metal2').layer == 'metal2'
    with pytest.raises(ValueError) as error:
        RoutingModel.from_pdk('gf180mcu', 'Metal2')
    assert str(error.value) == (
        "RoutingModel: unknown routing layer 'Metal2'. "
        "Available layers are ['metal1', 'metal2', 'metal3', 'metal4', 'metal5']."
    )


def test_file_identity_tracks_exact_bytes_without_changing_model_id(tmp_path):
    from copy import deepcopy
    import pickle

    from silk.layout.routing_model import _read_routing_details

    path = _write_routing(tmp_path / 'routing.yaml')
    original = path.read_bytes()
    first = RoutingModel._from_captured(_read_routing_details(path), 'first', None)
    revised = original + b'# private revision canary\r\n'
    path.write_bytes(revised)
    second = RoutingModel._from_captured(_read_routing_details(path), 'first', None)
    path.unlink()

    assert first.id == second.id
    assert first.routing_file_sha256 == hashlib.sha256(original).hexdigest()
    expected = hashlib.sha256(revised).hexdigest()
    for model in (second, deepcopy(second), pickle.loads(pickle.dumps(second))):
        assert model.routing_file_sha256 == expected
        assert expected not in repr(model)
    assert _default().routing_file_sha256 is None


@pytest.mark.parametrize('use_stack', [False, True])
def test_routing_file_current_density_sizes_wire(tmp_path, use_stack):
    from silk.layout.estimator import compute_scalars
    from silk.layout.matching import _CanonicalInputs
    from silk.pdk import BasePDK

    catalog = tmp_path / 'devices.yaml'
    catalog.write_text('{}')
    data = _routing_document()
    data['layers']['first']['j_max'] = 0.001
    path = _write_routing(tmp_path / 'routing.yaml', data)
    pdk = BasePDK(catalog, '/dev/null', pdk_name='sky130', routing_details=path)
    if use_stack:
        routing = RoutingModel.stack_from_pdk(pdk, reference_layer='second')
        first = routing['first']
        second = RoutingModel.stack_from_pdk(pdk)['second']
    else:
        first = routing = RoutingModel.from_pdk(pdk)
        second = RoutingModel.from_pdk(pdk, 'second')

    canon = _CanonicalInputs(length=10, fanout=2, classification=None, peak_current=0.01)
    assert compute_scalars(canon, routing)[0] == pytest.approx(10)
    assert first.j_max == pytest.approx(0.001)
    assert second.j_max is None
