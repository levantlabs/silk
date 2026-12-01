"""Single-layer routing models and validation of captured PDK routing data."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from hashlib import sha256
from math import isfinite
from typing import Dict, Optional, Union


def _is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


@dataclass(frozen=True, kw_only=True)
class RoutingModel:
    """Wire geometry, resistance and capacitance constants for a single layer.

    Capacitance uses independent area (fF/µm²) and fringe (fF/µm)
    coefficients. Widths and thickness are in µm, sheet resistance in
    Ω/square and the optional user peak-current rule j_max in A/µm.
    """

    sheet_resistance: float = field(repr=False)
    cap_area_per_um2: float = field(repr=False)
    cap_fringe_per_um: float = field(repr=False)
    min_width: float = field(repr=False)
    max_width: Optional[float] = field(default=None, repr=False)
    j_max: Optional[float] = field(default=None, repr=False)
    thickness: Optional[float] = field(default=None, repr=False)
    layer: Optional[str] = None
    reference_layer: Optional[str] = None
    _current_limits: tuple = field(default=(), repr=False)

    # File evidence is separate from numerical model equality and identity.
    routing_file_sha256: Optional[str] = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self.routing_file_sha256 is not None and not _is_sha256(self.routing_file_sha256):
            raise ValueError('RoutingModel: routing_file_sha256 must be a lowercase SHA-256 digest')
        for key in ('layer', 'reference_layer'):
            value = getattr(self, key)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f'RoutingModel: {key} must be a nonempty string')
        if self.layer is not None and self.layer == self.reference_layer:
            raise ValueError(
                f'RoutingModel: wire layer {self.layer!r} and reference layer '
                f'{self.reference_layer!r} must be different layers'
            )

        for key in ('sheet_resistance', 'min_width', 'max_width', 'j_max', 'thickness',
                    'cap_area_per_um2', 'cap_fringe_per_um'):
            value = getattr(self, key)
            if value is None and key in ('max_width', 'j_max', 'thickness'):
                continue
            minimum = 0 if key.startswith('cap_') else None
            try:
                valid = not isinstance(value, bool) and isfinite(value) and (
                    value >= minimum if minimum is not None else value > 0
                )
            except (TypeError, OverflowError):
                valid = False
            if not valid:
                bound = 'nonnegative' if minimum is not None else 'positive'
                raise ValueError(f'RoutingModel: {key} must be finite and {bound}')
        if self.max_width is not None and self.max_width < self.min_width:
            raise ValueError('RoutingModel: max_width must be at least min_width')

    @property
    def id(self) -> str:
        """Opaque deterministic identifier for the model's field values."""
        # Keep the established digest encoding for area-plus-fringe reports.
        # The second slot is reserved and always null.
        values = (
            self.sheet_resistance, None, self.j_max, self.min_width,
            self.max_width, self.thickness, self.cap_area_per_um2,
            self.cap_fringe_per_um, self.layer, self.reference_layer,
        )
        if self._current_limits:
            values += (self._current_limits,)
        return sha256(repr(values).encode('utf-8')).hexdigest()

    @staticmethod
    def _captured_routing(pdk):
        from silk.pdk import BasePDK, load_pdk

        if isinstance(pdk, str):
            pdk = load_pdk(pdk)
        if not isinstance(pdk, BasePDK):
            raise ValueError('RoutingModel: pass a registered PDK name or loaded PDK')
        if pdk._routing_details is None:
            raise ValueError(
                'RoutingModel: the PDK has no captured routing_details. Configure a '
                'sourced routing file or construct RoutingModel with your own coefficients.'
            )
        return pdk._routing_details

    @classmethod
    def _from_captured(cls, routing, layer, reference_layer):
        if layer not in routing['layers']:
            raise ValueError(
                f'RoutingModel: unknown routing layer {layer!r}. '
                f"Available layers are {routing['order']!r}."
            )
        entry = routing['layers'][layer]
        area = entry['substrate']['area']
        fringe = entry['substrate']['fringe']
        if reference_layer is not None:
            if layer == reference_layer:
                raise ValueError(
                    f'RoutingModel: wire layer {layer!r} and reference layer '
                    f'{reference_layer!r} must be different layers'
                )
            for pair in routing.get('interlayer', ()):
                if {pair['lower'], pair['upper']} == {layer, reference_layer}:
                    area = pair['area']
                    fringe = pair['fringe_lower_wire' if layer == pair['lower']
                                  else 'fringe_upper_wire']
                    break
            else:
                raise ValueError(f'RoutingModel: no interlayer pair for {layer!r} and {reference_layer!r}')
        limits = tuple(
            (row['statistic'], row['measure'], row['value'], row['unit'],
             row['temperature']['celsius'], row['direction'],
             row['width']['min'], row['width']['max'],
             tuple(routing['sources'][row['source']][key] for key in ('reference', 'revision')))
            for row in entry.get('current_limits', ())
        )
        return cls(
            sheet_resistance=entry['sheet_resistance']['value'],
            cap_area_per_um2=area, cap_fringe_per_um=fringe,
            min_width=entry['min_width'], max_width=entry.get('max_width'),
            j_max=entry.get('j_max'),
            thickness=entry.get('thickness'), layer=layer, reference_layer=reference_layer,
            _current_limits=limits, routing_file_sha256=routing.get('_file_sha256'),
        )

    @classmethod
    def from_pdk(cls, pdk, layer: Optional[str] = None, *,
                 reference_layer: Optional[str] = None) -> 'RoutingModel':
        """Build one layer from a loaded PDK or a registered PDK name.

        The default layer and substrate coefficients come from captured data.
        A reference layer selects the corresponding interlayer pair.
        """
        routing = cls._captured_routing(pdk)
        layer = routing['default_layer'] if layer is None else layer
        return cls._from_captured(routing, layer, reference_layer)

    @classmethod
    def stack_from_pdk(cls, pdk, *, reference_layer: Optional[str] = None
                       ) -> Dict[str, 'RoutingModel']:
        """Build an ordered stack, excluding any selected reference layer."""
        routing = cls._captured_routing(pdk)
        if reference_layer is not None and reference_layer not in routing['layers']:
            raise ValueError(f'RoutingModel: unknown reference layer {reference_layer!r}')
        layers = [layer for layer in routing['order'] if layer != reference_layer]
        if not layers:
            raise ValueError('RoutingModel: no wire layers remain after excluding the reference')
        return {layer: cls._from_captured(routing, layer, reference_layer)
                for layer in layers}


#: Type accepted wherever a caller may pass either one layer or an ordered
#: stack of layers (dict of layer-name -> RoutingModel, lowest first, or a
#: plain sequence in the same order). See ``silk.layout.estimator``.
RoutingModelOrStack = Union[RoutingModel, Dict[str, RoutingModel], tuple, list]


def _read_routing_details(path):
    """Read a versioned routing file and return validated, private data."""
    import math
    import os

    import yaml

    from silk.exceptions import PDKError
    from silk.pdk.basepdk import _StrictSafeLoader

    try:
        path = os.fspath(path)
    except TypeError:
        path = None
    if not isinstance(path, str) or not path:
        raise PDKError('routing_details: expected a file path')

    basename = path.replace('\\', '/').rsplit('/', 1)[-1]
    basename = re.sub(r'[^a-zA-Z0-9_.-]', '?', basename) or '<unnamed>'

    def fail(field, reason):
        raise PDKError(f'routing_details {basename}: {field}: {reason}')

    try:
        with open(path, 'rb') as stream:
            content = stream.read()
        file_digest = sha256(content).hexdigest()
        data = yaml.load(content.decode('utf-8'), Loader=_StrictSafeLoader)
    except OSError:
        reason = 'cannot read file'
    except UnicodeDecodeError:
        reason = 'invalid UTF-8'
    except (yaml.YAMLError, ValueError, OverflowError, RecursionError):
        reason = 'invalid YAML or duplicate mapping key'
    else:
        reason = None
    if reason:
        fail('document', reason)

    def mapping(value, field, required, optional=()):
        if not isinstance(value, dict):
            fail(field, 'expected a mapping')
        if value.keys() - set(required) - set(optional):
            fail(field, 'unsupported key')
        for key in required:
            if key not in value:
                fail(f'{field}.{key}', 'required field missing')

    def text(value, field):
        if not isinstance(value, str) or not value.strip():
            fail(field, 'expected a nonempty string')

    def number(value, field, *, positive=False, signed=False):
        try:
            valid = type(value) in (int, float) and math.isfinite(value)
        except OverflowError:
            valid = False
        if not valid or (not signed and (value <= 0 if positive else value < 0)):
            bound = '' if signed else ' positive' if positive else ' nonnegative'
            fail(field, f'expected a finite{bound} number')

    mapping(data, 'document',
            ('version', 'stack', 'units', 'sources', 'order', 'default_layer', 'layers'),
            ('interlayer',))
    if type(data['version']) is not int or data['version'] != 1:
        fail('version', 'expected version 1')
    text(data['stack'], 'stack')
    units = {'length': 'um', 'capacitance': 'fF', 'resistance': 'ohm', 'current': 'A'}
    mapping(data['units'], 'units', units)
    for key, unit in units.items():
        if data['units'][key] != unit:
            fail(f'units.{key}', 'unexpected unit')

    sources = data['sources']
    if not isinstance(sources, dict) or not sources:
        fail('sources', 'expected a nonempty mapping')
    for name, source in sources.items():
        text(name, 'sources')
        mapping(source, 'sources entry', ('reference', 'revision'))
        for key in ('reference', 'revision'):
            text(source[key], f'sources entry.{key}')

    def source_reference(value, field):
        text(value, field)
        if value not in sources:
            fail(field, 'unknown source')

    def validate_current_limits(rows, field):
        if not isinstance(rows, list):
            fail(field, 'expected a list')
        for index, row in enumerate(rows):
            path = f'{field}[{index}]'
            mapping(row, path, ('statistic', 'measure', 'value', 'unit',
                                'temperature', 'direction', 'width', 'source'))
            if row['statistic'] not in ('average', 'rms', 'peak'):
                fail(f'{path}.statistic', 'unsupported statistic')
            if (row['measure'] != 'annotated' and
                    (row['measure'], row['statistic'], row['direction']) !=
                    ('directional_average', 'average', 'bidirectional')):
                fail(f'{path}.measure', 'unsupported measure for statistic and direction')
            if row['unit'] not in ('A', 'A/um'):
                fail(f'{path}.unit', 'unexpected unit')
            number(row['value'], f'{path}.value', positive=True)
            temperature = row['temperature']
            mapping(temperature, f'{path}.temperature', ('relation', 'celsius'))
            if temperature['relation'] != 'exact':
                fail(f'{path}.temperature.relation', 'unsupported relation')
            number(temperature['celsius'], f'{path}.temperature.celsius', signed=True)
            if row['direction'] not in (None, 'unidirectional', 'bidirectional'):
                fail(f'{path}.direction', 'unsupported direction')
            width = row['width']
            mapping(width, f'{path}.width', ('min', 'max'))
            number(width['min'], f'{path}.width.min', positive=True)
            if width['max'] is not None:
                number(width['max'], f'{path}.width.max', positive=True)
                if width['max'] < width['min']:
                    fail(f'{path}.width.max', 'must be at least width.min')
            source_reference(row['source'], f'{path}.source')

    layers = data['layers']
    order = data['order']
    if not isinstance(layers, dict) or not layers:
        fail('layers', 'expected a nonempty mapping')
    if not isinstance(order, list):
        fail('order', 'expected a list')
    for name in order:
        text(name, 'order')
    if len(order) != len(layers) or set(order) != layers.keys():
        fail('order', 'must list every layer exactly once')
    default = data['default_layer']
    text(default, 'default_layer')
    if default not in layers:
        fail('default_layer', 'unknown layer')

    for index, name in enumerate(order):
        field = f'layers[{index}]'
        layer = layers[name]
        mapping(layer, field, ('min_width', 'sheet_resistance', 'substrate'),
                ('max_width', 'thickness', 'j_max', 'current_limits'))
        number(layer['min_width'], f'{field}.min_width', positive=True)
        for key in ('max_width', 'thickness', 'j_max'):
            if key in layer:
                number(layer[key], f'{field}.{key}', positive=True)
        if 'max_width' in layer and layer['max_width'] < layer['min_width']:
            fail(f'{field}.max_width', 'must be at least min_width')

        sheet = layer['sheet_resistance']
        mapping(sheet, f'{field}.sheet_resistance', ('value', 'source'))
        number(sheet['value'], f'{field}.sheet_resistance.value', positive=True)
        source_reference(sheet['source'], f'{field}.sheet_resistance.source')
        substrate = layer['substrate']
        mapping(substrate, f'{field}.substrate', ('area', 'fringe', 'source'))
        for key in ('area', 'fringe'):
            number(substrate[key], f'{field}.substrate.{key}')
        source_reference(substrate['source'], f'{field}.substrate.source')
        validate_current_limits(layer.get('current_limits', []), f'{field}.current_limits')

    pairs = data.get('interlayer', [])
    if not isinstance(pairs, list):
        fail('interlayer', 'expected a list')
    positions = {name: index for index, name in enumerate(order)}
    seen = set()
    for index, pair in enumerate(pairs):
        field = f'interlayer[{index}]'
        coefficients = ('area', 'fringe_lower_wire', 'fringe_upper_wire')
        mapping(pair, field, ('lower', 'upper', 'source', 'geometry', *coefficients))
        for key in ('lower', 'upper'):
            text(pair[key], f'{field}.{key}')
            if pair[key] not in positions:
                fail(f'{field}.{key}', 'unknown layer')
        lower, upper = pair['lower'], pair['upper']
        if positions[lower] >= positions[upper]:
            fail(field, 'lower must precede upper in order')
        if (lower, upper) in seen:
            fail(field, 'duplicate pair')
        seen.add((lower, upper))
        if pair['geometry'] != 'narrow_wire_facing_broad_conductor':
            fail(f'{field}.geometry', 'unsupported geometry')
        for key in coefficients:
            number(pair[key], f'{field}.{key}')
        source_reference(pair['source'], f'{field}.source')

    # Rebuild each occurrence separately so YAML aliases do not share mutable
    # dictionaries or lists in the captured data.
    def copy_tree(value):
        if isinstance(value, dict):
            return {key: copy_tree(item) for key, item in value.items()}
        if isinstance(value, list):
            return [copy_tree(item) for item in value]
        return value

    return {**copy_tree(data), '_file_sha256': file_digest}
