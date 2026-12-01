"""silk.layout.estimator — LayoutEstimate dataclasses, compute_scalars, estimate_layout.

Public API (consumed by silk/layout/__init__.py):
    LayoutEstimate, NetLayout, DeviceLayout, LayoutWarning (re-exported from _types)
    estimate_layout, capture_layout
    compute_scalars (also used by tests directly)
    default_escalation_rule (overridable layer-escalation default)
"""
from __future__ import annotations

import json
import time
from copy import copy
from math import inf, isfinite, nextafter
from numbers import Real
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from types import SimpleNamespace
from typing import Dict, Optional, Tuple, TYPE_CHECKING

from silk._json_codec import encode_json
from silk.layout._types import LayoutWarning  # re-export
from silk.layout.area_model import DEFAULT_PACKING_FACTOR, DEFAULT_ROUTING_OVERHEAD
from silk.layout.parasitics import (
    _authored_structure_identity, _injection_only_nets, _is_owned_pin, _owned_names,
)
from silk.layout.routing_model import RoutingModel

if TYPE_CHECKING:
    from silk.circuit.modules import Module
    from silk.layout.routing_model import RoutingModelOrStack
    from silk.layout.matching import _CanonicalInputs


# ---------------------------------------------------------------------------
# Sub-dataclasses
# ---------------------------------------------------------------------------

# ``NetLayout.c`` is in femtofarads;
# ``silk.elements.passives.Capacitor`` takes farads. The one fF->F conversion
# site in silk (AUDIT-02 row 27) — exposed as ``NetLayout.c_farads`` so
# ``silk/layout/parasitics.py`` no longer converts fF itself (TASK-25).
_FF_TO_F = 1e-15


@dataclass(frozen=True)
class NetLayout:
    """Immutable per-net layout scalars for one estimation run.

    Fields
    ------
    length : float
        Statistical wire length in μm.
    width : float
        Estimated single-wire width in μm on the selected layer. It may be
        sized from qualified current limits or from an explicit peak rule. When the
        current-based requirement exceeds ``max_width`` this is the capped
        value, not a width guaranteed sufficient for the current — see the
        run's ``'required_width_exceeds_max'`` warning.
    r : float
        Estimated strip resistance in Ω.
    c : float
        Estimated total wire capacitance in fF.
    equivalence_class : str or None
        Synthetic class_id when this net is in a size-≥2 matched class;
        None for singleton (unmatched) nets.
    """
    length: float
    width:  float
    r:      float
    c:      float
    equivalence_class: Optional[str]
    c_area: Optional[float] = None
    c_fringe: Optional[float] = None
    layer: Optional[str] = None
    reference_layer: Optional[str] = None
    current_checks_run: Tuple[str, ...] = ()
    current_governing_check: Optional[str] = None
    current_unavailable_checks: Tuple[str, ...] = ()

    @property
    def c_farads(self) -> float:
        """``c`` (femtofarads) converted to farads — the unit
        ``silk.elements.passives.Capacitor`` takes. The sole fF->F accessor;
        callers should read this instead of multiplying ``c`` themselves."""
        return self.c * _FF_TO_F


@dataclass(frozen=True)
class DeviceLayout:
    """Immutable per-device layout scalars for one estimation run."""
    area: float   # μm²


@dataclass(frozen=True)
class LayoutEstimate:
    """Immutable snapshot of a layout estimation run.

    Returned by both ``estimate_layout`` (after computation) and
    ``capture_layout`` (reading current Net/device/Module state without
    recomputing). Holds the complete per-object numbers plus run metadata
    and warnings.

    Fields
    ------
    computation_mode : str
        ``'statistical'`` (Phase 1) | ``'single_placement'`` | ``'best_of_n'`` | ``'captured'``.
    routing_model_id : str
        Stable id of the RoutingModel used (from RoutingModel.id).
    timestamp : float
        Seconds since epoch when this estimate was produced.
    nets : dict
        ``{net_name: NetLayout}`` for every net in the module.
    devices : dict
        ``{instance_name: DeviceLayout}`` for every device in elem_dict.
    bounding_box : (float, float)
        Module bounding box (width_μm, height_μm).
    equivalence_classes : dict
        ``{class_id: (net_name, ...)}`` — only size-≥2 classes (matched pairs).
    warnings : tuple of LayoutWarning
        Run-scoped warnings. Empty tuple when there are no issues.
    packing_factor : float or None
        Explicit manual multiplier for ``W·L·M``. None for PDK-based estimates
        and snapshots without an estimate record.
    area_basis : str or None
        'pdk' for automatic sizing, 'manual' for a packing override, or
        None when the estimate's origin is unavailable.
    child_footprints : dict
        Direct child instance names mapped to ``(area_um2, source)``; source
        is ``estimated``, ``fixed``, ``reused`` or ``placeholder``. Captured
        estimates default to an empty dictionary.
    routing_overhead : float or None
        The module-level routing multiplier this run used (default 2.0);
        ``None`` for a captured estimate.
    structure_scheme, structure_hash : str or None
        Scheme and fingerprint of the authored design at estimation time.
    routing_files : list of dict or None
        Distinct routing origins with model IDs, file digests and layer
        selectors. Historical and captured estimates can have unknown origins.
    """
    computation_mode: str
    routing_model_id: str
    timestamp: float
    nets: Dict[str, NetLayout]
    devices: Dict[str, DeviceLayout]
    bounding_box: Tuple[float, float]
    equivalence_classes: Dict[str, Tuple[str, ...]]
    warnings: Tuple[LayoutWarning, ...]
    packing_factor: Optional[float] = None
    routing_overhead: Optional[float] = None
    child_footprints: Dict[str, Tuple[float, str]] = field(default_factory=dict)
    return_net: Optional[str] = None
    capacitance_basis: Optional[str] = None
    current_statistic: Optional[str] = None
    current_temperature: Optional[float] = None
    current_direction: Optional[str] = None
    structure_scheme: Optional[str] = None
    structure_hash: Optional[str] = None
    routing_files: Optional[list[dict[str, Optional[str]]]] = None
    area_basis: Optional[str] = None

    def digest(self) -> str:
        """Content digest of the estimate and its evidence, excluding collection time."""
        from silk.circuit._spec_report_json import plain_data

        payload = asdict(self)
        del payload['timestamp']
        if self.area_basis is None:
            del payload['area_basis']
        record = plain_data({'scheme': 'silk.layout-estimate/v1', 'estimate': payload})
        encoded = json.dumps(
            encode_json(record),
            sort_keys=True, separators=(',', ':'), allow_nan=False,
        )
        return sha256(encoded.encode('utf-8')).hexdigest()


_AREA_PLUS_FRINGE = 'area_plus_fringe'


def _design_nets(module):
    """Read schematic connectivity without the pins and nets owned by injection."""
    recorded_passives, recorded_nets = getattr(module, '_parasitic_ownership', ({}, {}))
    passives = _owned_names(module.passives_dict, recorded_passives)
    synthetic = _injection_only_nets(module, recorded_nets, passives)
    if not passives and not synthetic:
        return module.net_dict

    nets = {}
    for name, net in module.net_dict.items():
        if name in synthetic:
            continue
        pins = [pin for pin in net.pins if not _is_owned_pin(pin, passives)]
        if len(pins) != len(net.pins):
            net = copy(net)
            net.pins = pins
        nets[name] = net
    return nets


def _resolve_reference(module, name, *, operation, declared=None):
    from silk.exceptions import UndeclaredNetError

    if isinstance(name, str) and name == '0':
        return name
    if declared is None:
        declared = {net.casefold(): net for net in module.net_dict}
        for port in module.pin_list or ():
            declared.setdefault(port.casefold(), port)
    if isinstance(name, str) and name.casefold() in declared:
        return declared[name.casefold()]
    raise UndeclaredNetError(
        f'{operation}: net {name!r} is not declared in the module; '
        "pass a declared local net or port, or explicit global '0'."
    )


def _missing_reference(module):
    from silk.circuit.modules_results import _device_polarity
    from silk.layout.matching import _dev_pin_names, _dev_pin_net

    candidates = set()
    for entry in module.elem_dict.values():
        device = entry['device']
        if _device_polarity(device) != 'n':
            continue
        pins = getattr(device, 'pin_list', {})
        for key in _dev_pin_names(device):
            role = getattr(pins.get(key), 'net_name', None) or ''
            if key.casefold() not in ('b', 'bulk', 'body') and role.casefold() not in ('bulk', 'body'):
                continue
            name = _dev_pin_net(device, key)
            if name is not None:
                candidates.add(_resolve_reference(module, name, operation='estimate_layout'))
    prefix = 'estimate_layout: return_net is required for wire capacitance.'
    if len(candidates) == 1:
        name, = candidates
        raise ValueError(
            f'{prefix} Net {name!r} connects the n-channel device body pins in this module; '
            f'pass return_net={name!r} if it is the intended reference.'
        )
    raise ValueError(
        f'{prefix} No unique body-connected reference net was found; '
        'pass a declared local net or port explicitly.'
    )



# ---------------------------------------------------------------------------
# layer-escalation stack (TASK-25) — normalization, default rule, ids
# ---------------------------------------------------------------------------

def _stack_layers(routing_model: 'RoutingModelOrStack') -> Tuple[RoutingModel, ...]:
    """Normalize the ``routing_model`` argument to an ordered tuple of
    ``RoutingModel``, lowest layer first.

    Accepts a single ``RoutingModel`` (Phase-1 shape, unchanged), a
    ``dict[str, RoutingModel]`` (e.g. from ``RoutingModel.stack_from_pdk``,
    insertion order = escalation order), or a plain sequence of
    ``RoutingModel`` in escalation order.
    """
    if isinstance(routing_model, RoutingModel):
        return (routing_model,)
    if isinstance(routing_model, dict):
        layers = tuple(routing_model.values())
    else:
        layers = tuple(routing_model)
    if not layers:
        raise ValueError('routing_model: empty stack — need at least one layer')
    for layer in layers:
        if not isinstance(layer, RoutingModel):
            raise TypeError(
                f'routing_model: every stack entry must be a RoutingModel, '
                f'got {type(layer).__name__}')
    return layers


def _routing_model_id(routing_model: 'RoutingModelOrStack') -> str:
    """Stable id for provenance on ``LayoutEstimate.routing_model_id`` —
    a single layer's own ``.id`` unchanged, or each stack layer's id joined
    with ``;`` in escalation order for a multi-layer stack."""
    if isinstance(routing_model, RoutingModel):
        return routing_model.id
    return ';'.join(layer.id for layer in _stack_layers(routing_model))


def _routing_file_records(models):
    """Collect distinct model origins while leaving model sequence to the composite ID."""
    keys = ('routing_model_id', 'file_sha256', 'layer', 'reference_layer')
    origins = {(model.id, model.routing_file_sha256, model.layer, model.reference_layer)
               for model in models}
    return [dict(zip(keys, origin))
            for origin in sorted(origins, key=lambda row: tuple(value or '' for value in row))]


def default_escalation_rule(
    peak_current: Optional[float],
    stack: Tuple[RoutingModel, ...],
) -> RoutingModel:
    """Default layer-escalation rule: skip a layer only when even its own
    minimum-width wire would violate its own EM limit.

    A layer is skipped in favour of the next one when ``peak_current``
    exceeds what that layer's ``min_width`` wire can carry at ``j_max``
    (``min_width * j_max``). The last layer in *stack*
    is always the eventual fallback (its own ``max_width`` clamp in
    ``compute_scalars`` behaves exactly as Phase 1 did for a single-layer
    stack, escalated or not).

    ``peak_current is None`` (a partial net) returns the lowest (first)
    layer, unescalated — matching ``compute_scalars``'s own min-width
    fallback for a net with no current annotation.
    """
    if peak_current is None or len(stack) == 1:
        return stack[0]
    current = abs(peak_current)
    for layer in stack[:-1]:
        if layer.j_max is None or current <= layer.min_width * layer.j_max:
            return layer
    return stack[-1]


# ---------------------------------------------------------------------------
# compute_scalars
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _SizingResult:
    """Internal: everything ``compute_scalars`` computes, plus the chosen
    layer and pre-clamp required width — needed by ``estimate_layout`` to
    build a width-cap warning without re-running ``escalation_rule`` or
    re-implementing ``W = I / j_max``."""
    width: float
    r: float
    c: float
    c_area: float
    c_fringe: float
    layer: RoutingModel
    required_width: Optional[float]   # pre-clamp W=I/j_max; None if no current data


def _size_class(
    canon: '_CanonicalInputs',
    routing_model: 'RoutingModelOrStack',
    escalation_rule,
) -> _SizingResult:
    """Shared arithmetic behind ``compute_scalars`` and ``estimate_layout``'s
    width-cap warning — the single place layer selection and W=I/j_max live."""
    if isinstance(routing_model, RoutingModel):
        layer = routing_model
    else:
        stack = _stack_layers(routing_model)
        layer = escalation_rule(canon.peak_current, stack)
        if not isinstance(layer, RoutingModel):
            raise TypeError('escalation_rule must return a RoutingModel')

    required_width = None
    width = layer.min_width
    if canon.peak_current is not None and layer.j_max is not None:
        required_width = canon.peak_current / layer.j_max
        if not isfinite(required_width):
            raise ValueError('estimate_layout: peak current must produce a finite required width')
        limited_width = required_width
        if layer.max_width is not None:
            limited_width = min(layer.max_width, required_width)
        width = max(layer.min_width, limited_width)

    return _price_wire(canon.length, width, layer, required_width)


def _price_wire(length, width, layer, required_width):
    r = length * layer.sheet_resistance / width
    c_area = layer.cap_area_per_um2 * (length * width)
    c_fringe = layer.cap_fringe_per_um * (2 * (length + width))
    c = c_area + c_fringe
    if not all(isfinite(x) and x >= 0 for x in (length, width, r, c_area, c_fringe, c)):
        raise ValueError('estimate_layout: wire geometry and parasitics must be finite and nonnegative')

    return _SizingResult(width, r, c, c_area, c_fringe, layer, required_width)


_CURRENT_ATTRIBUTES = {'average': 'avg_current', 'rms': 'rms_current',
                       'peak': 'peak_current'}


def _active_requirement(rules, width):
    """The tightest applicable requirement at this width, if there is one."""
    return max((required for required, low, high in rules
                if low <= width and (high is None or width <= high)), default=None)


def _width_candidates(rules, floor):
    # A solution can first appear at a domain start, at a requirement, or
    # immediately above an inclusive domain end where a stricter rule expires.
    candidates = {floor}
    for required, low, high in rules:
        candidates.update((low, required))
        if high is not None:
            candidates.add(nextafter(high, inf))
    return sorted(width for width in candidates if isfinite(width) and width >= floor)


_QUALIFICATION_REASONS = {
    'measure': 'the applicable current measure is unsupported by net annotations',
    'temperature_missing': 'current_temperature is missing',
    'temperature_mismatch': 'current_temperature does not match an applicable annotated rule',
    'direction_missing': 'current_direction is missing',
    'direction_mismatch': 'current_direction does not match an applicable annotated rule',
    'current': 'annotated current evidence is absent or nonfinite',
    'width': 'no applicable width domain qualifies',
}

_AMMETER_GUIDANCE = (
    ' For incomplete MOS terminal capture, rerun the transient with '
    'terminal_current_method="ammeter_wrapper", then annotate_currents().'
)


def _current_rule_rejection(measure, temperature, direction, deg, flow, current):
    if measure != 'annotated':
        return 'measure'
    if deg != temperature:
        return 'temperature_missing' if temperature is None else 'temperature_mismatch'
    if flow is not None and flow != direction:
        return 'direction_missing' if direction is None else 'direction_mismatch'
    if current is None or not isfinite(current):
        return 'current'
    return None


def _unavailable_current_detail(layer, statistic, temperature, direction, net, is_port):
    current = getattr(net, _CURRENT_ATTRIBUTES[statistic])
    rejections = {
        _current_rule_rejection(measure, temperature, direction, deg, flow, current)
        for stat, measure, _, _, deg, flow, *_ in layer._current_limits
        if stat == statistic
    }
    if not rejections:
        return f'{statistic} current check unavailable: no {statistic} current limit on the selected layer.'
    prefix = f'{statistic} current check unavailable on the selected layer because '
    # A rule passed the evidence and condition checks, so coverage can only
    # have failed at width qualification.
    if None in rejections:
        return prefix + _QUALIFICATION_REASONS['width'] + '.'
    if 'current' in rejections:
        detail = prefix + _QUALIFICATION_REASONS['current'] + '.'
        if is_port:
            return detail + ' Port nets are not annotated with net current aggregates.'
        return detail + _AMMETER_GUIDANCE
    causes = ', '.join(message for key, message in _QUALIFICATION_REASONS.items()
                       if key in rejections)
    return f'{prefix}{causes}.'


def _qualified_layer(layer, statistics, temperature, direction, members, reasons):
    """Collect applicable rules and find the first width satisfying the class."""
    per_net = {}
    independent_widths = []
    domain_shortfall = False
    for net in members:
        checks = {}
        for statistic, measure, limit, unit, deg, flow, low, high, _ in layer._current_limits:
            if statistic not in statistics:
                continue
            current = getattr(net, _CURRENT_ATTRIBUTES[statistic])
            rejection = _current_rule_rejection(measure, temperature, direction, deg, flow, current)
            if rejection is not None:
                reasons.add(rejection)
                continue
            required = abs(current) / limit if unit == 'A/um' else (
                0.0 if abs(current) <= limit else inf)
            checks.setdefault(statistic, []).append((required, low, high))
        feasible = {}
        for statistic, rules in checks.items():
            for width in _width_candidates(rules, layer.min_width):
                required = _active_requirement(rules, width)
                if required is not None and required <= width:
                    feasible[statistic] = (width, rules)
                    independent_widths.append(width)
                    break
            else:
                domain_shortfall = True
                reasons.add('width')
        per_net[net.name] = feasible

    groups = [rules for checks in per_net.values() for _, rules in checks.values()]
    floor = max(independent_widths, default=layer.min_width)
    for width in _width_candidates((row for rules in groups for row in rules), floor):
        if all(required is not None and required <= width
               for required in (_active_requirement(rules, width) for rules in groups)):
            return width, per_net, domain_shortfall
    reasons.add('width')
    return floor, per_net, True


def _size_qualified(canon, layers, statistics, temperature, direction, members, reasons):
    """Choose the first layer with qualified checks that fit its width cap."""
    fallback = None
    for layer in layers:
        required, checks, domain_shortfall = _qualified_layer(
            layer, statistics, temperature, direction, members, reasons)
        has_checks = any(checks.values())
        capped = layer.max_width is not None and required > layer.max_width
        if has_checks:
            fallback = layer, required, checks, capped
            if not capped and not domain_shortfall:
                break
    if fallback is None:
        layer = layers[0]
        return _price_wire(canon.length, layer.min_width, layer, None), {}, False
    layer, required, checks, capped = fallback
    width = layer.max_width if capped else required
    coverage = {}
    for net in members:
        performed = {}
        for statistic, (qualified_width, rules) in checks[net.name].items():
            at_requirement = _active_requirement(rules, required)
            at_width = _active_requirement(rules, width)
            if (at_requirement is not None and at_requirement <= required
                    and at_width is not None):
                performed[statistic] = max(qualified_width, at_requirement, at_width)
            else:
                reasons.add('width')
        coverage[net.name] = performed
    return _price_wire(canon.length, width, layer, required), coverage, capped


def compute_scalars(
    canon: '_CanonicalInputs',
    routing_model: 'RoutingModelOrStack',
    *,
    escalation_rule=default_escalation_rule,
) -> Tuple[float, float, float]:
    """Compute (width, r, c) from canonical inputs and a RoutingModel.

    Parameters
    ----------
    canon : _CanonicalInputs
        Aggregated inputs for one equivalence class (from matching.py).
    routing_model : RoutingModel or sequence of RoutingModel
        A single layer or an ordered stack of layers for escalation.
        Supply a stack as a dict keyed by layer name or a sequence, lowest
        layer first.
    escalation_rule : callable, optional
        ``(peak_current, stack_of_RoutingModel) -> RoutingModel``. Called
        for a stack to select its layer. A single ``RoutingModel`` supplies
        the layer directly. Defaults to ``default_escalation_rule``.

    Returns
    -------
    (width_um, r_ohm, c_fF)
        Priced on whichever layer was chosen (the escalated layer, for a
        net that triggered escalation). When the current-based requirement
        exceeds the chosen layer's ``max_width``, ``width`` is the capped
        single-wire value — see ``estimate_layout``'s
        ``'required_width_exceeds_max'`` warning for that condition.
    """
    result = _size_class(canon, routing_model, escalation_rule)
    return result.width, result.r, result.c


# ---------------------------------------------------------------------------
# estimate_layout orchestrator
# ---------------------------------------------------------------------------

def _stage_footprints(module, packing_factor, routing_overhead, pdk, children,
                      warnings):
    """Plan footprints by object identity without modifying the circuit graph."""
    from silk.circuit.ports import ElementType
    from silk.elements._pdk_emission import emission_spec
    from silk.exceptions import CircuitError
    from silk.layout.area_model import (
        _bounding_box_from_areas, _validate_bounding_box, _get_wlm_um,
        _check_positive_finite,
        compute_entry_area)

    active = set()
    completed = {}
    writes = []

    def visit(mod, path, local_pdk, *, root=False):
        key = id(mod)
        if key in active:
            raise CircuitError(f'Layout child module cycle at {path}')
        if key in completed:
            return completed[key]
        active.add(key)
        fixed = getattr(mod, '_layout_footprint_fixed', False)
        if fixed or (not root and getattr(mod, 'bounding_box', None) is not None):
            _validate_bounding_box(mod.bounding_box)
        # A fixed descendant is opaque. A fixed root still sizes its own nets
        # and records the areas of its direct entries.
        if fixed and not root:
            result = (mod.bounding_box, {}, {}, True)
        else:
            areas = {}
            provenance = {}
            has_geometry = False
            for name, entry in mod.elem_dict.items():
                dev = entry['device']
                if entry.get('type') == ElementType.MODULE:
                    child_path = f'{path}.{name}'
                    child_fixed = getattr(dev, '_layout_footprint_fixed', False)
                    if children == 'estimate':
                        box, _, _, geometry = visit(
                            dev, child_path, getattr(dev, 'pdk_details', None))
                        area = _validate_bounding_box(box)[1]
                        source = 'fixed' if child_fixed else 'estimated'
                        if not geometry:
                            warnings.append(LayoutWarning(
                                net_name=None, reason='child_has_no_geometry',
                                severity='warn', detail=f"Child '{child_path}' has no device geometry."))
                        has_geometry |= geometry
                    else:
                        area = compute_entry_area(entry, packing_factor, pdk=local_pdk)
                        source = ('fixed' if child_fixed else 'placeholder'
                                  if getattr(dev, 'bounding_box', None) is None else 'reused')
                        if source == 'placeholder':
                            warnings.append(LayoutWarning(
                                net_name=None, reason='child_footprint_missing',
                                severity='warn', detail=f"Child '{child_path}' has no footprint; using 1 µm² placeholder."))
                    provenance[name] = (area, source)
                else:
                    area = compute_entry_area(entry, packing_factor, pdk=local_pdk, instance=name)
                    if children == 'estimate':
                        # A MOS area only succeeds with usable channel geometry,
                        # including numeric SPICE tokens and MOS capacitor aliases.
                        has_geometry |= (emission_spec(dev).get('mos_derived', False)
                                         or _get_wlm_um(dev, local_pdk)[0] is not None)
                areas[name] = _check_positive_finite(f'Entry {path}.{name} area', area)
            box = (mod.bounding_box if fixed else
                   _bounding_box_from_areas(areas.values(), routing_overhead))
            result = (box, areas, provenance, has_geometry or fixed)
        active.remove(key)
        completed[key] = result
        if not root:
            writes.append((mod, result[0]))
        return result

    result = visit(module, getattr(module, 'module_name', None) or '<root>', pdk, root=True)
    return result, writes


def estimate_layout(
    module: 'Module',
    routing_model: 'RoutingModelOrStack',
    pdk=None,
    *,
    packing_factor: Optional[float] = DEFAULT_PACKING_FACTOR,
    routing_overhead: float = DEFAULT_ROUTING_OVERHEAD,
    escalation_rule=default_escalation_rule,
    children: str = 'reuse',
    return_net: Optional[str] = None,
    current_statistic: Optional[str] = None,
    current_temperature: Optional[float] = None,
    current_direction: Optional[str] = None,
) -> LayoutEstimate:
    """Populate per-net / per-device / per-module layout estimates.

    Mutates ``module`` (writes to Net, AnalogElement, and Module fields) and
    returns an immutable ``LayoutEstimate`` describing the run.

    Statistical wire lengths determine strip resistance and wire capacitance.
    Area-plus-fringe models require a declared return net or explicit '0'.

    Child modules reuse stored boxes by default (``children='reuse'``), with
    a warning for each missing 1 µm² placeholder. ``children='estimate'``
    computes descendant footprints bottom-up, once per module object, using
    each child's PDK and this call's heuristics. Child nets are untouched.
    Placements reference the live child module. Estimating or setting the
    original child's footprint changes the footprint read through those
    placements. Fixed footprints set by ``set_footprint`` are preserved.
    Fixed children are opaque leaves.
    Cycles raise CircuitError with the instance path. All computation and
    validation finish before any estimates are written.

    Parameters
    ----------
    module : Module
        The module to estimate. Must have elem_dict and net_dict populated.
    routing_model : RoutingModel or sequence of RoutingModel
        Metal-stack constants for wire sizing: either one layer (Phase-1
        shape — construct directly, or ``RoutingModel.from_pdk(pdk)``) or an
        ordered multi-layer stack to escalate across (``dict[name,
        RoutingModel]`` — e.g. ``RoutingModel.stack_from_pdk(pdk)`` — or a
        plain sequence, lowest layer first). See ``escalation_rule``.
    pdk : BasePDK, optional
        The PDK whose unit declarations resolve device geometry. Defaults to
        ``module.pdk_details``. Device W/L are read in canonical micrometres
        through :func:`silk.pdk.basepdk.device_geometry_um <silk.pdk.device_geometry_um>` — the PDK layer
        is the only place units are interpreted.
    packing_factor : float or None, optional
        Default None uses each MOS device's contacted-core catalog rule.
        A finite positive number requests the manual W·L·M × factor
        calculation. Existing child footprints keep their recorded area.
    routing_overhead : float, optional
        Module-level multiplier over summed local device and child-block
        footprints for routing channels and isolation, additional to overhead
        already included in child boxes. Default 2.0 (also
        ``inspect.signature``'s reported default). Same validation,
        ``None``-means-default, and provenance rules as ``packing_factor``.
    children : {'reuse', 'estimate'}
        Reuse stored child footprints (default), or estimate descendant
        footprints without touching child nets. See the hierarchy rules above.
    return_net : str
        Required. Pass a declared net or port,
        or explicit global ground ('0').
    escalation_rule : callable, optional
        ``(peak_current, stack_of_RoutingModel) -> RoutingModel``. Only
        consulted when *routing_model* is a multi-layer stack; a
        single ``RoutingModel`` always prices every net on that one layer,
        identically to before this parameter existed. Default:
        ``default_escalation_rule`` — escalate past a layer only when
        ``peak_current`` would violate EM even at that layer's own
        ``min_width``.

    current_statistic : str or None
        Enable qualified sizing with 'worst', 'average', 'rms', or 'peak'.
        'worst' takes the widest requirement supported by available evidence.
    current_temperature : float or None
        Caller-asserted junction temperature in degrees Celsius.
    current_direction : str or None
        Caller-asserted 'unidirectional' or 'bidirectional' current flow.

    Returns
    -------
    LayoutEstimate
        Immutable snapshot of the run, including warnings and check coverage.

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> from silk import Module, load_pdk
    >>> folder = TemporaryDirectory()
    >>> pdk = load_pdk('sky130')
    >>> dut = Module('sky130', folder.name, 'demo', pdk)
    >>> from silk import RoutingModel, estimate_layout
    >>> from silk.elements import elements
    >>> dut.add(elements.resistor('r1', p='out', n='gnd', value=1000))
    >>> metal = RoutingModel(sheet_resistance=0.1, cap_area_per_um2=0.2,
    ...                      cap_fringe_per_um=0.1, min_width=0.2)
    >>> estimate = estimate_layout(dut, metal, return_net='gnd')
    >>> estimate is not None
    True
    """
    from silk.layout.area_model import (
        _check_positive_finite)
    from silk.layout.matching import build_equivalence_classes, compute_canonical_inputs

    if children not in ('reuse', 'estimate'):
        raise ValueError("children must be 'reuse' or 'estimate'")
    if packing_factor is not None:
        packing_factor = _check_positive_finite('packing_factor', packing_factor)
    routing_overhead = _check_positive_finite(
        'routing_overhead',
        DEFAULT_ROUTING_OVERHEAD if routing_overhead is None else routing_overhead)
    if pdk is None:
        pdk = getattr(module, 'pdk_details', None)

    layers = _stack_layers(routing_model)
    if current_statistic not in (None, 'worst', *_CURRENT_ATTRIBUTES):
        raise ValueError("estimate_layout: current_statistic must be None, worst, average, rms or peak")
    if current_temperature is not None:
        try:
            valid_temperature = (isinstance(current_temperature, Real)
                                 and not isinstance(current_temperature, bool)
                                 and isfinite(current_temperature))
        except OverflowError:
            valid_temperature = False
        if not valid_temperature:
            raise ValueError('estimate_layout: current_temperature must be finite degrees Celsius')
        current_temperature = float(current_temperature)
    if current_direction not in (None, 'unidirectional', 'bidirectional'):
        raise ValueError("estimate_layout: current_direction must be unidirectional or bidirectional")
    statistics = ()
    if current_statistic is not None:
        if escalation_rule is not default_escalation_rule:
            raise ValueError('estimate_layout: current_statistic cannot be combined with a custom escalation_rule')
        statistics = tuple(_CURRENT_ATTRIBUTES) if current_statistic == 'worst' else (current_statistic,)
        if current_statistic != 'worst' and not any(
            row[0] == current_statistic for layer in layers for row in layer._current_limits
        ):
            raise ValueError(f'estimate_layout: no {current_statistic} current limit in the selected routing data')
    if return_net is None:
        _missing_reference(module)
    return_net = _resolve_reference(module, return_net, operation='estimate_layout')

    warnings_list: list = []

    (bbox, areas, child_footprints, _), footprint_writes = _stage_footprints(
        module, packing_factor, routing_overhead, pdk, children, warnings_list)
    devices = {name: DeviceLayout(area=area) for name, area in areas.items()}
    # Net length computation needs only the planned box, not a live mutation.
    sizing_module = SimpleNamespace(bounding_box=bbox)

    # 2. Net-equivalence classes (total over net_dict)
    design_nets = _design_nets(module)
    port_names = getattr(module, 'pin_list', None) or {}
    design = SimpleNamespace(net_dict=design_nets, elem_dict=module.elem_dict,
                             half_circuits=module.half_circuits)
    classes = build_equivalence_classes(design, warnings_list)

    # 3. Per-class computation and write-back
    nets: Dict[str, NetLayout] = {}
    selected_model_ids = set()
    selected_models = {}
    any_qualified_check = False
    qualification_reasons = set()
    for class_id, members in classes.items():
        net_objects = [design_nets[n] for n in members]
        if not net_objects:
            continue

        current_warnings = []
        canon = compute_canonical_inputs(net_objects, sizing_module, current_warnings)
        coverage = {}
        capped = False
        if statistics:
            sizing, coverage, capped = _size_qualified(
                canon, layers, statistics, current_temperature, current_direction, net_objects,
                qualification_reasons)
            any_qualified_check |= any(coverage.values())
        else:
            sizing = _size_class(canon, routing_model, escalation_rule)
            if sizing.layer.j_max is not None:
                warnings_list.extend(current_warnings)
        selected = sizing.layer
        model_id = selected.id
        selected_models[model_id, selected.routing_file_sha256] = selected
        if selected not in layers:
            selected_model_ids.add(model_id)
        width, r, c = sizing.width, sizing.r, sizing.c

        if capped:
            for net in net_objects:
                warnings_list.append(LayoutWarning(
                    net_name=net.name, reason='required_width_exceeds_max', severity='warn',
                    detail='The qualified class width exceeds the selected layer cap; '
                           'the capped estimate does not satisfy the governing requirement.',
                ))
        elif (sizing.required_width is not None and sizing.layer.max_width is not None
              and sizing.required_width > sizing.layer.max_width):
            class_note = (
                f' Class-derived maximum current across the '
                f'{len(net_objects)} matched members of this equivalence '
                f'class — not every member was independently measured at '
                f'this level.' if len(net_objects) > 1 else ''
            )
            for net in net_objects:
                warnings_list.append(LayoutWarning(
                    net_name=net.name,
                    reason='required_width_exceeds_max',
                    severity='warn',
                    detail=(
                        f"Net '{net.name}': at {canon.peak_current:.4g} A, the "
                        "selected layer's current rule requires "
                        f"{sizing.required_width:.4g} um width; the single-wire "
                        f"estimate is capped at {width:.4g} um (max_width). "
                        f"The width/R/C on this estimate still describe only "
                        f"that capped single-wire approximation. Parallel "
                        f"wires or another routing arrangement may satisfy the "
                        f"requirement, but this estimate does not model or "
                        f"verify that solution.{class_note}"
                    ),
                ))

        for net in net_objects:
            performed = coverage.get(net.name, {})
            unavailable = tuple(stat for stat in statistics if stat not in performed)
            for stat in unavailable:
                warnings_list.append(LayoutWarning(
                    net_name=net.name, reason='current_check_unavailable', severity='warn',
                    detail=_unavailable_current_detail(
                        selected, stat, current_temperature, current_direction,
                        net, net.name in port_names),
                ))
            nets[net.name] = NetLayout(
                length=canon.length,
                width=width,
                r=r,
                c=c,
                equivalence_class=class_id if len(members) > 1 else None,
                c_area=sizing.c_area,
                c_fringe=sizing.c_fringe,
                layer=sizing.layer.layer,
                reference_layer=sizing.layer.reference_layer,
                current_checks_run=tuple(stat for stat in statistics if stat in performed),
                current_governing_check=max(performed, key=performed.get, default=None),
                current_unavailable_checks=unavailable,
            )

    if statistics and not any_qualified_check:
        reasons = ', '.join(message for key, message in _QUALIFICATION_REASONS.items()
                            if key in qualification_reasons)
        detail = f'. Qualification failed because {reasons}' if reasons else ''
        remedy = _AMMETER_GUIDANCE if 'current' in qualification_reasons else ''
        raise ValueError(
            f'estimate_layout: no qualified current-sizing check can be performed{detail}. '
            'Provide matching current evidence and conditions, or omit current_statistic.'
            f'{remedy}'
        )

    # Build equivalence_classes dict: only size->=2 classes, sorted member tuples
    eq_classes: Dict[str, Tuple[str, ...]] = {
        class_id: tuple(sorted(members))
        for class_id, members in classes.items()
        if len(members) >= 2
    }

    structure_scheme, structure_hash = _authored_structure_identity(module)
    estimate = LayoutEstimate(
        computation_mode='statistical',
        routing_model_id=';'.join((_routing_model_id(routing_model), *sorted(selected_model_ids))),
        timestamp=time.time(),
        nets=nets,
        devices=devices,
        bounding_box=bbox,
        equivalence_classes=eq_classes,
        warnings=tuple(warnings_list),
        packing_factor=packing_factor,
        area_basis='pdk' if packing_factor is None else 'manual',
        routing_overhead=routing_overhead,
        child_footprints=child_footprints,
        return_net=return_net,
        capacitance_basis=_AREA_PLUS_FRINGE,
        current_statistic=current_statistic,
        current_temperature=current_temperature,
        current_direction=current_direction,
        structure_scheme=structure_scheme,
        structure_hash=structure_hash,
        routing_files=_routing_file_records((*layers, *selected_models.values())),
    )

    # Commit only after footprint, matching, sizing and metadata validation.
    for child, box in footprint_writes:
        child.bounding_box = box
        child.estimated_area = box[0] * box[1]
    for name, area in areas.items():
        module.elem_dict[name]['device'].estimated_area = area
    module.bounding_box = bbox
    for name, layout in nets.items():
        net = module.net_dict[name]
        net.estimated_length = layout.length
        net.estimated_width = layout.width
        net.estimated_r = layout.r
        net.estimated_c = layout.c
    return estimate


# ---------------------------------------------------------------------------
# capture_layout
# ---------------------------------------------------------------------------

def capture_layout(module: 'Module') -> LayoutEstimate:
    """Snapshot the current per-net / per-device / per-module layout state.

    Reads the fields that ``estimate_layout`` populates — without running
    any computation — and builds an immutable ``LayoutEstimate``. Use this
    to diff two runs, persist state, or preserve a baseline before a second
    estimation pass.

    Returns an estimate with ``computation_mode='captured'`` and an empty
    warnings tuple — warnings belong to the run that populated the state,
    not to a read of current state.

    Parameters
    ----------
    module : Module
        The module whose current state to snapshot.

    Returns
    -------
    LayoutEstimate
        Immutable snapshot of what is currently on the Net / device / Module objects.
    """
    nets: Dict[str, NetLayout] = {}
    for net_name, net in _design_nets(module).items():
        if net.estimated_length is not None:
            nets[net_name] = NetLayout(
                length=net.estimated_length,
                width=net.estimated_width or 0.0,
                r=net.estimated_r or 0.0,
                c=net.estimated_c or 0.0,
                equivalence_class=None,   # not reconstructed from state in Phase 1
            )

    devices: Dict[str, DeviceLayout] = {}
    for inst_name, entry in module.elem_dict.items():
        dev = entry['device']
        if dev.estimated_area is not None:
            devices[inst_name] = DeviceLayout(area=dev.estimated_area)

    bbox = module.bounding_box or (0.0, 0.0)

    return LayoutEstimate(
        computation_mode='captured',
        routing_model_id='',
        timestamp=time.time(),
        nets=nets,
        devices=devices,
        bounding_box=bbox,
        equivalence_classes={},
        warnings=(),
    )
