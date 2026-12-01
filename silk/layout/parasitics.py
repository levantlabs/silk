"""Inject zero-order wire capacitance into a circuit."""
from copy import deepcopy
from math import isclose, isfinite
from typing import TYPE_CHECKING

from silk.layout.routing_model import RoutingModelOrStack

if TYPE_CHECKING:
    from silk.circuit.modules import Module
    from silk.layout.estimator import LayoutEstimate


def _owned_names(registry, recorded) -> set[str]:
    """Resolve recorded owners against the current registry slots."""
    if isinstance(recorded, set):
        return recorded.intersection(registry)  # Older modules recorded names only.
    return {name for name, obj in recorded.items() if registry.get(name) is obj}


def _is_owned_pin(pin, passives):
    return pin.kind == 'passive' and pin.instance in passives


def _injection_only_nets(module, recorded, passives):
    # A net first created by injection may since have acquired user wiring.
    ports = {name.casefold() for name in module.pin_list or ()}
    return {
        name for name in _owned_names(module.net_dict, recorded)
        if name.casefold() not in ports
        and all(_is_owned_pin(pin, passives) for pin in module.net_dict[name].pins)
    }


def _remove_previous_parasitics(module: 'Module', passives: set[str], nets: set[str]) -> None:
    """Remove only recorded injected objects, including their pin bindings."""
    for name in passives:
        passive = module.passives_dict.get(name)
        if passive is not None:
            module._element_mgr._retire_instance('passives_dict', name, passive)
            module.passives_dict.pop(name, None)
    for net in module.net_dict.values():
        net.pins[:] = [pin for pin in net.pins
                       if not _is_owned_pin(pin, passives)]
    graph = module._element_mgr
    for name in passives:
        for port in ('pos', 'neg'):
            graph._pin_to_net.pop((name, port), None)
    for name in nets:
        module.remove_net(name)
    vars(module).pop('_parasitics_stamp', None)


def _identity_graph(module):
    """Visit both placed modules and definition payloads once."""
    from silk.circuit.ports import ElementType

    pending = [module]
    seen = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        pending.extend(entry['device'] for entry in current.elem_dict.values()
                       if entry['type'] == ElementType.MODULE)
        pending.extend(entry['device'] for entry in current._element_mgr.module_dict.values())


def _mutable_identity_graph(module):
    """Objects that cleanup or definition refresh can mutate."""
    for current in _identity_graph(module):
        manager = current._element_mgr
        yield current
        yield manager
        yield manager.module_dict
        yield from manager.module_dict.values()
        for entry in manager.module_dict.values():
            if '_source_ids' in entry:
                yield entry['_source_ids']
        yield manager.elem_dict
        yield from manager.elem_dict.values()
        yield current.passives_dict
        yield from current.passives_dict.values()
        yield manager.net_dict
        for net in manager.net_dict.values():
            yield net
            yield net.pins
        for key in ('_instance_names', '_placement_tokens', '_pin_to_net', '_net_casefold'):
            yield getattr(manager, key)


def _authored_structure_identity(module):
    """Fingerprint the design graph after removing still-owned injection objects."""
    from silk.circuit.object_holders import restore_module
    from silk.db.identity import STRUCTURE_FINGERPRINT_SCHEME
    from silk.db.structure_tracker import CircuitStructureTracker
    from silk.exceptions import CircuitError

    try:
        live_ids = {id(obj) for obj in _mutable_identity_graph(module)}
        live_modules = list(_identity_graph(module))
        module_ids = {id(current) for current in live_modules}
        memo = {id(value): None
                for current in live_modules
                for key in ('_raw', '_tracker')
                if (value := getattr(current, key, None)) is not None}
        for current in live_modules:
            memo[id(current._tests)] = {}
            # A shallow emission view can still point at the original owner.
            # Its graph is copied here without traversing that external owner.
            owner = current._element_mgr._module_ref
            if id(owner) not in module_ids and owner is not None:
                memo[id(owner)] = None
        detached = deepcopy(module, memo)
        # Module deepcopy retains some uncopyable attributes. Check before
        # cleanup or the structure tracker's in-place definition refresh.
        if any(id(obj) in live_ids for obj in _mutable_identity_graph(detached)):
            raise CircuitError('Layout identity requires an independently copyable circuit graph.')
        for current in _identity_graph(detached):
            if current._element_mgr._module_ref is None:
                current._element_mgr._module_ref = current
                restore_module(current)
            recorded_passives, recorded_nets = getattr(current, '_parasitic_ownership', ({}, {}))
            owned = _owned_names(current.passives_dict, recorded_passives)
            nets = _injection_only_nets(current, recorded_nets, owned)
            if owned or nets:
                _remove_previous_parasitics(current, owned, nets)
        tracker = CircuitStructureTracker(database=None, circuit_id=None)
        fingerprint, _ = tracker.compute_structure_hash(tracker.extract_structure(detached))
    except CircuitError:
        raise
    except Exception as exc:
        raise CircuitError('Cannot fingerprint the authored circuit for layout identity.') from exc
    return STRUCTURE_FINGERPRINT_SCHEME, fingerprint


_REPLAY_HINT = 'or use historical_replay=True for deliberate historical replay.'
_NO_AUTO_ORIGIN = (
    "inject_parasitics: this estimate cannot be verified from the module's loaded PDK; "
    'pass routing_model= with the intended model or stack, ' + _REPLAY_HINT
)


def _validate_file_records(records):
    """Keep file evidence safe for publishing even during historical replay."""
    from silk.layout.routing_model import _is_sha256

    keys = ('routing_model_id', 'file_sha256', 'layer', 'reference_layer')

    def valid(record):
        if not isinstance(record, dict) or record.keys() != set(keys):
            return False
        model_id, file_digest, layer, reference = (record[key] for key in keys)
        if not _is_sha256(model_id):
            return False
        if file_digest is not None and (not _is_sha256(file_digest) or layer is None):
            return False
        return all(value is None or (isinstance(value, str) and value.strip())
                   for value in (layer, reference)) and (layer is None or layer != reference)

    if (not isinstance(records, list) or not records or not all(map(valid, records))
            or len({tuple(row[k] for k in keys) for row in records}) != len(records)):
        raise ValueError('inject_parasitics: malformed routing-file identity evidence; rerun estimate_layout.')


def _routing_mismatches(module, estimate, routing_model):
    from silk.layout.estimator import _routing_file_records, _stack_layers
    from silk.layout.routing_model import RoutingModel, _is_sha256
    from silk.pdk import BasePDK

    records = estimate.routing_files
    tokens = estimate.routing_model_id.split(';')
    if set(tokens) != {row['routing_model_id'] for row in records}:
        raise ValueError('inject_parasitics: incomplete routing-file identity evidence; rerun estimate_layout, '
                         + _REPLAY_HINT)

    if routing_model is not None:
        try:
            layers = _stack_layers(routing_model)
        except (TypeError, ValueError):
            raise ValueError('inject_parasitics: routing_model must be a model or ordered stack') from None
        live = _routing_file_records(layers)

        def by_key(rows, keys):
            digests = {}
            for row in rows:
                key = tuple(row[name] for name in keys)
                digests.setdefault(key, set()).add(row['file_sha256'])
            return digests

        keys = ('routing_model_id', 'layer', 'reference_layer')
        expected_models, live_models = by_key(records, keys), by_key(live, keys)
        model_changed = ([layer.id for layer in layers] != tokens
                         or expected_models.keys() != live_models.keys())
        # Compare total file coverage and the origins attached to models whose
        # correspondence is known, even if other models in the stack changed.
        file_changed = {row['file_sha256'] for row in records} != {row['file_sha256'] for row in live}
        for fields in (keys, ('layer', 'reference_layer')):
            expected, current = by_key(records, fields), by_key(live, fields)
            file_changed |= any(expected[key] != current[key] for key in expected.keys() & current.keys())
        return model_changed, file_changed

    pdk = module.pdk_details
    if not isinstance(pdk, BasePDK) or pdk._routing_details is None:
        raise ValueError(_NO_AUTO_ORIGIN)
    current_digest = pdk._routing_details.get('_file_sha256')
    if not _is_sha256(current_digest) or any(row['file_sha256'] is None for row in records):
        raise ValueError(_NO_AUTO_ORIGIN)

    file_changed = any(row['file_sha256'] != current_digest for row in records)
    reconstructed = {}
    model_changed = False
    for row in records:
        try:
            model = RoutingModel.from_pdk(
                pdk, layer=row['layer'], reference_layer=row['reference_layer'],
            )
        except ValueError:
            model_changed = True
            continue
        recorded_id = row['routing_model_id']
        model_changed |= model.id != recorded_id
        reconstructed[recorded_id] = model.id
    model_changed |= [reconstructed.get(token) for token in tokens] != tokens
    return model_changed, file_changed


def _check_identity(module, estimate, routing_model):
    from silk.db.identity import STRUCTURE_FINGERPRINT_SCHEME
    from silk.layout.routing_model import _is_sha256

    if estimate.structure_scheme != STRUCTURE_FINGERPRINT_SCHEME or not _is_sha256(estimate.structure_hash):
        raise ValueError(
            'inject_parasitics: this estimate has no supported source-design identity; '
            'rerun estimate_layout, ' + _REPLAY_HINT
        )
    if estimate.routing_files is None:
        raise ValueError(
            'inject_parasitics: this estimate has no routing-file identity evidence; '
            'rerun estimate_layout, ' + _REPLAY_HINT
        )
    _, structure_hash = _authored_structure_identity(module)
    changed = []
    if structure_hash != estimate.structure_hash:
        changed.append('circuit structure changed')
    model_changed, file_changed = _routing_mismatches(module, estimate, routing_model)
    if model_changed:
        changed.append('routing model changed')
    if file_changed:
        changed.append('routing file changed')
    if changed:
        override = (' Pass routing_model= to specify an intentional different routing configuration.'
                    if routing_model is None else '')
        raise ValueError(
            f'inject_parasitics: estimate does not match the live circuit: {", ".join(changed)}. '
            'Rerun estimate_layout, ' + _REPLAY_HINT + override
        )


def _replace_parasitics(module, old_passives, old_nets, passives, required_nets, stamp):
    """Commit the staged applications together, restoring the graph on failure."""
    from silk.circuit.object_holders import register, retire

    graph = module._element_mgr
    registries = (module.passives_dict, graph.net_dict, graph._instance_names,
                  graph._placement_tokens, graph._pin_to_net)
    snapshots = [dict(registry) for registry in registries]
    old_objects = snapshots[0]
    bindings = [(net, list(net.pins)) for net in graph.net_dict.values()]
    name_state = graph._snapshot_net_name_state()
    previous_stamp = getattr(module, '_parasitics_stamp', None)
    try:
        _remove_previous_parasitics(module, old_passives, old_nets)
        added_nets = required_nets - set(module.net_dict)
        for name in sorted(added_nets):
            module.add_net(name)
        for passive in passives:
            module.add_passive(passive)
    except BaseException:
        for passive in passives:
            retire(graph._module_ref, 'passives_dict', passive.name, passive)
        for registry, saved in zip(registries, snapshots):
            registry.clear()
            registry.update(saved)
        for net, pins in bindings:
            net.pins[:] = pins
        graph._restore_net_name_state(name_state)
        for name in old_passives:
            register(graph._module_ref, 'passives_dict', name, old_objects[name])
        if previous_stamp is not None:
            module._parasitics_stamp = previous_stamp
        raise

    module._parasitic_ownership = (
        {p.name: p for p in passives},
        {name: module.net_dict[name] for name in added_nets},
    )
    module._parasitics_stamp = stamp


def inject_parasitics(
    module: 'Module',
    estimate: 'LayoutEstimate',
    mode: str = 'c_only',
    *,
    return_net: str | None = None,
    routing_model: RoutingModelOrStack | None = None,
    historical_replay: bool = False,
) -> None:
    """Add one shunt capacitor per estimated net other than its reference.

    Each capacitor uses the full ``NetLayout.c_farads`` value. Original
    terminals stay connected and strip resistance remains report evidence.
    The zero-order estimate supplies no wire endpoints, so ``mode='rc'``
    raises ``ValueError``.

    Estimates require a complete area-plus-fringe basis and use their
    recorded reference. An explicit ``return_net`` must agree with it.
    Local nets and ports resolve case-insensitively. A return port follows
    each live placement's binding.

    The estimate must match the authored circuit and routing captured by the
    module's PDK. Pass an explicit model or ordered stack for other routing
    configurations. Historical replay accepts stale or unknown identities
    while still requiring complete capacitance and destination evidence.

    Replaces only previously recorded injected objects. Undeclared nets raise
    ``UndeclaredNetError`` and name conflicts raise ``DuplicateNameError``
    before the previous injection is removed.
    """
    if mode == 'rc':
        raise ValueError(
            "inject_parasitics: mode='rc' needs wire endpoints from a placement-based "
            "estimate; zero-order estimates provide capacitance only. Use mode='c_only'."
        )
    if mode != 'c_only':
        raise ValueError(f"inject_parasitics: mode must be 'c_only', got {mode!r}")

    if not isinstance(historical_replay, bool):
        raise ValueError('inject_parasitics: historical_replay must be a bool')

    from silk.elements import elements
    from silk.exceptions import DuplicateNameError
    from silk.layout.estimator import _AREA_PLUS_FRINGE, _resolve_reference

    incomplete = (
        'inject_parasitics: this estimate has no complete wire-capacitance basis; '
        'rerun estimate_layout with sourced area and fringe data and an explicit return_net.'
    )
    reference = getattr(estimate, 'return_net', None)
    model_id = getattr(estimate, 'routing_model_id', None)
    if (getattr(estimate, 'capacitance_basis', None) != _AREA_PLUS_FRINGE
            or getattr(estimate, 'computation_mode', None) == 'captured'
            or not isinstance(reference, str) or not reference.strip()
            or not isinstance(model_id, str) or not model_id.strip()):
        raise ValueError(incomplete)

    recorded_passives, recorded_nets = getattr(module, '_parasitic_ownership', ({}, {}))
    old_passives = _owned_names(module.passives_dict, recorded_passives)
    old_nets = _injection_only_nets(module, recorded_nets, old_passives)
    # Validate against the circuit that will remain after cleanup, without
    # changing the graph's canonical-name cache or creating implicit nets.
    declared = {name.casefold(): name for name in module.net_dict
                if name not in old_nets}

    for name in module.pin_list or ():
        declared.setdefault(name.casefold(), name)

    def resolve(name):
        return _resolve_reference(module, name, operation='inject_parasitics',
                                  declared=declared)

    recorded = resolve(reference)
    if return_net is not None and resolve(return_net) != recorded:
        raise ValueError('inject_parasitics: return_net must match the recorded reference')
    return_net = recorded

    branches = []
    for name, layout in estimate.nets.items():
        values = (layout.c, layout.c_area, layout.c_fringe, layout.r,
                  layout.length, layout.width)
        try:
            valid = all(not isinstance(x, bool) and isfinite(x) and x >= 0 for x in values)
            valid = valid and layout.width > 0
        except (TypeError, OverflowError):
            valid = False
        for layer in (layout.layer, layout.reference_layer):
            if layer is not None and (not isinstance(layer, str) or not layer.strip()):
                valid = False
        if not valid or not isclose(layout.c, layout.c_area + layout.c_fringe, rel_tol=1e-12):
            raise ValueError(incomplete)
        net_name = resolve(name)
        if net_name != return_net:
            branches.append((net_name, layout))

    passives = []
    required_nets = set()
    # Constructors normally auto-register in ``with module:``. Stage without
    # that side effect, even when the active module is not our target.
    from silk.circuit._module_base import _push_active, _pop_active
    _push_active(None)
    try:
        for net_name, layout in branches:
            c_total_f = layout.c_farads  # fF → F via the sole accessor (TASK-25)
            passives.append(elements.capacitor(
                name=f'__par_C_{net_name}', p=net_name, n=return_net, value=c_total_f,
            ))
            required_nets.update((net_name, return_net))
    finally:
        _pop_active()

    graph = module._element_mgr
    retiring = {}
    for name in old_passives:
        old = module.passives_dict.get(name)
        if old is not None:
            for token in graph._placement_tokens.get(('passives_dict', name), ()):
                retiring[token.lower()] = ('passives_dict', name, old)
    staged = {}
    staged_slots = set()
    for passive in passives:
        if passive.name in staged_slots:
            raise DuplicateNameError(
                f"inject_parasitics: exact destination-slot clash for {passive.name!r}.")
        tokens = graph._check_instance_name(
            'passives_dict', passive.name, passive, staged=staged, retiring=retiring)
        staged_slots.add(passive.name)
        for token in tokens:
            staged[token.lower()] = ('passives_dict', passive.name, passive)

    if estimate.routing_files is not None:
        _validate_file_records(estimate.routing_files)
    if not historical_replay:
        _check_identity(module, estimate, routing_model)
    stamp = {
        'estimate_sha256': estimate.digest(),
        'routing_model_id': model_id,
        'routing_files': deepcopy(estimate.routing_files),
        'mode': mode,
        'element_counts': {'C': len(passives), 'R': 0},
        'historical_replay': historical_replay,
    }

    _replace_parasitics(module, old_passives, old_nets, passives, required_nets, stamp)
