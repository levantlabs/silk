"""Small declarative extensions to PDK instance emission.

Presence is separate from unit provenance: optional values absent from a
factory's params are defaults; legacy constraints carry an explicit presence
bit for overrides already expressed in PDK units.
"""
import ast
import math
import operator
from decimal import Decimal
from numbers import Real

import numpy as np

from silk.exceptions import CircuitError, NotSupportedError
from silk.utils import parse_spice_value, require_python_identifier


_JUNCTION_OUTPUTS = ('ad', 'as', 'pd', 'ps')
_SYMBOL_TERMINALS = {
    'NFet': 4,
    'PFet': 4,
    'NFet5T': 5,
    'PFet5T': 5,
    'Resistor': 2,
    'Resistor3T': 3,
    'Capacitor': 2,
    'Capacitor3T': 3,
    'Diode': 2,
    'BJT_NPN': 3,
    'BJT_PNP': 3,
    'BJT_NPN4T': 4,
    'BJT_PNP4T': 4,
}


def validate_junction_policy(policy):
    """Return a supported construction policy."""
    if not isinstance(policy, str) or policy not in ('estimate', 'pdk_default'):
        raise ValueError(
            f"invalid junction_geometry {policy!r}; expected 'estimate' or 'pdk_default'")
    return policy


def _finite_real(value):
    try:
        return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


_BINARY_OPS = {ast.Add: operator.add, ast.Sub: operator.sub,
               ast.Mult: operator.mul, ast.Div: operator.truediv}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _junction_arithmetic(op, left, right, floor_argument):
    # Integer division directly under floor must not round through a float.
    if op is ast.Div and floor_argument and isinstance(left, int) and isinstance(right, int):
        return left // right
    return _BINARY_OPS[op](left, right)


def _junction_span(source, node):
    return source[node.col_offset:node.end_col_offset]


def _parse_geometry_expression(text, domains, constants, field, quantity, error):
    """Validate syntax and dimensions, retaining the checked tree and text."""
    if (not isinstance(text, str) or not text.strip() or len(text) > 1024
            or '#' in text or len(text.splitlines()) != 1 or '\n' in text or '\r' in text):
        error(field, 'expected one nonempty expression line of at most 1024 characters')
    text = text.strip()
    depth = 0
    for char in text:
        if char == '(':
            depth += 1
        elif char == ')':
            depth -= 1
        if depth > 32:
            error(field, 'expression nesting exceeds 32')
    try:
        tree = ast.parse(text, mode='eval')
    except (SyntaxError, ValueError, RecursionError):
        tree = None
    if tree is None:
        error(field, 'invalid expression syntax')

    if sum(1 for _ in ast.walk(tree)) > 256:
        error(field, 'expression exceeds 256 syntax nodes')

    used = set()
    source = text.encode('utf-8')

    def check(node, depth, *, floor_argument=False):
        if depth > 32:
            error(field, 'expression nesting exceeds 32')
        if isinstance(node, ast.Constant) and _finite_real(node.value):
            return 0, node.value
        if (isinstance(node, ast.Name) and node.id in domains
                and _junction_span(source, node) == node.id.encode('utf-8')):
            used.add(node.id)
            return domains[node.id], constants.get(node.id)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            dim, value = check(node.operand, depth + 1)
            return dim, None if value is None else _UNARY_OPS[type(node.op)](value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
            left_dim, left = check(node.left, depth + 1)
            right_dim, right = check(node.right, depth + 1)
            op = type(node.op)
            if op in (ast.Add, ast.Sub) and left_dim != right_dim:
                error(field, 'addition and subtraction require equal dimensions')
            if op is ast.Div and right == 0:
                error(field, 'division by zero')
            dim = (left_dim + right_dim if op is ast.Mult else left_dim - right_dim
                   if op is ast.Div else left_dim)
            if left is None or right is None:
                return dim, None
            try:
                value = _junction_arithmetic(op, left, right, floor_argument)
            except ArithmeticError:
                error(field, 'invalid constant arithmetic')
            if not _finite_real(value):
                error(field, 'nonfinite constant arithmetic')
            return dim, value
        if isinstance(node, ast.Call):
            if (not isinstance(node.func, ast.Name) or _junction_span(source, node.func) != b'floor'
                    or len(node.args) != 1 or node.keywords):
                error(field, 'only floor with one positional argument is supported')
            dim, value = check(node.args[0], depth + 1, floor_argument=True)
            if dim != 0:
                error(field, 'floor requires a dimensionless argument')
            return 0, None if value is None else math.floor(value)
        error(field, 'unsupported syntax, symbol or numeric literal')

    dim, _ = check(tree.body, 1)
    if dim != (2 if quantity == 'area' else 1):
        error(field, f'expression does not produce {quantity}')
    return (source, tree.body), used


def _validate_geometry_rule(rule, params, *, layout=False):
    from silk.pdk.basepdk import _pdk_unit_matches

    context = 'layoutGeometry' if layout else 'junctionGeometry'

    def error(field, reason):
        raise ValueError(f'{context}.{field}: {reason}') from None

    if not isinstance(rule, dict) or rule.get('mode') not in ('expressions', 'model'):
        error('mode', "expected 'expressions' or 'model'")
    source = rule.get('source')
    if not isinstance(source, str) or not source.strip():
        error('source', 'expected a source reference')
    if rule['mode'] == 'model':
        if layout:
            error('mode', "expected 'expressions'")
        if set(rule) != {'mode', 'source'} or set(params) & set(_JUNCTION_OUTPUTS):
            error('mode', 'model ownership cannot declare estimated inputs or outputs')
        return {'mode': 'model'}

    expected = {'mode', 'source', 'length_unit', 'inputs', 'constants', 'expressions'}
    if set(rule) != expected:
        error('expressions', 'expected source, length_unit, inputs, constants and expressions')
    unit = rule['length_unit']
    if not _pdk_unit_matches(unit, unit, 'length'):
        error('length_unit', 'expected a known PDK native length unit')
    inputs, constants, expressions = (rule[key] for key in ('inputs', 'constants', 'expressions'))
    if not isinstance(inputs, dict):
        error('inputs', 'expected a mapping of device parameters to input domains')
    if not isinstance(constants, dict):
        error('constants', 'expected a mapping of typed length constants')
    outputs = ('area',) if layout else _JUNCTION_OUTPUTS
    if not isinstance(expressions, dict) or set(expressions) != set(outputs):
        error('expressions', 'expected exactly area' if layout else 'expected exactly ad, as, pd and ps')
    if layout and inputs != {'w': 'positive_length', 'l': 'positive_length'}:
        error('inputs', 'expected w and l as positive lengths')

    domains = {}
    values = {}
    reserved = {*outputs, 'floor'}

    def field_for(group, identifier):
        try:
            require_python_identifier(identifier, 'geometry symbol')
        except ValueError:
            valid_identifier = False
        else:
            valid_identifier = True
        if not valid_identifier:
            error(group, 'invalid symbol identifier')
        field = group if layout else f'{group}.{identifier}'
        if identifier in domains or identifier in reserved:
            error(field, 'symbol name is reserved or already declared')
        return field

    for key, domain in inputs.items():
        field = field_for('inputs', key)
        if key not in params:
            error(field, 'expected a declared canonical parameter')
        param = params[key]
        default = param.get('default')
        if domain == 'positive_length':
            if (param.get('quantity', 'length') != 'length'
                    or not _pdk_unit_matches(
                        param.get('pdk_unit'),
                        param.get('pdk_unit') if layout else unit, 'length')):
                error(field, 'expected a parameter in the native length unit')
            if param.get('emit_if_supplied') and (not _finite_real(default) or default <= 0):
                error(field, 'optional lengths require a positive numeric default')
            domains[key] = 1
        elif domain == 'positive_integer':
            if (param.get('pdk_unit') is not None or param.get('quantity') is not None
                    or not _finite_real(default) or default < 1 or not float(default).is_integer()):
                error(field, 'expected a dimensionless parameter with a positive integer default')
            domains[key] = 0
        else:
            error(field, 'expected positive_length or positive_integer')

    for key, constant in constants.items():
        field = field_for('constants', key)
        if (not isinstance(constant, dict) or set(constant) != {'value', 'quantity', 'pdk_unit'}
                or constant['quantity'] != 'length'
                or not _pdk_unit_matches(constant['pdk_unit'], unit, 'length')
                or not _finite_real(constant['value']) or constant['value'] <= 0):
            error(field, 'expected a positive finite constant in the native length unit')
        domains[key] = 1
        values[key] = constant['value']

    parsed = {}
    used = set()
    for output in outputs:
        spec = params.get(output, {})
        quantity = 'area' if output in ('area', 'ad', 'as') else 'length'
        if not layout and (not _pdk_unit_matches(spec.get('pdk_unit'), unit, quantity)
                or spec.get('quantity') != quantity
                or spec.get('emit_if_supplied') is not True or spec.get('default') is not None
                or spec.get('minval') not in (0, '0') or spec.get('maxval') not in (-1, '-1')):
            error(f'outputs.{output}', 'expected an optional parameter with matching units and no default')
        parsed[output], references = _parse_geometry_expression(
            expressions[output], domains, values, f'expressions.{output}', quantity, error)
        used.update(references)

    for key in domains.keys() - used:
        group = 'inputs' if key in inputs else 'constants'
        error(group if layout else f'{group}.{key}', 'unused symbol')
    result = {'mode': 'expressions', 'inputs': dict(inputs), 'constants': values,
              'expressions': parsed}
    if layout:
        # Check numeric execution as well as the AST contract. Actual device
        # dimensions are checked again when estimating an instance.
        sample = {key: 1.0 for key in inputs}
        try:
            area = _evaluate_geometry_expression(*parsed['area'], {**values, **sample})
        except ArithmeticError:
            error('expressions.area', 'cannot evaluate a finite area')
        if not _finite_real(area) or area <= 0:
            error('expressions.area', 'expected a positive finite area')
        result['length_unit'] = unit
    return result


def refuse_derived_inputs(names, spec, instance):
    """Refuse caller values for catalog-derived destinations."""
    for name in names:
        if name in spec.get('derivedParams', {}):
            raise TypeError(f'{instance}: {name!r} is derived from '
                            f'{spec["derivedParams"][name]["from"]!r}; '
                            'it cannot be assigned by the caller.')


def validate_required_parameters(parameters, spec, instance):
    """Require every catalog parameter except explicitly optional entries."""
    for name, rule in spec.get('paramList', {}).items():
        if name not in parameters and not rule.get('emit_if_supplied'):
            raise CircuitError(f'{instance}: {name!r} is required; '
                               'restore its value before emission.')


class ParameterValues(dict):
    """Parameter mapping that reserves catalog-derived names."""

    def __init__(self, values=(), derived=()):
        self._derived = frozenset(derived)
        self.update(values)

    def _check(self, names):
        for name in names:
            if name in self._derived:
                raise TypeError(f'{name!r} is derived; it cannot be assigned by the caller.')

    def __setitem__(self, key, value):
        self._check((key,))
        super().__setitem__(key, value)

    def update(self, values=(), **kwargs):
        incoming = dict(values, **kwargs)
        self._check(incoming)
        super().update(incoming)

    def setdefault(self, key, default=None):
        self._check((key,))
        return super().setdefault(key, default)

    def __ior__(self, values):
        self.update(values)
        return self

    def __reduce__(self):
        return (type(self), ((), self._derived), None, None, iter(self.items()))


def parameter_values(values, spec):
    """Protect mappings only where the catalog declares derived names."""
    derived = spec.get('derivedParams', {})
    return ParameterValues(values, derived) if derived else values


def _allowed_number(value):
    """Read a finite numeric input as it will be rendered on the device."""
    if isinstance(value, Decimal):
        value = float(value) if value.is_finite() else None
    elif isinstance(value, np.floating) and value.dtype.itemsize < 8:
        value = float(str(value))
    return float(value) if _finite_real(value) else None


def _allowed_match(value, choices):
    """Return the matching domain member, if any."""
    value = _allowed_number(value)
    if value is not None:
        return next((choice for choice in choices
                     if math.isclose(value, choice, rel_tol=1e-9, abs_tol=0.0)), None)
    return None


def allowed_variable(name, value, allowed, factor, native_bounds, *,
                     categories=None, var_type='categorical', resolution=None,
                     scale='linear', **kwargs):
    """Adapt a native discrete domain to a device-derived Variable."""
    from silk.circuit.variable import Variable

    if var_type != 'categorical' or resolution is not None or scale != 'linear':
        raise ValueError(f'{name}: allowed values require a linear categorical Variable without resolution')
    domain = [choice / factor for choice in allowed]
    if categories is not None:
        domain = [_allowed_match(choice, domain) for choice in categories]
        if None in domain or len(set(domain)) != len(domain):
            raise ValueError(f'{name}: categories must be a subset of the allowed values')
    if 'bounds' not in kwargs and native_bounds is not None:
        kwargs['bounds'] = tuple(end / factor if end is not None else None
                                 for end in native_bounds)
    bounds = kwargs.get('bounds')
    if bounds is not None:
        lower, upper = bounds
        domain = [choice for choice in domain
                  if (lower is None or lower <= choice) and (upper is None or choice <= upper)]
    if not domain:
        raise ValueError(f'{name}: no allowed values remain in the categorical domain')
    initial = _allowed_match(value, domain)
    if value is not None and initial is None:
        raise ValueError(f'{name}: initial value {value!r} must belong to {domain}')
    return Variable(name, value=initial, var_type=var_type, categories=domain, **kwargs)


def _allowed_literal(value):
    try:
        return parse_spice_value(value)
    except (ValueError, TypeError, OverflowError):
        return None


def render_allowed_param(value, scale, allowed, instance, param, *, who):
    """Render a discrete parameter and check the number the simulator will read."""
    from silk.utils._utils import _fmt, _resolve_value
    from silk.utils.deck_text import card_text

    original = _resolve_value(value, who)
    number = _allowed_number(original)
    token = _fmt(number * scale) if number is not None else card_text(original, who=who)
    if ((number is not None or isinstance(original, str))
            and _allowed_match(_allowed_literal(token), allowed) is not None):
        return token
    raise CircuitError(f'{instance}: invalid {param}={original!r}; allowed values: {allowed}')


def _validate_allowed_domain(name, param, rule, *, derived_output, error_type):
    allowed = rule['allowed']
    who = f'{name}: {param} allowed'
    if not isinstance(allowed, list) or not allowed or not all(map(_finite_real, allowed)):
        raise error_type(f'{who} must be a nonempty list of finite real numbers')
    if any(b <= a or _allowed_match(b, (a,)) is not None
           for a, b in zip(allowed, allowed[1:])):
        raise error_type(f'{who} values must be ascending and distinct')
    if 'resolution' in rule:
        raise error_type(f'{who} cannot coexist with resolution')
    try:
        lower, upper = float(rule['minval']), float(rule['maxval'])
    except (KeyError, ValueError, TypeError, OverflowError):
        raise error_type(f'{who} requires numeric minval and maxval') from None
    if any((lower != -1 and not lower <= value)
           or (upper != -1 and not value <= upper) for value in allowed):
        raise error_type(f'{who} values must be within minval/maxval')
    if rule.get('strict') and any(not float(value).is_integer() for value in allowed):
        raise error_type(f'{who} values must be integers with strict: true')
    default = rule.get('default')
    if default is None and not derived_output:
        default = rule['minval']
    if isinstance(default, str):
        default = _allowed_literal(default)
    if _allowed_match(default, allowed) is None:
        raise error_type(f'{who} must contain the effective default')


def validate_emission_spec(name, spec, *, domain_error_type=ValueError):
    """Reject invalid derived destinations, references and metadata at load time."""
    symbol = spec.get('symbol')
    if spec.get('PDKDevice') and 'symbol' in spec and 'pinList' in spec:
        if not isinstance(symbol, str) or symbol not in _SYMBOL_TERMINALS:
            allowed = ', '.join(_SYMBOL_TERMINALS)
            raise ValueError(f'{name}: unknown symbol {symbol!r}, allowed symbols are {allowed}')
        pins = spec['pinList']
        if not isinstance(pins, (dict, list)):
            raise ValueError(f'{name}: symbol {symbol!r} requires a pinList mapping or list')
        expected = _SYMBOL_TERMINALS[symbol]
        if len(pins) != expected:
            raise ValueError(
                f'{name}: symbol {symbol!r} expects {expected} terminals, '
                f'but pinList has {len(pins)} pins: {list(pins)!r}'
            )
    params = spec.get('paramList') or {}
    if not isinstance(params, dict):
        raise ValueError(f'{name}: paramList must be a mapping')
    derived = spec.get('derivedParams') or {}
    if not isinstance(derived, dict):
        raise ValueError(f'{name}: derivedParams must be a mapping')
    for dest, rule in derived.items():
        require_python_identifier(dest, f'{name}: derivedParams destination')
        if dest in params or dest in (spec.get('paramAliases') or {}):
            raise ValueError(f'{name}: derivedParams destination {dest!r} collides with a caller parameter')
        if (not isinstance(rule, dict) or set(rule) != {'from', 'omit_when'}
                or rule['from'] not in params):
            raise ValueError(f'{name}: derivedParams {dest!r} needs a declared source and omit_when')
        if not isinstance(params[rule['from']], dict):
            raise ValueError(f'{name}: {rule["from"]} parameter metadata must be a mapping')
        if params[rule['from']].get('emit_if_supplied'):
            raise ValueError(f'{name}: derivedParams {dest!r} source must always be emitted')
        if not isinstance(rule['omit_when'], Real) or isinstance(rule['omit_when'], bool) or not math.isfinite(rule['omit_when']):
            raise ValueError(f'{name}: derivedParams {dest!r} omit_when must be finite numeric')
    for param, rule in params.items():
        if not isinstance(rule, dict):
            raise ValueError(f'{name}: {param} parameter metadata must be a mapping')
        for flag in ('emit_if_supplied', 'strict'):
            if flag in rule and not isinstance(rule[flag], bool):
                raise ValueError(f'{name}: {param} {flag} must be boolean')
        for field in ('simulator_options', 'backend_max'):
            if field in rule and not isinstance(rule[field], dict):
                raise ValueError(f'{name}: {param} {field} must be a mapping')
        for backend, maximum in (rule.get('backend_max') or {}).items():
            if not isinstance(maximum, Real) or isinstance(maximum, bool) or not math.isfinite(maximum):
                raise ValueError(f'{name}: {param} backend_max must be finite numeric')
        for backend, options in (rule.get('simulator_options') or {}).items():
            from silk.simulators import load_simulator_config
            load_simulator_config(backend).emit_options_line(options)
    result = {'paramList': params, 'derivedParams': derived}
    if 'junctionGeometry' in spec:
        rule = _validate_geometry_rule(spec['junctionGeometry'], params)
        result['junction_outputs'] = _JUNCTION_OUTPUTS if rule['mode'] == 'expressions' else ()
        result['junctionGeometry'] = rule
    if 'layoutGeometry' in spec:
        result['layoutGeometry'] = _validate_geometry_rule(
            spec['layoutGeometry'], params, layout=True)
    for param, rule in params.items():
        if 'allowed' in rule:
            _validate_allowed_domain(name, param, rule,
                                     derived_output=param in result.get('junction_outputs', ()),
                                     error_type=domain_error_type)
    if 'mosDerived' in spec and not isinstance(spec['mosDerived'], bool):
        raise ValueError('mosDerived must be boolean')
    if spec.get('PDKDevice') and (
            spec.get('polarity') in ('n', 'p')
            or symbol in ('NFet', 'PFet', 'NFet5T', 'PFet5T')
            or spec.get('mosDerived') is True or 'layoutGeometry' in spec):
        result['mos_derived'] = True
    return result


def resolved(value):
    return value.value if hasattr(value, 'value') else value


def validate_strict(value, param, rule, instance):
    """Opt-in finite integer validation; SPICE literals retain their semantics."""
    if not rule.get('strict'):
        return
    value = resolved(value)
    if isinstance(value, str):
        return
    minimum, maximum = float(rule['minval']), float(rule['maxval'])
    if (not _finite_real(value)
            or (minimum != -1 and value < minimum)
            or (maximum != -1 and value > maximum)
            or not float(value).is_integer()):
        raise CircuitError(f'{instance}: invalid {param}={value!r}; expected a finite integer '
                           f'in catalog range [{rule["minval"]}, {rule["maxval"]}] (-1 means unbounded).')


def parameter_state(device):
    """Return effective parameter values and explicitly present names."""
    if hasattr(device, 'params'):
        defaults = getattr(type(device), '_param_defaults', {})
        return {**defaults, **device.params}, set(device.params)
    values, present = {}, set()
    for name, c in device.param_list.items():
        values[name] = c.default if c.value is None else c.value
        if c.value is not None or c.emission_set:
            present.add(name)
    return values, present


def emission_spec(device):
    return getattr(device, '_emission_spec', {})


def collect_requirements(device, backend, options):
    """Collect default deck options and enforce parameter backend limits."""
    rules = emission_spec(device).get('paramList', {})
    if not rules:
        return
    values, present = parameter_state(device)
    for param, rule in rules.items():
        if param not in present:
            continue
        value = resolved(values[param])
        limits = rule.get('backend_max') or {}
        if backend in limits and (isinstance(value, bool) or not isinstance(value, Real)
                                  or not math.isfinite(value) or value > limits[backend]):
            hint = '' if 'ngspice' in limits else ' Use ngspice for this parameter.'
            raise NotSupportedError(f'{getattr(device, "name", "device")}: {param}={value!r} '
                                    f'is unsupported on {backend}; requires a proven value <= '
                                    f'{limits[backend]}.{hint}')
        options.update((rule.get('simulator_options') or {}).get(backend, {}))


def wrapper_defaults(device):
    """Neutral optional/derived defaults, independent of instance order."""
    spec = emission_spec(device)
    result = {p: rule.get('default', rule.get('minval'))
              for p, rule in spec.get('paramList', {}).items()
              if rule.get('emit_if_supplied')}
    result.update(dict.fromkeys(spec.get('junction_outputs', ()), 0))
    result.update({p: rule['omit_when'] for p, rule in spec.get('derivedParams', {}).items()})
    return result


def _junction_expression(text):
    """Read a checked SPICE literal or wrap an expression for composition."""
    from silk.utils import parse_spice_value

    expr = text.strip()
    if (expr.startswith('{') and expr.endswith('}')
            or expr.startswith("'") and expr.endswith("'")):
        expr = expr[1:-1].strip()
    if not expr:
        return None
    try:
        return parse_spice_value(expr)
    except ValueError:
        return f'({expr})'


def _junction_number(value, scale):
    if not (_finite_real(value) or isinstance(value, Decimal) and value.is_finite()):
        return None
    from numpy import floating
    number = float(str(value)) if isinstance(value, floating) else float(value)
    return number * scale


def junction_override(value, scale, who):
    """Validate and scale an explicit junction parameter."""
    from silk.utils.deck_text import card_text

    value = resolved(value)
    operand = (_junction_expression(card_text(value, who=who)) if isinstance(value, str)
               else _junction_number(value, scale))
    if not isinstance(operand, str) and (not _finite_real(operand) or operand < 0):
        raise CircuitError(f'{who} must be finite and nonnegative')
    return value if isinstance(value, str) else operand


def _evaluate_geometry_expression(source, tree, values):
    """Evaluate numeric operands and substitute symbolic ones by byte span."""
    replacements = []

    def substitute(node, value):
        replacements.append((node.col_offset, node.end_col_offset, str(value).encode('utf-8')))

    def evaluate(node, *, floor_argument=False):
        if isinstance(node, ast.Constant):
            spelling = _junction_span(source, node).lower()
            if b'_' in spelling or spelling.startswith((b'0x', b'0o', b'0b')):
                substitute(node, node.value)
            return node.value
        if isinstance(node, ast.Name):
            value = values[node.id]
            substitute(node, value)
            return None if isinstance(value, str) else value
        if isinstance(node, ast.UnaryOp):
            value = evaluate(node.operand)
            return None if value is None else _UNARY_OPS[type(node.op)](value)
        if isinstance(node, ast.BinOp):
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise ZeroDivisionError
            if left is None or right is None:
                return None
            result = _junction_arithmetic(type(node.op), left, right, floor_argument)
            if not _finite_real(result):
                raise ArithmeticError
            return result

        # The only remaining validated node is floor. Keep the source spelling
        # for a symbolic floor and replace the entire span for a numeric one.
        start = len(replacements)
        value = evaluate(node.args[0], floor_argument=True)
        if value is None:
            return None
        del replacements[start:]
        value = math.floor(value)
        substitute(node, value)
        return value

    value = evaluate(tree)
    if value is not None:
        return value
    for start, end, value in sorted(replacements, reverse=True):
        source = source[:start] + value + source[end:]
    return '{' + source.decode('utf-8') + '}'


def junction_estimates(device, sources, rendered, instance):
    """Estimate missing geometry after all existing parameters were rendered."""
    spec = emission_spec(device)
    missing = [output for output in spec.get('junction_outputs', ()) if output not in rendered]
    if not missing or device._junction_geometry == 'pdk_default':
        return

    rule = spec['junctionGeometry']
    values = dict(rule['constants'])
    for parameter, domain in rule['inputs'].items():
        if parameter in sources:
            raw, scale = sources[parameter]
            raw = resolved(raw)
            value = _junction_expression(rendered[parameter])
            if not isinstance(raw, str) and not _finite_real(_junction_number(raw, scale)):
                value = None
        else:
            value = spec['paramList'][parameter].get('default')
        if _finite_real(value) and value > 0:
            if domain == 'positive_length':
                values[parameter] = float(value)
                continue
            if float(value).is_integer():
                values[parameter] = int(value)
                continue
        if isinstance(value, str):
            values[parameter] = value
            continue
        raise CircuitError(f'{instance}: invalid {parameter} for junction geometry ({domain})')

    family = getattr(device, 'device_name', type(device).__name__)
    for output in missing:
        source, tree = rule['expressions'][output]
        try:
            value = _evaluate_geometry_expression(source, tree, values)
        except ArithmeticError:
            raise CircuitError(
                f'{instance} ({family}): estimated {output} has invalid arithmetic') from None
        if not isinstance(value, str) and (not _finite_real(value) or value <= 0):
            raise CircuitError(f'{instance} ({family}): estimated {output} must be finite and positive')
        yield output, value
