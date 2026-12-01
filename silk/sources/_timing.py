"""Reject source timing syntax that the selected SPICE backend cannot honor."""
from silk.exceptions import DeckTextError, NotSupportedError
from silk.simulation._ngspice_compat import NgspiceCompatibility
from silk.sources.classes import CurrentSource, VoltageSource
from silk.sources.waveforms import PWL, Pulse, SFFM, AM, TransientNoise, RandomSource
from silk.utils._utils import _parse_si


def _support_entry(*conditions, versions=None, reason=None, unsupported=False):
    status = 'conditional' if conditions or versions is not None else 'supported'
    return {'status': 'unsupported' if unsupported else status, 'versions': versions,
            'conditions': list(conditions), 'reason': reason}


def _waveform_support(source_cls, waveform_cls):
    """Describe waveform restrictions without selecting a simulator binary."""
    ngspice = _support_entry()
    xyce = _support_entry()
    if issubclass(waveform_cls, SFFM):
        policy = NgspiceCompatibility(None)
        ngspice = _support_entry(
            versions={'exact': list(policy.policy['waveforms_verified'])},
            reason='SFFM is verified only on the exact ngspice releases listed; '
                   'use explicit PWL points on other releases.')
        xyce = _support_entry({
            'kind': 'resolved_zero', 'parameters': ['phasec', 'phases'],
            'reason': 'Both SFFM phases must resolve to zero.',
        })
    elif issubclass(waveform_cls, AM):
        policy = NgspiceCompatibility(None)
        ngspice = _support_entry({
            'kind': 'resolved_zero', 'parameters': ['phases'],
            'when': {'versions': {'below': policy.since('am_new_order')}},
            'reason': 'This ngspice release ignores AM phase; phases must resolve to zero.',
        }, versions={'min': policy.minimum},
            reason='AM requires an identifiable ngspice release at or above the minimum.')
    if issubclass(waveform_cls, (AM, TransientNoise, RandomSource)):
        xyce = _support_entry(
            unsupported=True, reason=f'Xyce does not support {waveform_cls.__name__}; '
            'a DC clause can silently hide the waveform. Use ngspice.')
    elif issubclass(waveform_cls, PWL):
        if issubclass(source_cls, CurrentSource):
            policy = NgspiceCompatibility(None)
            ngspice = _support_entry({
                'kind': 'version_if_present', 'parameters': ['r', 'td'],
                'versions': {'min': policy.since('current_pwl_timing')},
                'reason': 'Current-source PWL r/td requires an identifiable ngspice '
                          'release at or above the minimum.',
            })
        xyce = _support_entry({
            'kind': 'absent', 'parameters': ['td'],
            'reason': 'Xyce does not support the PWL td suffix; use explicit delayed points.',
        }, {
            'kind': 'continuous_repeat_join', 'parameters': ['r'],
            'reason': 'A repeated Xyce PWL requires equal repeat-start and final values.',
        })
    elif issubclass(waveform_cls, Pulse):
        xyce = _support_entry({
            'kind': 'absent', 'parameters': ['np'],
            'reason': 'Xyce does not support the Pulse np token; leave np unset or use '
                      'explicit finite PWL points.',
        })
    analyses = [analysis for analysis, method in [('dc', 'initial_value'), ('tran', 'to_numpy')]
                if callable(getattr(waveform_cls, method, None))]
    if analyses:
        behavioral = _support_entry({
            'kind': 'analysis', 'analyses': analyses,
            'reason': None if 'tran' in analyses else
            'This waveform has no NumPy transient model; use DC, SPICE or explicit PWL points.',
        })
    else:
        behavioral = _support_entry(unsupported=True, reason='This waveform has no behavioral model.')
    return {'ngspice': ngspice, 'xyce': xyce, 'behavioral': behavioral}


def _phase_value(wave, field):
    try:
        return _parse_si(wave._resolve(field))
    except DeckTextError:
        raise
    except (TypeError, ValueError):
        return None


def emitted_waveform(source):
    """Return the one authored waveform, refusing conflicting slots."""
    if isinstance(source, (VoltageSource, CurrentSource)):
        return source.selected_waveform()


def validate_source_timing(source, backend):
    """Reject timing syntax the selected backend cannot honor."""
    wave = emitted_waveform(source)
    if wave is None or backend not in ('ngspice', 'xyce'):
        return
    support = _waveform_support(type(source), type(wave))[backend]
    conditions = support['conditions']
    if backend == 'ngspice' and support['versions'] is not None:
        policy = NgspiceCompatibility()
        version = policy.version
        verified = policy.verified_waveforms_label
        if 'exact' in support['versions'] and not policy.waveforms_verified:
            raise NotSupportedError(
                f'ngspice {version or "(version unknown)"} cannot emit '
                f'{type(wave).__name__} for {type(source).__name__} '
                f'{source.name!r}; only ngspice {verified} is verified for these '
                'waveforms. Newer releases start SFFM at 0 and clamp the modulation depth. '
                f'Select ngspice {verified} with SILK_NGSPICE_BIN or use '
                'a supported waveform such as explicit PWL points.')
        if 'min' in support['versions'] and (policy.release is None or policy.below_minimum):
            raise NotSupportedError(
                f'ngspice {version or "(version unknown)"} cannot emit AM for '
                f'{type(source).__name__} {source.name!r}; the version table '
                f'requires an identifiable ngspice release >= {policy.minimum}. '
                'Select a supported binary with SILK_NGSPICE_BIN or use '
                'explicit PWL points.')
        if conditions and not policy.has('am_new_order'):
            field, = conditions[0]['parameters']
            if _phase_value(wave, field) != 0:
                raise NotSupportedError(
                    f'ngspice {version} source {source.name!r}: AM phases must '
                    'resolve to zero; this version ignores the phase token. '
                    'Use phases=0 or explicit PWL points.')
    if support['status'] == 'unsupported':
        raise NotSupportedError(
            f'Xyce does not support {type(wave).__name__} for '
            f'{type(source).__name__} {source.name!r}; a DC clause can make '
            "Xyce silently ignore the waveform. Use simulator='ngspice'.")
    for condition in conditions:
        kind = condition['kind']
        parameters = condition['parameters']
        if backend == 'xyce' and kind == 'resolved_zero':
            for field in parameters:
                if _phase_value(wave, field) == 0:
                    continue
                raise NotSupportedError(
                    f'Xyce source {source.name!r}: SFFM {field} must resolve to zero; '
                    'nonzero or unresolved phases are not supported by this backend.')
        elif kind == 'version_if_present' and any(
                getattr(wave, field) is not None for field in parameters):
            policy = NgspiceCompatibility()
            version = policy.version
            release = policy.since('current_pwl_timing')
            if not policy.has('current_pwl_timing'):
                raise NotSupportedError(
                    f'ngspice {version or "(version unknown)"} cannot emit PWL '
                    f'r/td for CurrentSource {source.name!r}; ngspice >= {release} '
                    'is required. Point SILK_NGSPICE_BIN at a supported binary '
                    'or use explicit delayed/repeated points without r or td.')
        elif kind == 'absent':
            field, = parameters
            if getattr(wave, field) is None:
                continue
            if field == 'np':
                raise NotSupportedError(
                    f'Xyce does not support Pulse np for source {source.name!r}; '
                    'use np=None for unlimited pulses or an explicit finite PWL.')
            raise NotSupportedError(
                f'{backend} does not support the emitted PWL r/td syntax for '
                f'{type(source).__name__} {source.name!r}. Use explicit delayed/'
                'repeated points without r or td.')
        elif kind == 'continuous_repeat_join':
            field, = parameters
            if getattr(wave, field) is None:
                continue
            repeat = _parse_si(wave._resolve(field))
            # Xyce retains the final value at exact joins; NumPy follows the
            # repeat-start value after the first traversal. Evaluation validates r.
            start_value = wave.to_numpy([repeat])[0]
            if start_value != float(wave.points[-1][1]):
                raise NotSupportedError(
                    f'Xyce PWL repeat join for source {source.name!r} is discontinuous '
                    'and differs from the NumPy model at exact joins. Use equal '
                    'repeat-start/final values or explicit repeated points.')
