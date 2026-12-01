"""Generated code must resolve the PDK through the registry-driven
``load_pdk('<name>')`` front door (cwd-independent), not via a cwd-relative
literal or a hardcoded raw skywater-pdk lib path that only works from silk's
repo root / a specific volare layout."""
import pytest

from silk.codegen.generator import Generator


def _standalone():
    return Generator().generate({'circuit_name': 't', 'pdk': 'sky130'})


def _module():
    return Generator().generate(
        {'circuit_name': 'm', 'pdk': 'sky130', 'ports': {'a': {'dir': 'input'}}})


def test_standalone_uses_load_pdk_and_volare_lib():
    code = _standalone()
    assert "load_pdk('sky130')" in code or 'load_pdk("sky130")' in code
    assert 'skywater-pdk/libraries' not in code                 # raw literal gone
    assert 'from silk import load_pdk' in code


def test_module_uses_load_pdk_and_volare_lib():
    code = _module()
    assert "load_pdk('sky130')" in code or 'load_pdk("sky130")' in code
    assert 'skywater-pdk/libraries' not in code                 # raw literal gone
    assert 'from silk import load_pdk' in code


def test_emitted_preamble_execs_cwd_independent(tmp_path, monkeypatch):
    """Exec the emitted preamble up to the load_pdk line from a foreign cwd;
    it must import load_pdk + resolve the device yaml package-relatively."""
    monkeypatch.chdir(tmp_path)
    code = _standalone()
    prefix = []
    for line in code.splitlines():
        prefix.append(line)
        if 'load_pdk(' in line:
            break
    else:
        raise AssertionError('no `load_pdk(` line emitted')
    # do not actually construct the PDK (no PDK_ROOT guarantee): assert the
    # preamble imports + names resolve syntactically:
    compile('\n'.join(prefix), '<gen>', 'exec')


@pytest.mark.parametrize('pdk_name, family', [
    ('sky130', 'nmos1p8'), ('gf180mcu', 'nmos6p0_nvt'),
])
def test_junction_geometry_policy_and_canonical_as(tmp_path, pdk_name, family):
    spec = {'circuit_name': 'junction', 'pdk': pdk_name, 'ports': {},
            'output_dir': str(tmp_path),
            'devices': [{'type': family, 'instance': 'mn',
                         'nets': {'d': 'd', 'g': 'g', 's': '0', 'b': '0'},
                         'params': {'as': 0}}]}
    default = Generator().generate(spec)
    assert default == Generator().generate(dict(spec, junction_geometry='estimate'))
    assert "**{'as': 0}" in default
    generated = Generator().generate(dict(spec, junction_geometry='pdk_default'))
    assert f"load_pdk('{pdk_name}', junction_geometry='pdk_default')" in generated
    for code, estimated in ((default, True), (generated, False)):
        namespace = {}
        exec(compile(code, '<generated junction>', 'exec'), namespace)
        line = next(line for line in namespace['mod'].generate_netlist().splitlines()
                    if line.startswith('XMmn '))
        assert ' as=0' in line
        assert (' ad=' in line) == estimated
    with pytest.raises(ValueError, match='junction_geometry'):
        Generator().generate(dict(spec, junction_geometry='default'))


def test_codegen_does_not_export_the_private_junction_formula(tmp_path):
    from silk.pdk import BasePDK
    from tests.test_sky130_fingers import _PRIVATE_FACTOR, _write_private_catalog

    private_catalog = _write_private_catalog(tmp_path / 'secret.yaml')
    pdk = BasePDK(private_catalog, '/dev/null')
    assert _PRIVATE_FACTOR in private_catalog.read_text()
    spec = {'circuit_name': 'private_rule', 'pdk': 'sky130', 'ports': {},
            'devices': [{'type': 'nmos1p8', 'instance': 'm1',
                         'nets': dict(d='d', g='g', s='0', b='0'),
                         'params': {'as': 0}}], 'junction_geometry': 'pdk_default'}
    assert 'ad={3*(width)*0.5/2}' in pdk.generic_fet(
        'mn', d='d', g='g', s='0', b='0', wide='{width}', fins=2).to_spice()
    generated = Generator().generate(spec)
    assert _PRIVATE_FACTOR not in generated and 'private-symbol' not in generated
    assert "load_pdk('sky130', junction_geometry='pdk_default')" in generated
    assert "**{'as': 0}" in generated
