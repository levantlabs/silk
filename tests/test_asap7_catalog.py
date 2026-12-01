"""ASAP7 construction and emission without an installed model library."""
import copy
import json
import pickle
from pathlib import Path

import pytest
import yaml

from silk import export_schema, load_pdk
from silk.circuit.modules import Module
from silk.circuit.ports import PortDir
from silk.exceptions import CircuitError, NotSupportedError
from silk.layout.area_model import compute_device_area
from silk.simulation import Op

DEVICES = tuple(f'{polarity}mos_{flavor}' for polarity in 'np'
                for flavor in ('lvt', 'rvt', 'slvt', 'sram'))
PINS = dict(d='d', g='g', s='s', b='s')


@pytest.fixture
def pdk(tmp_path):
    return load_pdk('asap7', pdk_root=tmp_path / 'absent')


def make_dut(pdk, tmp_path, *, backend='ngspice', m=1, device='nmos_rvt'):
    dut = Module('asap7', str(tmp_path), 'dut.cir', pdk_details=pdk, module_name='dut')
    dut.define_module_ports({'d': PortDir.OUT, 'g': PortDir.IN, 's': PortDir.GROUND})
    dut.simulator = backend
    # Direct netlist generation uses the bench module backend.
    dut.add(getattr(pdk, device)('M1', **PINS, l=0.02, nfin=3, m=m))
    tb = dut.create_test('op')
    tb.add_module_under_test({'d': 'd', 'g': 'g', 's': '0'})
    tb.netlist.simulator = backend
    tb.add_sim_type(Op())
    return dut, tb


def deck(tb, corner='tt'):
    tb.netlist.generate_netlist(corner=corner)
    return Path(tb.netlist._run_files.netlist_path).read_text()


def test_catalog(pdk):
    assert set(pdk.model_names) == set(DEVICES)
    assert pdk.default_corner == 'tt'


@pytest.mark.parametrize('device', DEVICES)
def test_device_deck(pdk, tmp_path, device):
    _, tb = make_dut(pdk, tmp_path, m=1, device=device)
    assert f'XM1 d g s s {device} l=20n nfin=3 m=1\n' in deck(tb)


@pytest.mark.parametrize('params, error, name', [
    ({'l': 0.024}, CircuitError, 'l'),
    ({'nfin': 1.5}, CircuitError, 'nfin'),
    ({'nfin': True}, CircuitError, 'nfin'),
    ({'nfin': 0}, CircuitError, 'nfin'),
    ({'m': 1.5}, CircuitError, 'm'),
    ({'m': True}, CircuitError, 'm'),
    ({'m': 0}, CircuitError, 'm'),
    ({'w': 1}, TypeError, 'w'),
])
def test_invalid_factory_parameters(pdk, params, error, name):
    with pytest.raises(error, match=rf'\b{name}\b'):
        pdk.nmos_rvt('M1', **PINS, **params).to_spice()


def test_legacy_length_validation(pdk, tmp_path):
    dut = Module('asap7', str(tmp_path), 'dut.cir', pdk_details=pdk)
    with pytest.warns(DeprecationWarning, match='add_element'):
        with pytest.raises(CircuitError, match=r'\bl\b'):
            dut.add_element(pdk.nmos_rvt, 'M1', nets=PINS, parameters={'l': 0.024})
            dut.generate_netlist()


def test_area_and_schema(pdk, tmp_path):
    dut, _ = make_dut(pdk, tmp_path)
    device = dut.elem_dict['M1']['device']
    with pytest.raises(NotSupportedError, match='no verified layoutGeometry'):
        compute_device_area(device)
    schema = export_schema(pdk, include_metadata=False)
    assert set(schema) == set(DEVICES)
    assert json.loads(json.dumps(schema))['nmos_rvt']['pdk_model'] == 'nmos_rvt'


@pytest.mark.parametrize('backend', ['ngspice', 'xyce'])
def test_backend_deck_and_addresses(pdk, tmp_path, backend):
    dut, tb = make_dut(pdk, tmp_path, backend=backend)
    for corner in ('tt', 'ff', 'ss'):
        text = deck(tb, corner)
        assert f'/asap7/libs.tech/{backend}/models/asap7.lib" {corner}' in text
        assert ('pre_osdi' in text) == (backend == 'ngspice')
    if backend == 'ngspice':
        assert 'pre_osdi ' + pdk.osdi_files[0] in text
        expected = ('@n.xdut.XM1.n1[ids]', '@n.xdut.XM1.n1[vdssat]', '@n.xdut.XM1.n1[gm]')
    else:
        expected = ('ID(XDUT:XM1:M1)', 'N(XDUT:XM1:M1:VDSSAT)', 'N(XDUT:XM1:M1:GM)')
        for parameter in ('gmbs', 'cgg', 'cgs', 'cgd'):
            with pytest.raises(ValueError, match=parameter):
                tb.device_probe_address(f'M1:{parameter}')

    assert tuple(tb.device_probe_address(f'M1:{key}')['address']
                 for key in ('id', 'vdsat', 'gm')) == expected

    from silk.circuit.modules_results import resolve_probe_device_lines

    probes = [('M1', key) for key in ('id', 'vdsat', 'gm')]
    for restored in (copy.deepcopy(dut), pickle.loads(pickle.dumps(dut))):
        assert resolve_probe_device_lines(restored, probes, backend) == list(expected)


@pytest.mark.parametrize('backend', ['ngspice', 'xyce'])
def test_backend_refuses_multiplicity(pdk, tmp_path, backend):
    _, tb = make_dut(pdk, tmp_path, backend=backend, m=2)
    with pytest.raises(NotSupportedError, match=rf'm=2.*unsupported on {backend}.*<= 1\.$'):
        deck(tb)


def test_region_policy():
    path = Path(__file__).resolve().parents[1] / 'silk/circuit/data/region-thresholds.default.yaml'
    policies = yaml.safe_load(path.read_text())['pdks']
    assert policies['asap7'] == policies['gf180mcu'] == policies['sg13g2']
