"""``Module.save_device_params`` (TASK-330.3) — MOS device operating-point
parameter capture on a dedicated op-point solve, mapped back through
``NgspiceBackend.device_op_vectors``.

Netlist-string tests (no simulator) live in ``TestEmissionNoSimulator``.
Real-ngspice coverage (``TestRealNgspice``, both ngspice 42 and 47 —
parametrized via ``$SILK_NGSPICE_BIN``) covers the
``tran_plus_op_fixed.sp`` shape, the 'op1' data,
and the ammeter-wrapper matcher. See
``tests/fixtures/op_point/README.md`` for the hand-written-deck probe this
implementation is built from.
"""
import os

import pytest

from silk.circuit.modules import Module
from silk.pdk.basepdk import BasePDK
from silk import sources
from silk.simulation import analysis
from silk.simulation.backend import SimulatorBackend, DEVICE_OP_PARAMS, RawResult
from silk.exceptions import SimulationError
from silk.signals.rawfile import read_rawfile

from tests._env import needs_pdk, needs_pdk_named, needs_ngspice, needs_osdi_runnable
from tests._env import HAVE_XYCE, scratch_dir

_PDK_YAML = os.path.join(os.path.dirname(__file__), '..', 'silk', 'pdk', 'data',
                         'skywater_130_device_details.yaml')
_FIXTURES = os.path.join(os.path.dirname(__file__), 'fixtures', 'op_point')


def _pdk(lib='/fake/sky130.lib.spice'):
    return BasePDK(_PDK_YAML, library_location=lib)


def _single_nmos_tb(lib='/fake/sky130.lib.spice'):
    tb = Module('PDK_skywater130', scratch_dir(), 'op_params_tb.cir',
                pdk_details=_pdk(lib), module_name=None)
    tb.add(_pdk(lib).nmos1p8('M1', d='vd', g='vg', s='0', b='0', w=1.0, l=0.15, m=1))
    tb.add_source(sources.VoltageSource('vd', positive='vd', negative='0', dc=1.0))
    tb.add_source(sources.VoltageSource('vg', positive='vg', negative='0', dc=1.0))
    return tb


def _gen(tb):
    deck_path = tb.generate_netlist(corner='tt')
    with open(deck_path) as fh:
        return fh.read()


# ---------------------------------------------------------------------------
# Netlist-string tests — no simulator.
# ---------------------------------------------------------------------------
class TestEmissionNoSimulator:
    def test_flag_off_is_unchanged(self):
        """With save_device_params disabled, no '@' or interactive-op lines
        are emitted. The existing golden/emission suites also pin the exact
        bytes."""
        tb = _single_nmos_tb()
        tb.add_sim_type(analysis.Transient(step=1e-9, stop=10e-9))
        deck = _gen(tb).lower()
        assert '@m.' not in deck
        assert '\nop\n' not in deck
        assert 'op1' not in deck

    def test_flag_on_adds_at_saves_and_interactive_op(self):
        tb = _single_nmos_tb()
        tb.add_sim_type(analysis.Transient(step=1e-9, stop=10e-9))
        tb.save_device_params = True
        deck = _gen(tb).lower()
        assert '@m.xmm1.msky130_fd_pr__nfet_01v8[id]' in deck
        # cgso/cgdo/cgbo are undeclared on sky130 because BSIM4
        # fills these overlap caps only after a .tran
        # has run in the same ngspice session. Op, AC and DC report a silent
        # zero for them, so only 14 of the 17 recognised names get a save line
        # (TASK-330.4).
        undeclared = {'cgso', 'cgdo', 'cgbo'}
        for param in set(DEVICE_OP_PARAMS) - undeclared:
            assert f'[{param}]' in deck
        for param in undeclared:
            assert f'[{param}]' not in deck
        assert '\nop\n' in deck
        assert 'write ' in deck and 'tran1.all op1.all' in deck

    def test_flag_on_with_op_declared_suppresses_the_op_card(self):
        """No netlist-level '.op' card ever coexists with save_device_params
        -- not even when the user declares Op() themselves (TASK-330.3 probe,
        tran_plus_op_fixed.sp: a pre-existing '.op' card claims 'op1' during
        the first run and strands the '@' params in a phantom 'op2')."""
        tb = _single_nmos_tb()
        tb.add_sim_type(analysis.Transient(step=1e-9, stop=10e-9))
        tb.add_sim_type(analysis.Op())
        tb.save_device_params = True
        deck = _gen(tb)
        lines = [l.strip().lower() for l in deck.splitlines()]
        assert '.op' not in lines            # no netlist-level card
        assert lines.count('op') == 1        # exactly one interactive op

    def test_flag_on_op_only_suppresses_the_op_card_too(self):
        tb = _single_nmos_tb()
        tb.add_sim_type(analysis.Op())
        tb.save_device_params = True
        deck = _gen(tb)
        lines = [l.strip().lower() for l in deck.splitlines()]
        assert '.op' not in lines
        assert lines.count('op') == 1
        # Op()-only stays a genuinely single-plot deck (op1 is the only
        # plot either way), so the bare `write <path>` form is kept -- no
        # plot names on the write line.
        write_lines = [l for l in deck.splitlines() if l.strip().lower().startswith('write ')]
        assert len(write_lines) == 1
        assert '.all' not in write_lines[0]

    def test_incompatible_with_save_device_currents_raises(self):
        tb = _single_nmos_tb()
        tb.add_sim_type(analysis.Transient(step=1e-9, stop=10e-9))
        tb.save_device_params = True
        tb.save_device_currents = True
        with pytest.raises(SimulationError, match='save_device_params.*save_device_currents'):
            _gen(tb)

    def test_incompatible_with_ammeter_wrapper_method_too(self):
        """Any terminal_current_method -- savecurrents is only the default."""
        tb = _single_nmos_tb()
        tb.add_sim_type(analysis.Transient(step=1e-9, stop=10e-9))
        tb.save_device_params = True
        tb.save_device_currents = True
        tb.terminal_current_method = 'ammeter_wrapper'
        with pytest.raises(SimulationError, match='save_device_params.*save_device_currents'):
            _gen(tb)

    def test_xyce_rejects_the_switch_on_a_non_op_analysis(self):
        """Xyce supports
        save_device_params, but ONLY when Op() is the deck's one analysis --
        appending N()/ID() to a '.print tran' or a multi-point '.print dc'
        would record device columns at every solve point, which is
        forbidden regardless of backend. NotSupportedError, not the old
        blanket 'ngspice-only' SimulationError."""
        from silk.exceptions import NotSupportedError
        tb = _single_nmos_tb()
        tb.simulator = 'xyce'
        tb.add_sim_type(analysis.Transient(step=1e-9, stop=10e-9))
        tb.save_device_params = True
        with pytest.raises(NotSupportedError, match='save_device_params on Xyce requires Op'):
            _gen(tb)

    def test_xyce_op_only_adds_n_id_print_terms(self):
        """TASK-330.5: Op()-only + save_device_params on Xyce emits
        additive N()/ID() '.print dc' terms for the 8-name capability set
        (XYCE_OP_CAPABILITY), never gmbs/the capacitances -- built from
        elem_dict via xyce_op_print_terms, same discipline as ngspice's
        device_op_save_lines (guess nothing; Xyce aborts the WHOLE run on
        one unresolvable .print symbol)."""
        tb = _single_nmos_tb()
        tb.simulator = 'xyce'
        tb.add_sim_type(analysis.Op())
        tb.save_device_params = True
        deck = _gen(tb).upper()
        qualified = 'XMM1:MSKY130_FD_PR__NFET_01V8'
        for param in ('GM', 'VTH', 'VDSAT', 'GDS', 'VGS', 'VDS', 'VBS'):
            assert f'N({qualified}:{param})' in deck
        assert f'ID({qualified})' in deck
        # Never asked for on Xyce (unavailable, confirmed by TASK-330.1's spike).
        for param in ('GMBS', 'CGG', 'CGS', 'CGD', 'CGSO', 'CGDO', 'CGBO'):
            assert f':{param})' not in deck
        assert '.print dc format=raw' in deck.lower()


# ---------------------------------------------------------------------------
# Ammeter matcher -- device_op_vectors reads through a nested ammeter-wrapper
# nesting ('.xmdev' segment) fine on its own; the SILK-LEVEL combination
# (save_device_params + save_device_currents/ammeter_wrapper) is refused
# above, so this proves the READ side against a hand-written fixture that
# Silk did not generate.
# ---------------------------------------------------------------------------
class TestAmmeterMatcher:
    @pytest.mark.parametrize('engine', ['ngspice42', 'ngspice47'])
    def test_device_op_vectors_reads_through_the_xmdev_nesting(self, engine):
        path = os.path.join(_FIXTURES, f'{engine}_tran_ammeter_noSC_withparams.raw')
        raw = RawResult(native=read_rawfile(path), source_path=path)
        backend = SimulatorBackend.get('ngspice')
        vecs = backend.device_op_vectors(raw, 'xdut', 'xmmm1')
        assert set(vecs) == set(DEVICE_OP_PARAMS)
        # Only id/gm/vth were saved in this fixture (see its .sp); the rest
        # are absent vectors, i.e. nan -- never a missing key, never 0.
        assert vecs['id'] == pytest.approx(6.942150413922116e-05, rel=1e-6)
        assert vecs['gm'] == pytest.approx(0.00038250867934364453, rel=1e-6)
        assert vecs['vth'] == pytest.approx(0.7693912887284248, rel=1e-6)
        import math
        for param in set(DEVICE_OP_PARAMS) - {'id', 'gm', 'vth'}:
            assert math.isnan(vecs[param]), f'{param} should be nan (not saved)'

    def test_no_op_plot_returns_empty_dict(self):
        path = os.path.join(_FIXTURES, 'ngspice42_tran_baseline_off.raw')
        raw = RawResult(native=read_rawfile(path), source_path=path)
        backend = SimulatorBackend.get('ngspice')
        assert backend.device_op_vectors(raw, 'xdut', 'xmmmn') == {}


# ---------------------------------------------------------------------------
# Real ngspice, both versions: tran, ac,
# dc, Op-only, Op+tran, plus (above) the ammeter matcher.
# ---------------------------------------------------------------------------
_NGSPICE_47 = os.path.expanduser('~/ngspice/ngspice-47/bin/ngspice')


def _ngspice_bins():
    bins = [None]                                    # None = system default (42)
    if os.path.isfile(_NGSPICE_47) and os.access(_NGSPICE_47, os.X_OK):
        bins.append(_NGSPICE_47)
    return bins


pytestmark_real = [pytest.mark.slow, needs_pdk, needs_ngspice]


@pytest.mark.slow
@needs_pdk
@needs_ngspice
@pytest.mark.parametrize('ngspice_bin', _ngspice_bins(),
                         ids=lambda b: 'ngspice47' if b else 'ngspice42')
class TestRealNgspice:
    def _tb(self, monkeypatch, ngspice_bin):
        if ngspice_bin:
            monkeypatch.setenv('SILK_NGSPICE_BIN', ngspice_bin)
        else:
            monkeypatch.delenv('SILK_NGSPICE_BIN', raising=False)
        return _single_nmos_tb(os.path.expanduser(
            '~/pdk/sky130A/libs.tech/ngspice/sky130.lib.spice'))

    # -- condition 2 (no ergonomics cost) + condition 3 (op1 content) -------
    def test_tran_ergonomics_and_op1_content(self, monkeypatch, ngspice_bin):
        off = self._tb(monkeypatch, ngspice_bin)
        off.add_sim_type(analysis.Transient(step=1e-9, stop=10e-9))
        off.simulate(corner='tt')
        off_sig = off.load_signal('vg')
        off_names = set(off.get_signal_names())

        on = self._tb(monkeypatch, ngspice_bin)
        on.add_sim_type(analysis.Transient(step=1e-9, stop=10e-9))
        on.save_device_params = True
        on.simulate(corner='tt')

        # Condition 2: no analysis= needed, identical data to switch-off.
        on_sig = on.load_signal('vg')
        assert list(on_sig.y) == pytest.approx(list(off_sig.y))
        assert len(on_sig.y) == len(off_sig.y)

        # Condition 3: op1 holds every node/branch vector the switch-off
        # tran1 had (same names, 'all' still in force) PLUS the '@' params.
        backend = SimulatorBackend.get('ngspice')
        vecs = backend.device_op_vectors(on._raw, '', 'XMM1')
        assert set(vecs) == set(DEVICE_OP_PARAMS)
        import math
        # cgso/cgdo/cgbo are DELIBERATELY undeclared on sky130 nmos1p8/pmos1p8
        # (BSIM4 fills these overlap caps only after
        # a transient has run in the SAME ngspice session -- reporting a
        # SILENT 0, not nan, outside one; declaring them would put a
        # not-really-measured number on the table). 14 of 17 populate here
        # (TASK-330.4).
        unavailable = {'cgso', 'cgdo', 'cgbo'}
        nans = {k for k, v in vecs.items() if math.isnan(v)}
        assert nans == unavailable, f"expected exactly {unavailable} nan"
        for k in set(DEVICE_OP_PARAMS) - unavailable:
            assert not math.isnan(vecs[k]), f"{k} should be readable"

    def test_ac_ergonomics(self, monkeypatch, ngspice_bin):
        on = self._tb(monkeypatch, ngspice_bin)
        on.add_sim_type(analysis.AC(variation='dec', points=10, fstart=1e3, fstop=1e9))
        on.save_device_params = True
        on.simulate(corner='tt')
        sig = on.load_signal('vg')             # no analysis= -- must not raise
        assert len(sig.y) > 0
        backend = SimulatorBackend.get('ngspice')
        vecs = backend.device_op_vectors(on._raw, '', 'XMM1')
        assert vecs['id'] == pytest.approx(6.942150413922116e-05, rel=1e-3)

    def test_dc_ergonomics(self, monkeypatch, ngspice_bin):
        on = self._tb(monkeypatch, ngspice_bin)
        on.add_sim_type(analysis.DC(source='Vvg', start=0.0, stop=1.8, step=0.1))
        on.save_device_params = True
        on.simulate(corner='tt')
        sig = on.load_signal('vd')
        assert len(sig.y) > 0
        backend = SimulatorBackend.get('ngspice')
        vecs = backend.device_op_vectors(on._raw, '', 'XMM1')
        assert vecs['vth'] == pytest.approx(0.7693912887284248, rel=1e-3)

    def test_op_only(self, monkeypatch, ngspice_bin):
        """An Op()-only bench has no preceding .tran in the same ngspice
        session, so BSIM4 reported cgso/cgdo/cgbo as a silent 0 rather
        than a zero-length/nan vector -- every other declared param stayed
        identical to a .tran bench's own values. Undeclaring the three on
        sky130 (same set already excluded on gf180mcu, for a different,
        zero-length reason) makes them nan/absent here regardless of which
        analysis ran, never a real-looking-but-wrong 0."""
        on = self._tb(monkeypatch, ngspice_bin)
        on.add_sim_type(analysis.Op())
        on.save_device_params = True
        on.simulate(corner='tt')
        sig = on.load_signal('vd')             # single plot either way
        assert len(sig.y) == 1
        backend = SimulatorBackend.get('ngspice')
        vecs = backend.device_op_vectors(on._raw, '', 'XMM1')
        import math
        unavailable = {'cgso', 'cgdo', 'cgbo'}
        nans = {k for k, v in vecs.items() if math.isnan(v)}
        assert nans == unavailable, f"expected exactly {unavailable} nan"
        for k in set(DEVICE_OP_PARAMS) - unavailable:
            assert not math.isnan(vecs[k]), f"{k} should be readable"

    def test_run_test_flow_propagates_the_switch(self, monkeypatch, ngspice_bin):
        """Module.run_test()'s testbench flow (docs 'Flow B') copies
        save_device_currents/terminal_current_method onto the live netlist
        at every run (module_test.py's _build_run_spec); save_device_params
        needs the identical propagation line or setting the switch on the
        OWNER Module before run_test() silently does nothing, since run_test
        drives a separate ModuleTestbench-owned netlist Module instance."""
        if ngspice_bin:
            monkeypatch.setenv('SILK_NGSPICE_BIN', ngspice_bin)
        else:
            monkeypatch.delenv('SILK_NGSPICE_BIN', raising=False)
        from silk.circuit.circuit_elements import PortDir
        pdk = _pdk(os.path.expanduser(
            '~/pdk/sky130A/libs.tech/ngspice/sky130.lib.spice'))
        tmp = scratch_dir()
        # create_test() tests the module it is called ON (which must be a
        # subcircuit -- add_module_under_test instantiates self.module as
        # 'dut'), not a separate module passed in.
        mod = Module('PDK_skywater130', tmp, 'opdut.cir', pdk_details=pdk,
                     module_name='opdut')
        mod.define_module_ports({'d': PortDir.OUT, 'g': PortDir.IN,
                                 's': PortDir.GROUND, 'b': PortDir.GROUND})
        mod.add(pdk.nmos1p8('M1', d='d', g='g', s='s', b='b', w=1.0, l=0.15, m=1))

        test = mod.create_test('opparams')
        test.add_module_under_test({'d': 'vd', 'g': 'vg', 's': '0', 'b': '0'})
        test.add_source(sources.VoltageSource('vd', positive='vd', negative='0', dc=1.0))
        test.add_source(sources.VoltageSource('vg', positive='vg', negative='0', dc=1.0))
        test.add_sim_type(analysis.Transient(step=1e-9, stop=10e-9))

        mod.save_device_params = True
        report = mod.run_test('opparams', corner='tt')
        tb_netlist = report.sim_results
        assert tb_netlist.save_device_params is True   # propagated, not default False

        backend = SimulatorBackend.get('ngspice')
        vecs = backend.device_op_vectors(tb_netlist._raw, 'xdut', 'XMM1')
        import math
        # Undeclared on sky130 because BSIM4 needs a preceding .tran (TASK-330.4).
        unavailable = {'cgso', 'cgdo', 'cgbo'}
        nans = {k for k, v in vecs.items() if math.isnan(v)}
        assert nans == unavailable, (
            "save_device_params on the OWNER module must reach the testbench "
            f"netlist run_test() actually emits/simulates; expected exactly "
            f"{unavailable} nan")

    def test_undeclared_device_still_yields_a_rawfile(self, monkeypatch, ngspice_bin):
        """A device whose model declares
        no op_params gets no '@' saves and must NEVER cost the caller their
        rawfile. Explicitly remove the fixture's declaration so this safety
        check survives additions to the shipped catalog."""
        if ngspice_bin:
            monkeypatch.setenv('SILK_NGSPICE_BIN', ngspice_bin)
        else:
            monkeypatch.delenv('SILK_NGSPICE_BIN', raising=False)
        pdk = _pdk(os.path.expanduser(
            '~/pdk/sky130A/libs.tech/ngspice/sky130.lib.spice'))
        tb = Module('PDK_skywater130', scratch_dir(), 'undeclared_tb.cir',
                    pdk_details=pdk, module_name=None)
        device = pdk.nmos1p8_lvt('M1', d='vd', g='vg', s='0', b='0', w=1.0, l=0.15, m=1)
        device._op_params = None
        device._op_internal_name = None
        device._op_backends = None
        tb.add(device)
        tb.add_source(sources.VoltageSource('vd', positive='vd', negative='0', dc=1.0))
        tb.add_source(sources.VoltageSource('vg', positive='vg', negative='0', dc=1.0))
        tb.add_sim_type(analysis.Transient(step=1e-9, stop=10e-9))
        tb.save_device_params = True
        with pytest.warns(UserWarning, match='save_device_params.*no device'):
            tb.simulate(corner='tt')
        sig = tb.load_signal('vd')          # main data intact, no analysis= needed
        assert len(sig.y) > 1
        backend = SimulatorBackend.get('ngspice')
        vecs = backend.device_op_vectors(tb._raw, '', 'XMM1')
        import math
        assert all(math.isnan(v) for v in vecs.values()), (
            "undeclared device: every param should be unreadable, not a "
            "guessed/wrong value")

    def test_op_plus_tran(self, monkeypatch, ngspice_bin):
        """Op() declared explicitly alongside Transient() -- the netlist-
        level '.op' card is suppressed either way, so this must behave
        exactly like the tran-only case, not create a second op1/op2 split
        (TASK-330.3 probe, tran_plus_op_fixed.sp)."""
        on = self._tb(monkeypatch, ngspice_bin)
        on.add_sim_type(analysis.Transient(step=1e-9, stop=10e-9))
        on.add_sim_type(analysis.Op())
        on.save_device_params = True
        on.simulate(corner='tt')
        # Two declared analyses (tran, op) -- analysis= is required, exactly
        # as it already is without the switch (not a new restriction).
        sig = on.load_signal('vg', analysis='tran')
        assert len(sig.y) > 1
        backend = SimulatorBackend.get('ngspice')
        vecs = backend.device_op_vectors(on._raw, '', 'XMM1')
        import math
        # Undeclared on sky130 because BSIM4 needs a preceding .tran (TASK-330.4).
        unavailable = {'cgso', 'cgdo', 'cgbo'}
        nans = {k for k, v in vecs.items() if math.isnan(v)}
        assert nans == unavailable, f"expected exactly {unavailable} nan"


# ---------------------------------------------------------------------------
# Exercise a two-level hierarchy (dut -> st1/st2 -> MN/MP) across
# all three PDKs with save_device_params (TASK-330.3).
# ---------------------------------------------------------------------------
def _nested_two_level_bench(pdkname, nmos, pmos, w, l, vdd):
    """Build the nested topology dut(amp) -> st1/st2(stage) -> MN/MP."""
    from silk.pdk import load_pdk
    from silk.circuit.circuit_elements import PortDir
    pdk = load_pdk(pdkname)
    tmp = scratch_dir()
    stage = Module(pdkname, tmp, 'stage.cir', pdk_details=pdk, module_name='stage')
    stage.define_module_ports({'vdd': PortDir.INOUT, 'in': PortDir.IN,
                               'out': PortDir.OUT, 'vss': PortDir.GROUND})
    stage.add(getattr(pdk, nmos)('MN', d='out', g='in', s='vss', b='vss', w=w, l=l))
    stage.add(getattr(pdk, pmos)('MP', d='out', g='in', s='vdd', b='vdd', w=w, l=l))
    amp = Module(pdkname, tmp, 'amp.cir', pdk_details=pdk, module_name='amp')
    amp.define_module_ports({'vdd': PortDir.INOUT, 'in': PortDir.IN,
                             'out': PortDir.OUT, 'vss': PortDir.GROUND})
    amp.add_module(stage, 'st1', nets={'vdd': 'vdd', 'in': 'in', 'out': 'mid', 'vss': 'vss'})
    amp.add_module(stage, 'st2', nets={'vdd': 'vdd', 'in': 'mid', 'out': 'out', 'vss': 'vss'})
    t = amp.create_test('opchk')
    t.add_module_under_test({'vdd': 'vdd', 'in': 'in', 'out': 'out', 'vss': '0'})
    t.add_source(sources.VoltageSource('vdd', positive='vdd', negative='0', dc=vdd))
    t.add_source(sources.VoltageSource('vin', positive='in', negative='0', dc=vdd / 2))
    t.add_sim_type(analysis.Transient(step=1e-9, stop=5e-9))
    return amp, t


@pytest.mark.slow
@needs_pdk
@needs_ngspice
class TestNestedHierarchy:
    """Operating-point capture through a two-level DUT hierarchy."""

    def test_sky130_nested_hierarchy_14_of_17(self):
        """cgso/cgdo/cgbo are undeclared on sky130 nmos1p8/pmos1p8.
        BSIM4 only fills these overlap caps after a transient has run in
        the same ngspice session; an Op()-only/AC-only/one-point-DC bench
        reports them as a SILENT 0 (not a zero-length vector), which the
        arc forbids regardless of the underlying reason. 14/17 here,
        same shape as gf180mcu's own (different underlying cause: gf180's
        are genuinely zero-length everywhere, sky130's are session-order
        dependent)."""
        amp, t = _nested_two_level_bench('sky130', 'nmos1p8', 'pmos1p8',
                                         w=1.0, l=0.15, vdd=1.8)
        amp.save_device_params = True
        rep = amp.run_test('opchk', corner='tt')
        nl = rep.sim_results
        sig = nl.load_signal('vdd')             # main data intact, no analysis=
        assert len(sig.y) > 1
        from silk.circuit.modules_results import _iter_mos_device_paths
        from silk.circuit.emitted_names import emitted_instance_name
        backend = SimulatorBackend.get('ngspice')
        paths = list(_iter_mos_device_paths(nl.elem_dict))
        assert len(paths) == 4      # xst1.MN, xst1.MP, xst2.MN, xst2.MP
        import math
        unavailable = {'cgso', 'cgdo', 'cgbo'}
        for path, _designer_path, name, device in paths:
            vecs = backend.device_op_vectors(nl._raw, path, emitted_instance_name(device, name))
            assert set(vecs) == set(DEVICE_OP_PARAMS)
            nans = {k for k, v in vecs.items() if math.isnan(v)}
            assert nans == unavailable, f"{path}.{name}: expected exactly {unavailable} nan"
            for k in set(DEVICE_OP_PARAMS) - unavailable:
                assert not math.isnan(vecs[k]), f"{path}.{name}.{k} should be readable"

    @pytest.mark.requires_gf180
    @needs_pdk_named('gf180mcu')
    def test_gf180mcu_nested_hierarchy_14_of_17(self):
        """The GF180MCU capture yields 14/17 parameters and a usable rawfile.
        cgso/cgdo/cgbo return NaN as unavailable on this model, as shown by
        the evidence in tests/fixtures/op_point/gf180mcu/."""
        amp, t = _nested_two_level_bench('gf180mcu', 'nmos3p3', 'pmos3p3',
                                         w=1.0, l=0.28, vdd=3.3)  # microns (gf180mcu user_units)
        amp.save_device_params = True
        rep = amp.run_test('opchk', corner='typical')     # must not raise/abort
        nl = rep.sim_results
        sig = nl.load_signal('vdd')
        assert len(sig.y) > 1
        from silk.circuit.modules_results import _iter_mos_device_paths
        from silk.circuit.emitted_names import emitted_instance_name
        backend = SimulatorBackend.get('ngspice')
        paths = list(_iter_mos_device_paths(nl.elem_dict))
        assert len(paths) == 4
        import math
        unavailable = {'cgso', 'cgdo', 'cgbo'}
        for path, _designer_path, name, device in paths:
            vecs = backend.device_op_vectors(nl._raw, path, emitted_instance_name(device, name))
            assert set(vecs) == set(DEVICE_OP_PARAMS)
            nans = {k for k, v in vecs.items() if isinstance(v, float) and math.isnan(v)}
            assert nans == unavailable, f"{path}.{name}: expected exactly {unavailable} nan"
            for k in set(DEVICE_OP_PARAMS) - unavailable:
                assert not math.isnan(vecs[k]), f"{path}.{name}.{k} should be readable"

    @pytest.mark.requires_sg13g2
    @needs_osdi_runnable('sg13g2')
    def test_sg13g2_nested_hierarchy_undeclared_warns_and_keeps_rawfile(self):
        """SG13G2's PSP/OSDI devices do not declare operating-point parameters.
        With capture enabled and nothing declared, warn once naming the PDK
        and the main analysis (and rawfile) is unaffected -- never a crash,
        unlike gf180mcu before its fix."""
        amp, t = _nested_two_level_bench('sg13g2', 'nmos_lv', 'pmos_lv',
                                         w=1.0, l=0.13, vdd=1.2)
        amp.save_device_params = True
        with pytest.warns(UserWarning, match="save_device_params.*'sg13g2'"):
            rep = amp.run_test('opchk', corner='typical')
        nl = rep.sim_results
        sig = nl.load_signal('vdd')
        assert len(sig.y) > 1
        from silk.circuit.modules_results import _iter_mos_device_paths
        from silk.circuit.emitted_names import emitted_instance_name
        backend = SimulatorBackend.get('ngspice')
        paths = list(_iter_mos_device_paths(nl.elem_dict))
        assert len(paths) == 4
        import math
        for path, _designer_path, name, device in paths:
            vecs = backend.device_op_vectors(nl._raw, path, emitted_instance_name(device, name))
            assert set(vecs) == set(DEVICE_OP_PARAMS)
            assert all(math.isnan(v) for v in vecs.values()), (
                f"{path}.{name}: sg13g2 is undeclared, every param unreadable")


@pytest.mark.parametrize('internal', ['', ' ', '.n1', 'XMdev.', 'XMdev..n1',
                                      'XMdev.1n', 'n1[gm]', 12])
def test_invalid_catalog_op_internal_name(internal):
    from silk.pdk.basepdk import PDKDevice, ValidationError

    with pytest.raises(ValidationError, match="device 'test_nmos': op_internal_name"):
        PDKDevice.from_dict('test_nmos', {
            'PDKDevice': 'nmos_rvt', 'pinList': {'d': 'drain'}, 'paramList': {},
            'op_params': ['gm'], 'op_backends': ['ngspice'],
            'op_internal_name': internal,
        })


@pytest.mark.parametrize('pdk_name', ['sky130', 'gf180mcu'])
def test_shipped_m_prefix_save_strings(pdk_name):
    from silk import load_pdk
    from silk.circuit.modules_results import ngspice_device_op_line

    devices = [device for device in load_pdk(pdk_name)._devices.values()
               if device.op_internal_name is not None]
    assert len(devices) == {'sky130': 16, 'gf180mcu': 2}[pdk_name]
    for device in devices:
        for param in device.op_params:
            assert ngspice_device_op_line('xdut.xcore', 'XM1', device.op_internal_name, param) == (
                f'@m.xdut.xcore.XM1.{device.op_internal_name}[{param}]')


@pytest.mark.slow
@pytest.mark.parametrize('simulator', [
    pytest.param('ngspice', marks=needs_ngspice),
    pytest.param('xyce', marks=[pytest.mark.requires_xyce, pytest.mark.skipif(
        not HAVE_XYCE, reason='Xyce unavailable through silk settings')]),
])
def test_dual_backend_op_table_and_probes(tmp_path, simulator):
    from pathlib import Path
    import shutil

    from silk.circuit.circuit_elements import PortDir
    from silk.simulation.runner import osdi_load_problem
    from silk.circuit import view_node_context
    from silk.signals.view import emit_view_data

    decks = os.environ.get('SILK_ASAP7_OP_DECKS')
    if not decks:
        pytest.skip('set SILK_ASAP7_OP_DECKS to a folder holding bsimcmg.osdi, '
                    'and the ngspice and Xyce model files to run this check')
    bundle = Path(decks)
    ng_models = ('gen/ng_tt.pm', 'gen/ng_wrap.sp')
    xy_models = ('gen/xy_tt.pm', 'gen/xy_wrap.sp')
    required = ('bsimcmg.osdi', *ng_models, *xy_models)
    missing = [str(bundle / name) for name in required if not (bundle / name).is_file()]
    if missing:
        pytest.skip(f'SILK_ASAP7_OP_DECKS is missing: {", ".join(missing)}')
    for name in required:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(bundle / name, target)
    plugin_path = str(tmp_path / required[0])
    if simulator == 'ngspice':
        problem = osdi_load_problem([plugin_path])
        if problem:
            pytest.skip(problem)
    catalog = tmp_path / 'devices.yaml'
    catalog.write_text("""
nmos:
  PDKDevice: nmos_rvt
  pinList: {d: drain, g: gate, s: source, b: bulk}
  paramList:
    nfin: {minval: 1, maxval: -1}
  op_params: [id, gm, vdsat]
  op_aliases: {id: ids, vdsat: vdssat}
  op_internal_name: {ngspice: N1, xyce: M1}
  op_backends: [ngspice, xyce]
  polarity: n
""")
    pdk = BasePDK(str(catalog), library_location=None,
                  corners={'tt': {
                      'includes': [{'file': str(tmp_path / name)} for name in ng_models],
                      'xyce_includes': [{'file': str(tmp_path / name)} for name in xy_models],
                  }}, osdi_files=[plugin_path])
    dut = Module('synthetic', str(tmp_path), 'dut.cir', pdk_details=pdk, module_name='dut')
    dut.define_module_ports({'d': PortDir.OUT, 'g': PortDir.IN, 's': PortDir.GROUND})
    dut.add(pdk.nmos('M1', d='d', g='g', s='s', b='s', nfin=3))
    dut.save_device_params = True
    dut.simulator = simulator
    tb = dut.create_test('mapped_op')
    tb.add_module_under_test({'d': 'd', 'g': 'g', 's': '0'})
    tb.add_source(sources.VoltageSource('vd', positive='d', negative='0', dc=0.7))
    tb.add_source(sources.VoltageSource('vg', positive='g', negative='0', dc=0.7))
    tb.add_sim_type(analysis.Op())
    gm = tb.probe('M1:gm')
    drain_current = tb.probe('M1:id')
    vdsat = tb.probe('M1:vdsat')
    address = tb.device_probe_address('M1:id')
    assert address == {
        'label': 'dut.M1:id',
        'address': '@n.xdut.XMM1.N1[ids]' if simulator == 'ngspice' else 'ID(XDUT:XMM1:M1)',
    }
    with pytest.raises(ValueError, match='recognised device-parameter'):
        tb.probe('M1:ids')
    report = dut.run_test('mapped_op', corner='tt')
    record, = report.op_devices
    assert set(record['declared_params']) == {'id', 'gm', 'vdsat'}
    assert set(record['op_values']) == set(DEVICE_OP_PARAMS)
    if simulator == 'ngspice':
        assert ('op1', 'dut.M1', address['address'], 'id') in (
            report.sim_results._raw._device_param_requests)
    row = report.op_table()['dut.M1']
    assert row.gm == gm.y[-1] == pytest.approx(306.48e-6, rel=5e-5)
    assert row.id == drain_current.y[-1] == pytest.approx(113.405e-6, rel=5e-5)
    assert row.vdsat == pytest.approx(vdsat.y[-1])
    view = view_node_context(tb)
    assert view is not None
    rendered = emit_view_data(view.source, node_context=view, labels='designer',
                              signals=['dut.M1:id'])
    shown = [signal for plot in rendered['plots'] for signal in plot['signals']
             if signal.get('role') != 'coordinate']
    assert shown
    for signal in shown:
        assert signal['label'] == 'dut.M1:id'
        assert signal['node_probe'] == {'name': 'M1:id', 'type': 'D'}


@pytest.mark.parametrize('build_path', ['factory', 'add_element'])
def test_backend_specific_op_addresses(tmp_path, build_path):
    import copy
    import pickle

    from silk.circuit.modules_results import (
        device_op_save_lines, resolve_probe_device_lines, xyce_op_print_terms,
    )
    from silk.simulation._device_requests import snapshot_requests
    from silk.simulation._worker_pickle import dump_worker_netlist

    catalog = tmp_path / 'devices.yaml'
    catalog.write_text("""
nmos:
  PDKDevice: nmos_rvt
  pinList: {d: drain, g: gate, s: source, b: bulk}
  paramList: {}
  op_params: [id, vdsat]
  op_internal_name: {ngspice: n1, xyce: m1}
  op_aliases: {ID: IDS, vdsat: VDSSAT}
  op_backends: [ngspice, xyce]
""")
    pdk = BasePDK(str(catalog), library_location=None)
    dut = Module('synthetic', str(tmp_path), 'dut.cir', pdk_details=pdk, module_name='dut')
    if build_path == 'factory':
        dut.add(pdk.nmos('M1', d='d', g='g', s='0', b='0'))
    else:
        with pytest.warns(DeprecationWarning, match='add_element'):
            dut.add_element(pdk.nmos, 'M1', nets={'d': 'd', 'g': 'g', 's': '0', 'b': '0'})
    devices = dut.elem_dict
    primary = devices['M1']['device']
    clone = copy.copy(primary)
    internal_attr = '_op_internal_name' if build_path == 'factory' else 'op_internal_name'
    alias_attr = '_op_aliases' if build_path == 'factory' else 'op_aliases'
    getattr(clone, internal_attr)['ngspice'] = 'clone'
    getattr(clone, alias_attr)['id'] = 'clone'
    assert getattr(primary, internal_attr)['ngspice'] == 'n1'
    assert getattr(primary, alias_attr)['id'] == 'ids'
    wire = pickle.dumps(dut)
    worker_wire = dump_worker_netlist(dut)

    # Loading a different catalog re-registers the same factory class name.
    catalog.write_text(catalog.read_text().replace('IDS', 'id_other').replace('n1', 'n2'))
    second = BasePDK(str(catalog), library_location=None)
    assert second.nmos._op_internal_name['ngspice'] == 'n2'
    if build_path == 'factory':
        assert type(pickle.loads(wire).elem_dict['M1']['device']) is second.nmos
    for candidate in (devices, copy.deepcopy(dut).elem_dict, pickle.loads(wire).elem_dict,
                      pickle.loads(worker_wire).elem_dict):
        saves = ['@n.XMM1.n1[ids]', '@n.XMM1.n1[vdssat]']
        assert device_op_save_lines(candidate) == saves
        assert xyce_op_print_terms(candidate) == ['ID(XMM1:M1)', 'N(XMM1:M1:VDSSAT)']
        assert snapshot_requests(candidate, saves, (), {}) == (
            ('op1', 'M1', saves[0], 'id'), ('op1', 'M1', saves[1], 'vdsat'))
    assert resolve_probe_device_lines(dut, [('M1', 'vdsat')], 'ngspice',
                                      ammeter_wrapped=True) == [
                                          '@n.xdut.XMM1.XMdev.n1[vdssat]']
    assert resolve_probe_device_lines(dut, [('M1', 'vdsat')], 'xyce',
                                      ammeter_wrapped=True) == [
                                          'N(XDUT:XMM1:XMDEV:M1:VDSSAT)']


@pytest.mark.parametrize('key, value', [
    ('op_internal_name', {'ngspice': 'n1'}),
    ('op_internal_name', {'ngspice': 'n1', 'xyce': '1bad'}),
    ('op_internal_name', {'ngspice': 'n1', 'xyce': None}),
    ('op_internal_name', {'ngspice': 'n1', 'xyce': 'm1', 'unknown': 'm1'}),
    ('op_aliases', ['ids']),
    ('op_aliases', {'ids': 'id'}),
    ('op_aliases', {'ID': 'ids', 'id': 'ids'}),
    ('op_aliases', {'id': 'IDS', 'gm': 'ids'}),
    ('op_aliases', {'id': 'gm'}),
    ('op_aliases', {'id': 'vdsat', 'vdsat': 'vdssat'}),
    ('op_aliases', {'id': '[ids]'}),
    ('op_aliases', {'id': 'N(ids)'}),
    ('op_aliases', {'id': 'n1/ids'}),
    ('op_aliases', {'id': 'i ds'}),
    ('op_aliases', {'id': ''}),
])
def test_invalid_operating_point_metadata(key, value):
    from silk.pdk.basepdk import PDKDevice, ValidationError

    entry = {
        'PDKDevice': 'nmos_rvt', 'pinList': {'d': 'drain'}, 'paramList': {},
        'op_params': ['id', 'gm'], 'op_backends': ['ngspice', 'xyce'],
        'op_internal_name': 'm1',
    }
    entry[key] = value
    with pytest.raises(ValidationError, match='device .*op_'):
        PDKDevice.from_dict('test_nmos', entry)


def test_aliased_ngspice_vectors(tmp_path):
    import math
    from pathlib import Path
    from types import SimpleNamespace

    from silk.circuit.modules_results import DeviceProbeAddress
    from silk.simulation.backend import NgspiceBackend, select_plot

    fixture = Path(_FIXTURES) / 'ngspice47_nested_n_op.raw'
    log = tmp_path / 'ngspice.log'
    raw = RawResult(native=read_rawfile(fixture), source_path=str(fixture))
    raw.run_files = SimpleNamespace(logfile_path=str(log))
    plot = select_plot(raw.native, 'op')
    target = plot.vectors[0]
    names = ['i(@n.x1.xmdev.n1[ids])', 'v(@n.x1.xmdev.n1[vdssat])', '@n.x1.xmdev.n1[gm]']
    plot.vectors[:] = [type(target)(name, target.type, data=target.data) for name in names]
    aliases = {'id': 'ids', 'vdsat': 'vdssat'}
    device = SimpleNamespace(op_aliases=aliases,
                             op_internal_name={'ngspice': 'N1', 'xyce': 'M1'})
    address = DeviceProbeAddress('', 'X1', 'XMDEV.N1', device, 'M1[0]', 'nmos_rvt', 'n')
    backend = NgspiceBackend()
    options = {'aliases': aliases, 'internal': 'XMDEV.N1'}
    plot.vectors.append(type(target)('@n.x1.xmdev.n2[gm]', target.type, data=target.data))
    values = backend.device_op_vectors(raw, '', 'X1', **options)
    assert set(values) == set(DEVICE_OP_PARAMS)
    for param in ('id', 'vdsat', 'gm'):
        assert values[param] == pytest.approx(306.477e-6)
        signal = backend.load_device_probe(raw, address, param, analysis='op')
        assert signal.name == f'M1[0]:{param}'
        assert signal.y[-1] == pytest.approx(values[param])
    with pytest.raises(ValueError, match='recognised device-parameter names'):
        backend.load_device_probe(raw, address, 'ids', analysis='op')
    with pytest.raises(SimulationError, match=r"DID provide \['id', 'vdsat', 'gm'\]"):
        backend.load_device_probe(raw, address, 'gds', analysis='op')
    log.write_text('Warning from checkvalid: vector @n.x1.xmdev.n1[ids] '
                   'is not available or has zero length.\n')
    assert math.isnan(backend.device_op_vectors(raw, '', 'X1', **options)['id'])
    with pytest.raises(SimulationError, match="M1\\[0\\]:id.*filler"):
        backend.load_device_probe(raw, address, 'id', analysis='op')
    plot.vectors.append(type(target)('@n.x1.xmdev.n1[vdssat]', target.type, data=target.data))
    with pytest.warns(UserWarning, match='more than one operating-point vector for vdsat'):
        assert math.isnan(backend.device_op_vectors(raw, '', 'X1', **options)['vdsat'])


def test_alias_without_declared_parameter_runs_mapped_preflight(tmp_path, monkeypatch):
    import subprocess
    from pathlib import Path

    from silk.circuit.modules_results import device_op_save_lines
    from silk.circuit.spice_netlister import PySpiceNetlister
    from silk.simulation import runner

    catalog = tmp_path / 'devices.yaml'
    catalog.write_text("""
nmos:
  PDKDevice: nmos_rvt
  pinList: {d: drain, g: gate, s: source, b: bulk}
  paramList: {}
  op_internal_name: {ngspice: N1}
  op_aliases: {id: IDS}
  op_backends: [ngspice]
""")
    commands = []

    def run(args, **kwargs):
        line = next(line for line in Path(args[-1]).read_text().splitlines()
                    if line.startswith('print '))
        commands.append(line)
        Path(args[3]).write_text(f'{line.removeprefix("print ")} = 1e-4\n')
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, 'run', run)
    monkeypatch.setattr(runner, 'ngspice_executable', lambda: 'ngspice')
    monkeypatch.setattr(PySpiceNetlister, '_PREFLIGHT_CACHE', {})
    template = catalog.read_text()
    for target in ('ids', 'id_other'):
        catalog.write_text(template.replace('IDS', target.upper()))
        pdk = BasePDK(str(catalog), library_location='/fake/models.lib.spice')
        dut = Module('synthetic', str(tmp_path), 'dut.cir', pdk_details=pdk, module_name='dut')
        dut.add(pdk.nmos('M1', d='d', g='g', s='0', b='0'))
        assert device_op_save_lines(dut.elem_dict) == []
        for _ in range(2):
            assert dut.netlister._ngspice_preflight_filter(dut, [('M1', 'id')], 'tt') == [
                ('M1', 'id')]
    assert commands == ['print @n.xm1.N1[ids]', 'print @n.xm1.N1[id_other]']


def test_aliased_xyce_vectors_use_canonical_operator_and_selected_inner_name():
    import math
    from types import SimpleNamespace

    import numpy as np

    from silk.circuit.modules_results import DeviceProbeAddress
    from silk.signals.rawfile import RawFile, RawPlot, RawVector
    from silk.simulation.backend import XyceBackend

    def vector(name, value):
        return RawVector(name, 'voltage', (), np.array([value]))

    plot = RawPlot({'plotname': 'DC transfer characteristic'}, [
        vector('sweep', 0.7),
        vector('ID(XDUT:XMM1<0>:M1)', -113.405e-6),
        vector('N(XDUT:XMM1<0>:M1:IDS)', -1.0),
        vector('N(XDUT:XMM1<0>:M1:VDSSAT)', 0.2),
        vector('N(XDUT:XMM1<0>:M2:VDSSAT)', 0.8),
    ], 1, True, None)
    raw = RawResult(RawFile([plot]), '')
    device = SimpleNamespace(op_aliases={'id': 'ids', 'vdsat': 'vdssat'},
                             op_internal_name={'ngspice': 'N1', 'xyce': 'M1'})
    address = DeviceProbeAddress('xdut', 'XMM1<0>', 'M1', device, 'M1[0]', 'model', 'p')
    backend = XyceBackend()
    values = backend.device_op_vectors(raw, 'xdut', 'XMM1<0>', polarity='p',
                                       aliases=device.op_aliases, internal='M1')
    assert values['id'] == pytest.approx(113.405e-6)
    assert values['vdsat'] == pytest.approx(0.2)
    assert math.isnan(values['gm'])
    for param in ('id', 'vdsat'):
        probe = backend.load_device_probe(raw, address, param, analysis='dc')
        assert probe.name == f'M1[0]:{param}'
        assert probe.y[-1] == pytest.approx(values[param])
    with pytest.raises(SimulationError, match=r"DID provide \['id', 'vdsat'\]"):
        backend.load_device_probe(raw, address, 'gm', analysis='dc')
    plot.vectors.append(vector('N(XDUT:XMM1<0>:M1:VDSSAT)', 0.2))
    with pytest.raises(SimulationError, match='vdsat.*ambiguous'):
        backend.load_device_probe(raw, address, 'vdsat', analysis='dc')


def test_nested_probe_only_snapshot_keeps_canonical_parameter_names(tmp_path):
    from types import SimpleNamespace

    from silk.circuit.circuit_elements import PortDir
    from silk.metrics.diagnostics import MetricWarning
    from silk.signals.rawfile import RawFile, RawPlot
    from silk.simulation._device_requests import warn_missing_requests

    catalog = tmp_path / 'devices.yaml'
    catalog.write_text("""
nmos:
  PDKDevice: nmos_rvt
  pinList: {d: drain, g: gate, s: source, b: bulk}
  paramList: {}
  op_params: [id, vdsat]
  op_aliases: {id: ids, vdsat: vdssat}
  op_internal_name: {ngspice: N1}
  op_backends: [ngspice]
""")
    pdk = BasePDK(str(catalog), library_location=None)
    stage = Module('synthetic', str(tmp_path), 'stage.cir', pdk_details=pdk, module_name='stage')
    stage.define_module_ports({'d': PortDir.OUT, 'g': PortDir.IN, 's': PortDir.GROUND})
    stage.add(pdk.nmos('M1', d='d', g='g', s='s', b='s'))
    dut = Module('synthetic', str(tmp_path), 'dut.cir', pdk_details=pdk, module_name='dut')
    dut.define_module_ports({'d': PortDir.OUT, 'g': PortDir.IN, 's': PortDir.GROUND})
    dut.add_module(stage, 'stage', nets={'d': 'd', 'g': 'g', 's': 's'})
    dut.save_device_params = False
    tb = dut.create_test('probe_only')
    tb.add_module_under_test({'d': 'd', 'g': 'g', 's': '0'})
    tb.add_sim_type(analysis.Op())
    tb.probe('stage.M1:id')
    tb.probe('stage.M1:vdsat')

    prepared = tb._prepare_run(corner='tt')
    prepared.netlist.generate_netlist(corner=prepared.corner_str)
    requests = prepared.netlist._prepared_device_param_requests
    assert requests == (
        ('op1', 'dut.stage.M1', '@n.xdut.xstage.XMM1.N1[ids]', 'id'),
        ('op1', 'dut.stage.M1', '@n.xdut.xstage.XMM1.N1[vdssat]', 'vdsat'),
    )
    native = RawFile([RawPlot({'plotname': 'Operating Point'}, [], 0, True, None)])
    raw = SimpleNamespace(native=native, _device_param_requests=requests)
    with pytest.warns(MetricWarning, match=r'requested parameters id, vdsat are absent') as warnings:
        warn_missing_requests(raw)
    warning, = warnings
    assert warning.message.code == 'op_parameter_missing'
    assert warning.message.details['device'] == 'dut.stage.M1'
    assert warning.message.details['parameters'] == 'id, vdsat'
