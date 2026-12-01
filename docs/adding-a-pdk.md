# Adding a PDK to silk

Add a process design kit (PDK) by describing its devices and model libraries
in YAML. The examples below use the shipped manifests in `silk/pdk/data/`,
with sky130 as the starting point.

## 1. Overview

A PDK integration needs two YAML files, with an optional Python class:

1. A **manifest** — `silk/pdk/data/<name>.pdk.yaml` — that declares the PDK's
   name, where its device catalog and model library live, and its process
   corners.
2. A **device-details YAML** — the existing per-device catalog format (one
   entry per device: which real `.subckt`/`.model` it maps to, its pins, its
   parameter ranges).
3. An optional `BasePDK` subclass for custom behavior. No shipped PDK needs
   one: each manifest describes its corner-file layout for `BasePDK`.

Drop the manifest (and device-details YAML, if it isn't already colocated)
into `silk/pdk/data/`, and the PDK is **registered**:
`silk.pdk.available()` lists it and `load_pdk('<name>')` loads it. There is no
separate registration step — the registry (`silk/pdk/registry.py`) auto-scans
`silk/pdk/data/*.pdk.yaml` on first use, cached after that.

Add a complete entry under the canonical PDK name in
`silk/circuit/data/region-thresholds.default.yaml` as well. Every registered
PDK must have an explicit shipped region-policy set;
`tests/test_region_thresholds.py` checks this coverage. These thresholds are
designer policy, separate from device model parameters. See
[operating-point.md](operating-point.md#project-and-customer-threshold-files)
for the schema and customer overrides.

Registration is catalog availability, not a release support tier:
sky130 is the only release-validated simulation PDK; the registered GF180MCU,
SG13G2 and ASAP7 catalogs are preview integrations. Promoting a PDK requires a gated
real-model profile covering its major families, result readback, and a
non-default corner in addition to the authoring checks below.

## 2. The manifest (`<name>.pdk.yaml`)

Field reference, from `silk/pdk/registry.py` and `silk/pdk/_loader.py`:

| Field | Required | Default | Meaning |
|---|---|---|---|
| `name` | yes | — | Canonical PDK name, must be unique across all manifests. |
| `aliases` | no | `[]` | List of alternate names that resolve to the same manifest. |
| `class` | no | `silk.pdk.basepdk:BasePDK` | `module:ClassName` of the `BasePDK` subclass to instantiate. |
| `device_details` | yes | — | Path to the device-details YAML, **relative to the manifest's own directory**. |
| `user_units` | no | `pdk` | The unit the circuit AUTHOR writes in: `pdk` (whatever this PDK wants), `si`, or a prefix such as `u` ("I write microns"). Converted per the `pdk_unit:` each parameter declares. See [Units](#units). |
| `vendor` | no | — | Free-text vendor name, informational. |
| `library` | yes | — | See below. |

`library` block:

| Field | Required | Meaning |
|---|---|---|
| `lib_path` | yes | Path to the model library file, **relative to `$PDK_ROOT`** (or an override root — see §5), using the directory layout installed by [pdksetup](https://github.com/levantlabs/pdksetup). |
| `default_corner` | yes | Corner used when none is passed at simulate time. Should be one of the keys in `corners` — note this is **not validated** at load time; a typo surfaces only when the corner is used. |
| `extra_includes` | no | List of extra cell files (relative to the root), `.include`d after the corner `.lib` line. Use this when a device's model lives in a file the corner lib's own include chain doesn't pull in. |
| `corners` | yes | Map of `corner_name -> {kind, desc}`. `kind` is one of `process`, `rc`, `statistical`, `composed` — and it is **functional**, not just descriptive: `run_corners()` builds its default sweep from the corners with `kind: process`, so mislabeling a corner silently changes the PDK's default sweep. |
| `xyce_lib_path` | no | Xyce model-library path relative to the root, replacing `lib_path` for Xyce; omitted means use `lib_path`. |
| `xyce_extra_includes` | no | Xyce replacement for `extra_includes`, relative to the root; omitted uses `extra_includes`, while `[]` means none. |
| `statistical` | no | Monte Carlo sections, switches and recorded parameters; see [statistical declarations](#optional-librarystatistical-block-monte-carlo). |
| `osdi` | no | Root-relative compiled-model paths; see [compiled Verilog-A models](#compiled-verilog-a-models-osdi). |

Each `library.corners.<name>` entry accepts:

| Field | Required | Meaning |
|---|---|---|
| `kind` | no | Corner category; use `process` for corners in the default sweep. |
| `desc` | no | Description of the corner. |
| `includes` | no | List of `{file, section}` entries replacing the single library line; files resolve against the root and an omitted section emits a plain `.include`. |
| `xyce_includes` | no | Xyce-specific replacement for `includes`, using the same entry shape and root-relative paths. An empty list falls back to `includes`; it does not suppress them. |


**Corners are author-declared, not derived.** `silk` does not infer valid
corners from the library file — whatever you list under `corners` is the
authoritative set for that PDK, reported by `pdk.corners`.

Trimmed excerpt from the real `sky130.pdk.yaml`:

```yaml
name: sky130
aliases: [skywater130, skywater_130]
device_details: skywater_130_device_details.yaml
user_units: u
vendor: SkyWater
library:
  lib_path: "sky130A/libs.tech/ngspice/sky130.lib.spice"
  default_corner: tt
  extra_includes:
    - "sky130A/libs.ref/sky130_fd_pr/spice/sky130_fd_pr__cap_vpp_11p5x11p7_m1m2_noshield.model.spice"
  corners:
    tt: { kind: process, desc: "typical" }
    ff: { kind: process, desc: "fast-n fast-p" }
    ss: { kind: process, desc: "slow-n slow-p" }
    mc: { kind: statistical, desc: "Monte Carlo sampling (one random draw per run)" }
    ff_hh_mm: { kind: composed, desc: "fast-n fast-p, high R, high C, mismatch" }
    # ... 51 corners total for sky130 (process/rc/statistical/composed)
```

Omitting `class` uses `BasePDK`, as all shipped manifests do. A custom
subclass can be selected with a `module:ClassName` entry, for example:

```yaml
class: my_pdk.devices:CustomPDK
```

The module must be importable and `CustomPDK` must accept the `BasePDK`
constructor arguments.

`extra_includes` is exactly how sky130's vpp capacitor is made simulatable:
its model lives in a cell file the `tt` corner's own `.include` chain never
pulls in, so it's listed here and `.include`d unconditionally alongside the
corner `.lib` line (`PySpiceNetlister.generate_pdk_include` in `silk/circuit/spice_netlister.py`).

### Optional routing data

Set `routing_details: my_pdk_routing.yaml` in the manifest to load routing
data relative to the manifest's directory. A private catalog can pass a path
through the keyword-only `BasePDK(..., routing_details=path)` argument. Silk
validates and captures the contents at load time. A PDK can omit this field
and still load its device catalog.

Save the complete example below as `routing.yaml`. All numbers and sources
in this example are fictitious and have no process qualification.

```yaml
version: 1
stack: fictitious_stack
units: {length: um, capacitance: fF, resistance: ohm, current: A}
sources:
  fictitious:
    reference: Fictitious routing example
    revision: Example revision
order: [M1]
default_layer: M1
layers:
  M1:
    min_width: 0.2
    sheet_resistance: {value: 0.1, source: fictitious}
    substrate: {area: 0.025, fringe: 0.04, source: fictitious}
    current_limits:
      - statistic: average
        measure: annotated
        value: 0.002
        unit: A/um
        temperature: {relation: exact, celsius: 90}
        direction: unidirectional
        width: {min: 0.2, max: null}
        source: fictitious
```

Validate the file with the routing validator.

```bash
python -m silk.pdk.validate --routing-details routing.yaml
```

From the directory containing `routing.yaml`, load the file with an empty
device catalog and a library placeholder to try the routing API with a standalone routing file
without a simulator or a registered PDK.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from silk import Module, RoutingModel, estimate_layout
from silk.elements import elements
from silk.pdk import BasePDK

with TemporaryDirectory() as directory:
    catalog = Path(directory) / "devices.yaml"
    catalog.write_text("{}", encoding="utf-8")
    library = Path(directory) / "models.spice"
    library.touch()
    pdk = BasePDK(catalog, library, pdk_name="fictitious",
                  routing_details=Path("routing.yaml"))
    print(list(RoutingModel.stack_from_pdk(pdk)))  # ['M1']
    metal = RoutingModel.from_pdk(pdk, "M1")
    dut = Module("fictitious", directory, "demo.cir", pdk_details=pdk)
    dut.add(elements.resistor("r", p="out", n="vss", value=1000))
    dut.net_dict["out"].avg_current = 0.001
    estimate = estimate_layout(dut, metal, return_net="vss",
                               current_statistic="average", current_temperature=90,
                               current_direction="unidirectional")
    print(estimate.nets["out"].width)  # 0.5 µm
```

The required top-level keys are `version: 1`, a nonempty `stack` name, the
exact `units` mapping shown above, `sources`, `order`, `default_layer`,
and `layers`. The `sources` map must be nonempty, each entry needs nonempty
string `reference` and `revision` values, and every `source` must resolve to
an entry. List every layer exactly once in `order` and pick a member as
`default_layer`.

Each layer requires a positive `min_width`, a `sheet_resistance` mapping
with a positive `value` in Ω/square and a `source`, and a `substrate`
mapping with nonnegative `area` (fF/µm²), nonnegative `fringe` (fF/µm of
plan-view perimeter), and a `source`. Widths, lengths, and thicknesses are in µm.
Optional `max_width`, `thickness`, and `j_max` must be positive when
present. Omit unavailable fields because null is invalid for these keys.
`max_width` must be at least
`min_width`. The `j_max` rule uses peak current and a linear density in
A/µm in the default sizing path. It provides a peak sizing heuristic.
Qualified sizing uses `current_limits`
when the caller opts in with `current_statistic`.

Each optional `current_limits` row has the keys shown above. The
`annotated` measure supports `average`, `rms`, and `peak`, with direction
`unidirectional`, `bidirectional`, or null for a direction-independent rule.
The `directional_average` measure requires `average` and `bidirectional`.
Silk records that measure as unavailable with ordinary net current annotations,
which cannot supply an average over one direction. The positive limit value
uses `A` for absolute current or `A/um` for linear density. The temperature
relation must be `exact` with finite Celsius degrees. Each row applies only
at that temperature. A nonmatching rule supplies no check. If no qualified
current-sizing check can be performed, `estimate_layout` raises `ValueError`.
The width domain in µm
is inclusive, with a positive `min` and a `max` at least as large as `min`
or null for an unbounded maximum. In the example, 1 mA at 0.002 A/µm
requires 0.5 µm.

The shipped sky130A file covers `met1`–`met5` at 90 °C with average and RMS
limits. The gf180mcuD file covers Metal1–Metal5 at 85, 110 and 125 °C with
unidirectional average limits.

Optional `interlayer` rows require distinct known layers `lower` and
`upper` in stack order, a `source`, and
`geometry: narrow_wire_facing_broad_conductor`. Each pair appears at most
once. The coefficients `area`, `fringe_lower_wire`, and
`fringe_upper_wire` are nonnegative and use the same area and perimeter
units as `substrate`.

When loading the PDK, silk validates the routing file and
records a SHA-256 digest of the exact bytes it parsed, including comments
and source citations. The digest covers that single file and records its
revision. Routing models built from the loaded PDK keep the digest if the
file is later edited or removed. Reload the PDK to capture an updated file.
Layout report and injection provenance records expose the digest and layer
selectors. File paths, coefficients, source strings and YAML contents stay
private. Schema export metadata shows whether routing data was captured and
its model kind.

Routing factories require captured data. Move obsolete inline
routing declarations to a separate sourced file referenced by
`routing_details`. See the [routing validator](pdk-validation.md#validate-a-routing-file).

### Optional `library.statistical:` block (Monte Carlo)

A PDK that supports SPICE Monte Carlo declares which library sections and switches
produce statistical variation. silk hardcodes none of it; a PDK without the
block has `pdk.statistical is None` and SPICE Monte Carlo on it raises
`NotSupportedError`.

```yaml
library:
  statistical:
    mismatch:
      sections: { tt: tt_mm, ss: ss_mm }   # corner -> library section with mismatch
      switch: mc_mm_switch                 # .param the section turns on
      record:                              # model params to record per device,
        nmos1p8: [vth0, toxe, voff]        # keyed by device-details YAML names
        res_hpo:
          rbody:
            params: [rsh]
            xyce_model: rbody_model
          rhead:
            params: [rsh]
            xyce_model: rhead_model
    process:
      section: mc                          # one draw per sample, all devices
      corners: [tt]                        # corners it is valid at
      switch: mc_pr_switch
      includes:                            # PDK-relative; resolved to absolute
        - "sky130A/libs.tech/ngspice/parameters/critical.spice"
```

The legacy parameter list records MOS parameters through the catalog's
`op_internal_name`. The mapping form declares literal internal model-bearing
instance names, each with exactly `params` and `xyce_model`. The internal
instance's first letter selects its SPICE kind; the measured Xyce model token
selects the exact `.res` model/parameter column. These facts belong in the
manifest; silk does not extract them automatically from installed models.
An explicit target contributes labels such as `rbody.rsh` under the outer
designer device name.

Malformed mappings raise `PDKError` naming the record device, target and field:
targets and parameter lists must be nonempty, tokens must be single-component
identifiers, targets and parameters must be distinct ignoring case, and no two
targets may address the same Xyce model/parameter column. Missing or extra target
fields are refused. At readback, every requested explicit column is required
exactly once; missing, duplicate or nonnumeric records raise `SimulationError`.

An optional addition under `library.statistical.process` is:

```yaml
process:
  warnings:
    - devices: [res_hpo, res_xhpo]
      message: >-
        Some installed sky130 models use 1.25*ic_res for these resistors'
        process variation (125% relative standard deviation; negative
        sheet resistance is possible). silk uses the installed models
        unchanged. Check the model before using process yield or
        sensitivity results; variation='mismatch' excludes this process term.
```

`process.warnings` is an optional list of `{devices: [...], message: ...}` entries. Each entry requires a nonempty list of distinct catalog device names and a nonblank message. Unknown names or malformed entries raise `PDKError` when loading the PDK and fail `python -m silk.pdk.validate --pdk <pdk>`. On a SPICE Monte Carlo plan with `variation='process'` or `'both'`, silk issues one `UserWarning` for each entry whose devices occur in the testbench hierarchy, before preparing samples. This also applies to `prepare(sample=...)`. It is independent of `record_draws` and subject to Python's warning filters. The message is an advisory declared by the manifest, not a check of the installed model expressions; phrase installation-dependent limitations accordingly. These warnings are not stored in reports.

`silk.pdk.statistical.require_library_sections(pdk, sections)` raises
`MissingLibrarySectionError` (a `PDKError` and a `ConfigurationError`) naming
each section the installed library lacks; `silk.doctor` reports the same
sections as `[warn]`. Set `min_open_pdks:` to add a hint to the message (the
check itself is by section, never by version).

## 3. The device-details YAML

The device catalog describes the callable device factories. Each entry declares a `PDKDevice` (the real `.subckt`/`.model` name),
a `pinList` (in the subckt's real positional terminal order), and a
`paramList` of parameter constraints. See `docs/pdk-validation.md` for the
validation workflow, and
`silk/pdk/data/skywater_130_device_details.yaml` for a complete real example.
Use those entries as a starting point and validate your catalog (§6).

For schematic metadata, place optional top-level `symbol` and `category` fields
immediately after `PDKDevice`, following the same convention as
`silk/elements/analog_devices.yaml`. For example, a resistor can use
`symbol: Resistor` and `category: passive`. The exported device schema uses
the catalog category when provided. Use `pinList` for the complete terminal list.

Each PDK symbol has a fixed terminal count. A suffix such as `5T` identifies
a variant with a different count.

| Symbol | Terminals |
| --- | ---: |
| `NFet`, `PFet` | 4 |
| `NFet5T`, `PFet5T` | 5 |
| `Resistor` | 2 |
| `Resistor3T` | 3 |
| `Capacitor` | 2 |
| `Capacitor3T` | 3 |
| `Diode` | 2 |
| `BJT_NPN`, `BJT_PNP` | 3 |
| `BJT_NPN4T`, `BJT_PNP4T` | 4 |

When a PDK device declares a symbol, the loader requires a name from this
table and checks that its terminal count matches the number of pins in
`pinList`. Custom PDK devices may omit the symbol.

**Catalog naming rule:** device keys,
`pinList` / `pinAliases` keys and `paramList` / `paramAliases` keys must be
Python identifiers that are not keywords. For example, use `nfet_01v8`,
not `nfet-01v8`, and `w_min`, not `w-min`; `class` and `1device` are invalid.
`load_pdk` / `BasePDK` raise `PDKError` at file load with the file, device and
bad key in the message. `python -m silk.pdk.validate` reports that refusal
and exits 1, listing every invalid catalog name in one pass. Nothing translates these names downstream. The separate
`PDKDevice` field still carries the real model name unchanged; terminals
remain positional. Ideal-element `paramConstraints[*].name` values follow
the same rule. Check a name independently with
`silk.utils.require_python_identifier(value, context)`.

### Junction ratings (`junction_ratings` + `junction_ratings_provenance`)

A device may carry a `junction_ratings:` block — the per-terminal-pair
maximum voltages the STR-001 lint rule (`silk.lint.rules.stress`) scores
simulated waveforms against:

```yaml
nmos1p8:
  # Other catalog fields omitted.
  junction_ratings:
    Vgs_max: 1.95
    Vds_max: 1.95
    Vgd_max: 1.95
    Vbs_max: {min: -1.95, max: 0.3}   # signed range: asymmetric published limits
    Vbd_max: 1.95
  junction_ratings_provenance:
    source: >-
      $PDK_ROOT/skywater-pdk/docs/rules/device-details/nfet_01v8/index.rst
      ("Operating Voltages where SPICE models are valid"): VDS 0 to 1.95 V,
      VGS 0 to 1.95 V, VBS +0.3 to -1.95 V. Vbs_max is the signed range
      {min: -1.95, max: 0.3} (Vbs = V(b) - V(s)).
    heuristic:
      Vgd_max: >-
        = Vds_max; no separate Vgd operating limit is published ...
      Vbd_max: >-
        = Vds_max; no separate Vbd operating limit is published ...
```

Keys are `<pair>_max` in volts: `Vgs/Vds/Vgd/Vbs/Vbd` for a `d/g/s/b`
device, `Vak` for an `a/k` diode, `Vbe/Vbc/Vce` for a `c/b/e[/s]` BJT.
Leave the block out for a device the foundry publishes no ratings for
(passives) — an absent block means "unrated", and STR-001 skips the device.

A value takes one of two forms, and the loader normalises both to a signed
`(lo, hi)` range (`PDKDevice.junction_ranges`) that STR-001 scores the
**signed** pair voltage against:

- a bare number `m` — shorthand for the symmetric range `[-m, +m]`. This is
  the right form wherever the foundry states one magnitude;
- a mapping `{min: lo, max: hi}` — a signed range, for a pair whose
  published limits differ by direction. **Sign convention:** the pair named
  `Vxy` is `V(x) - V(y)` — `Vbs = V(b) - V(s)`, `Vgs = V(g) - V(s)`, `Vak =
  V(a) - V(k)`, `Vbe = V(b) - V(e)` — so sky130's NMOS "VBS = +0.3 to
  -1.95 V" is `{min: -1.95, max: 0.3}`: the body may sit at most 0.3 V above
  the source and 1.95 V below it. Mind the device polarity when reading the
  foundry's sentence: a PMOS n-well body normally sits *above* its source,
  so sky130's PMOS "VBS = -0.1 to +1.95 V" is `{min: -0.1, max: 1.95}` —
  +1.95 is its reverse-bias end and -0.1 its forward one, the mirror image
  of the NMOS entry. Write `min` as the lower (more negative) end
  regardless of the order the foundry's sentence lists them in;
  `{min: 0.3, max: -1.95}` is rejected by the validator.

**The convention — read before writing a number.**

1. **A rating is the foundry's stated *operating* limit for that pair, and
   nothing else.** silk adds no margin: STR-001 compares the signed pair
   voltage against `(lo, hi)` — `|V_pair| > m` for the magnitude form — so
   the number you write is the number that fires.
   Where the foundry's figure already carries its own tolerance (SkyWater's
   1.95 V for a 1.8 V device, GF180MCU's "nominal + 10 % supply overshoot"),
   that figure is the rating. Do not add an author-chosen margin.
2. **Never a breakdown voltage.** `BVDSS`, `BVox`, a diode model's `bv`,
   "points of failure" in a reliability section — these are where the device
   *dies*, not where it may operate, and publishing one as a rating would let
   STR-001 wave through a circuit the foundry says is broken.
3. **Cite it.** `junction_ratings_provenance.source` names the document (a
   path under `$PDK_ROOT`, a public URL, or a model-file parameter such as
   the `VGS_MAX` SOA parameters in an IHP `.lib`) and quotes the statement.
   `source` covers every key not listed under `heuristic`.
4. **Derive only what is not published, and say how.** When the foundry
   states no number for a pair, list the key under `heuristic:` with the rule
   its value was derived by. The rule text must *open* with one of two forms
   the validator can re-check against the numbers — `= <key>_max` (equal to
   another rating of the same device) or `<factor> x nominal <V> V` — and may
   continue with the justification. The shipped catalogs use two derivations
   worth copying: `Vgd_max = Vds_max` and `Vbd_max = Vds_max` (gate/body at
   source potential with the drain at its maximum — the normal off-state).
   `= <key>_max` means the same *signed range*, both ends — a magnitude
   cannot be claimed equal to an asymmetric range — and `<factor> x nominal`
   derives a magnitude, so it can only vouch for the symmetric form.
5. **A published asymmetric range is stored as one.** `VBS +0.3 to -1.95 V`
   is `Vbs_max: {min: -1.95, max: 0.3}`, not the reverse-bias magnitude
   1.95 — that shorthand would admit a body forward-biased by 1.95 V when
   the foundry allows 0.3. Restate the range in `source` in the signed
   convention above. Where the two directions genuinely share one limit,
   the bare magnitude is the form to use; a signed range with `min == -max`
   is the same thing spelled longer.

`python -m silk.pdk.validate --pdk <name>` checks numeric ranges and
provenance declarations mechanically:
`unsourced_rating` (a value with no source and no rule), `bad_provenance` (a
rule that does not open with a recognised form, refers to a pair the device
does not rate, or disagrees with the numbers it claims to derive) and
`rating_convention` (a magnitude that is not a positive finite number, or a
signed range that is not finite at both ends with `min < max`). It cannot
check that a citation is *true* — that is the author's job, and the
device characterization.

### Operating-point device parameters

To support `Module.save_device_params`, declare the parameters and internal
instance name verified against the installed model, and the simulator backends
you tested:

```yaml
nmos3p3:
  # Other catalog fields omitted.
  op_params: [id, vgs, vds, vbs, vth, vdsat, gm, gds, gmbs, cgg, cgs, cgd, capbd, capbs]
  op_internal_name: m0
  op_backends: [ngspice]
  polarity: n
```

All three `op_params`, `op_internal_name` and `op_backends` must be nonempty
for the device to be eligible for saves. Missing declarations skip that device;
a design with no eligible devices produces a `UserWarning`.

`op_params` must be a subset of `id`, `vgs`, `vds`, `vbs`, `vth`, `vdsat`,
`gm`, `gds`, `gmbs`, `cgg`, `cgs`, `cgd`, `cgso`, `cgdo`, `cgbo`, `capbd`,
`capbs`. Unknown parameters or backend names raise `ValidationError` at load
time. Declare only parameters you have read back successfully: an unavailable
save vector can prevent a simulator from producing results.

`op_internal_name` is the literal internal instance name from the model's
`.subckt`, not something silk can infer from its model name. sky130's
`nfet_01v8` uses `msky130_fd_pr__nfet_01v8`; GF180MCU's `nfet_03v3` uses
`m0`. Inspect the model and verify a one-parameter probe before declaring the
full list. The decks and logs in `tests/fixtures/op_point/gf180mcu/` show
such checks. A string applies to all backends. When wrappers differ, use
`op_internal_name: {ngspice: n1, xyce: m1}`. Include an instance path for
every backend in `op_backends`. Each backend uses its own entry.

Use `op_aliases: {id: ids, vdsat: vdssat}` when the simulator model spells
an operating-point parameter differently. Continue to use the canonical Silk
names in probes, `op_params` and reports. Alias keys and targets are matched
case-insensitively. Targets must be single identifiers, and declared
parameters must resolve to distinct target names. Alias chains are invalid.
An alias for an undeclared parameter still requires the normal ngspice
probe preflight. For probe-only aliases, provide the internal name and backends. Bulk capture
also requires `op_params`. On Xyce,
the canonical `id` parameter always uses the terminal current `ID(...)`.

Test each backend separately before listing it in `op_backends`. Xyce uses
`N(<path>:PARAM)` and `ID(<path>)` on a single-point DC solve; see
`tests/fixtures/op_point/xyce_probe_available.cir`. Its library compatibility
also needs checking independently of the device address.

`polarity: n` or `polarity: p` independently declares the channel type used by
`SpecReport.op_table()`. It does not require the other three fields. See
[operating-point.md](operating-point.md) for save requests and table behavior.

### Optional and derived instance parameters

A `paramList` entry may declare `emit_if_supplied: true`: its default remains
available to the factory, but an omitted value adds no instance token or
structure-fingerprint parameter. Explicit values, including an explicit default,
are emitted. Optional parameters belong last in the catalog so legacy positional
parameter lists retain their old bindings. `strict: true` opts into finite
integer validation at emission (including assigned Variables); booleans,
nonfinite values and out-of-range numbers raise `CircuitError`. SPICE strings
remain literal expressions whose numeric validity is checked by the simulator.
These flags leave other catalog parameters' validation unchanged.

A parameter with discrete legal values can declare `allowed`, an ascending
list of finite numbers in its `pdk_unit`. For example, a length in metres can
declare `allowed: [2.0e-8, 2.4e-8, 3.6e-8]`. The values must be distinct,
within the catalog bounds, and include the effective default. A bound of
`-1` means unbounded. `allowed` cannot coexist with `resolution`, and
`strict: true` requires every member to be an integer.

At netlist time, Silk checks the emitted value, including a numeric SPICE
literal, against the list with relative tolerance `1e-9`. A value outside
the list raises `CircuitError`. Device schema exports include `allowed`
in the same native unit. The separate `fault_params` field controls how
fault perturbations are projected.

A separate device-level mapping derives read-only emitted parameters:

```yaml
derivedParams:
  mult: {from: m, omit_when: 1}
```

The destination is outside `paramList` and cannot be passed to the factory.
The source must name a declared, always-emitted parameter; optional sources
are refused at catalog loading. The destination cannot collide with a caller
parameter or its alias. Emission copies the current effective source value,
including a Variable's current value, and omits a proven numeric `omit_when`.
No expression evaluator is involved. `export_schema()` reports this mapping
separately as `derivedParams`; optional caller parameters carry
`emit_if_supplied: true` and are excluded from the default `code_template`.
Code that consumes the schema should pass optional parameters only when its
input supplied them, preserving omission through a round trip.

Per-parameter `simulator_options: {ngspice: {wnflag: 1}}` declares a default
deck option required when that parameter is present anywhere in the emitted
hierarchy. Explicit caller options take precedence. `backend_max: {xyce: 1}`
refuses larger or unprovable effective values with `NotSupportedError` before
simulation. These small declarations describe emission requirements rather
than operating-point addressing; `op_backends` remains unrelated.

For sky130 this applies to `nmos1p8`, `nmos1p8_lvt`, `nmos3p3_native`,
`nmos5v`, `nmos5v_native`, `pmos1p8`, `pmos1p8_lvt`, `pmos1p8_hvt` and
`pmos5v`. They accept dimensionless positive-integer `nf`, default 1, emitted
only when supplied. `w` is total width before parallel multiplicity `m`, and
each finger uses `w/nf`. On ngspice an explicit `nf` (including 1) adds one
`wnflag=1` option unless the caller set `wnflag`; that deck-wide option can
also affect other multifinger devices in the same deck. Xyce's bin selection
uses total width, so silk refuses `nf>1` and unprovable symbolic counts there.

On these nine families `mult` is derived from `m`, emitted when `m` differs
from 1, and is never caller-settable. This is a compatibility change for old
`m>1` decks: mismatch-enabled model perturbations scale with
`1/sqrt(l*w*mult)`, so their spread decreases. It approximates the aggregation
of independent devices; it does not produce independent per-device draws.
The ESD and 20 V families retain their parameter interfaces.

### Junction geometry (`junctionGeometry`)

Use `mode: model` with a `source` reference when the model supplies its own
junction geometry. Omit the block for families that do not declare junction
geometry. For a family whose PDK netlister calculates geometry, use
`mode: expressions` and specify these fields.

| Field | Contents |
| --- | --- |
| `source` | Reference to the symbol or netlister that defines the equations. |
| `length_unit` | The PDK's native length tag, such as `u` for micrometres or `base` for metres. |
| `inputs` | Canonical `paramList` names mapped to `positive_length` or `positive_integer`. Lengths use the native unit. Integers are dimensionless and require positive integral defaults. Omitted optional lengths also need a positive numeric default. |
| `constants` | Named mappings with a positive finite `value`, `quantity: length`, and `pdk_unit` matching `length_unit`. Values are already in PDK units. |
| `expressions` | A single-line expression for each of `ad`, `as`, `pd` and `ps`. |

Expressions accept finite numeric literals, declared names, parentheses,
unary signs, `+`, `-`, `*`, `/`, and `floor(x)` with one dimensionless
argument. Attribute access, indexing, other calls, comparisons, conditional
expressions and modulo are outside the grammar. Use distinct non-keyword
identifiers for inputs and constants.
Every declared symbol must be used. The loader checks dimensions, including
equal dimensions for addition and subtraction and the required area or
length of each output. It also limits each expression to 1,024 characters,
256 syntax nodes, and nesting depth 32.

Declare all four outputs in `paramList` with null defaults, a lower
bound of zero, an unbounded maximum (`maxval: -1`) and
`emit_if_supplied: true`. Areas use `quantity: area` and the square of the native length unit (`p` for µm²). Perimeters use
`quantity: length` and the native length unit (`u` for µm).

Identical families can alias a complete rule and share output metadata
through separate area and perimeter anchors. Include a source citation for
each family using a shared rule. A family with a different constant declares
its own block and can alias just the formulas. This worked sky130 excerpt
shows two ordinary families sharing an entire rule. A third, illustrative
family shows how to share only the equations.

```yaml
nmos1p8:
  PDKDevice: sky130_fd_pr__nfet_01v8
  pinList: {d: drain, g: gate, s: source, b: bulk}
  junctionGeometry: &junctions
    mode: expressions
    source: >-
      libs.tech/xschem/sky130_fd_pr/nfet_01v8.sym:29-32
      libs.tech/xschem/sky130_fd_pr/nfet_01v8_lvt.sym:29-32
    length_unit: u
    inputs: {w: positive_length, nf: positive_integer}
    constants: {ld: {value: 0.29, quantity: length, pdk_unit: u}}
    expressions: &junction_formulas
      ad: 'floor((nf+1)/2)*(w/nf)*ld'
      as: 'floor((nf+2)/2)*(w/nf)*ld'
      pd: '2*floor((nf+1)/2)*((w/nf)+ld)'
      ps: '2*floor((nf+2)/2)*((w/nf)+ld)'
  paramList:
    m: {minval: 1, maxval: -1}
    w: {minval: 0.42, maxval: -1, default: 1.0, pdk_unit: u}
    l: {minval: 0.15, maxval: -1, default: 0.15, pdk_unit: u}
    nf: {minval: 1, maxval: -1, default: 1, emit_if_supplied: true, strict: true}
    ad: &junction_area {minval: 0, maxval: -1, default: null, pdk_unit: p, quantity: area, emit_if_supplied: true}
    as: *junction_area
    pd: &junction_perimeter {minval: 0, maxval: -1, default: null, pdk_unit: u, quantity: length, emit_if_supplied: true}
    ps: *junction_perimeter
nmos1p8_lvt:
  PDKDevice: sky130_fd_pr__nfet_01v8_lvt
  pinList: {d: drain, g: gate, s: source, b: bulk}
  junctionGeometry: *junctions
  paramList:
    m: {minval: 1, maxval: -1}
    w: {minval: 0.42, maxval: -1, default: 1.0, pdk_unit: u}
    l: {minval: 0.15, maxval: -1, default: 0.15, pdk_unit: u}
    nf: {minval: 1, maxval: -1, default: 1, emit_if_supplied: true, strict: true}
    ad: *junction_area
    as: *junction_area
    pd: *junction_perimeter
    ps: *junction_perimeter
nmos_example:
  PDKDevice: example_fet
  pinList: {d: drain, g: gate, s: source, b: bulk}
  junctionGeometry:
    mode: expressions
    source: symbols/example_fet.sym:29-32
    length_unit: u
    inputs: {w: positive_length, nf: positive_integer}
    constants: {ld: {value: 0.35, quantity: length, pdk_unit: u}}
    expressions: *junction_formulas
  paramList:
    m: {minval: 1, maxval: -1}
    w: {minval: 0.42, maxval: -1, default: 1.0, pdk_unit: u}
    l: {minval: 0.15, maxval: -1, default: 0.15, pdk_unit: u}
    nf: {minval: 1, maxval: -1, default: 1, emit_if_supplied: true, strict: true}
    ad: *junction_area
    as: *junction_area
    pd: *junction_perimeter
    ps: *junction_perimeter
```

The loader validates each family independently, including families that
reference an anchor. With `w=4` and `nf=4`, the two sky130 entries emit
`ad=0.58 as=0.87 pd=5.16 ps=7.74`. Declare any differing metadata
directly. YAML merge
keys and file-level rule registries are unsupported.

The `estimate` policy calculates omitted outputs from the device parameters
as emitted in PDK units. Each explicit output, including zero, overrides
only its own estimate. In Python, pass `as` as `**{'as': value}`.
Load with `junction_geometry='pdk_default'` to use the model's defaults
for omitted outputs. Symbolic input expressions are evaluated by the
simulator, so their domains cannot be checked in silk.

Run the static validator, then compare emitted values with the PDK's own
netlister over representative widths and finger counts. Include explicit
overrides, the model-default policy, and symbolic inputs where supported.
The static pass checks the rule's syntax, references, and dimensions.
The comparison checks that the resulting geometry matches the PDK.

Keep a private device-details YAML outside the silk source and package, and
load it with `BasePDK(model_list=..., library_location=...)`. Exported
device schemas include the geometry mode and public parameter interface.
Keep symbolic simulation decks and associated simulator logs or reports
private because they may contain instantiated equations. Numeric decks
contain the realized values. Keep internal pickles and worker payloads
private as well.

### Layout footprints (`layoutGeometry`)

An optional device-level rule estimates one unfolded MOS core. Use
`mode: expressions`, a `source` citation to applicable rules,
`length_unit`, and `inputs: {w: positive_length, l: positive_length}`.
Declare typed length `constants` with `value`, `quantity: length` and
`pdk_unit` in the rule's length unit. Supply a single `expressions.area`
expression giving a positive area in that unit squared. The same bounded
expression grammar used by junction geometry applies here. BasePDK converts
W and L to the rule's units and multiplies the result by instance m.

Give each supported device an explicit rule key. A YAML anchor can
share a block when the same values and cited rules apply. Mark MOS-derived
capacitors and varactors with `mosDerived: true` so a missing rule refuses
automatic sizing. Catalog loading and the validation CLI check these rules.
Exported schemas expose only the mode.


## 4. When you need a `BasePDK` subclass

**No shipped PDK requires a subclass.** GF180MCU
(`silk/pdk/data/gf180mcu.pdk.yaml`) ships with **no `class:` key at all** — two
YAML files and nothing else — and drives ngspice end to end.

The default `class` is `silk.pdk.basepdk:BasePDK`: device-details parsing, unit
handling, parameter validation and netlist emission all come for free.

### What silk expresses

For a deck that needs PDK models, with no per-corner `includes:`, silk emits:

```spice
.lib "<library_location>" <corner>
.include "<extra_include>"
```

The `.include` line repeats for each extra include, or is absent when none
are declared. That fits a PDK whose models are one file with a `.LIB <corner>` section per
corner — sky130. A corner's `includes:` list covers everything else, and both
GF180MCU and SG13G2 use it:

* **Several sections of the *same* file** — GF180MCU: `.LIB typical` pulls in
  the FETs only, while resistors, MIM caps, MOS caps, diodes and BJTs each
  live in their own top-level section (`res_typical`, `mimcap_typical`,
  `diode_typical`, `bjt_typical`, …), so its `typical` corner is seven `.lib`
  lines into one file.
* **One model file per device family (or per corner)** — SG13G2, below.

### Several lib files for one corner

A corner entry may declare its own `includes:` list, and each entry becomes one
`.lib "<file>" <section>` line. This is what SG13G2 needs — its device families
live in six separate corner files:

```yaml
corners:
  typical:
    kind: process
    includes:
      - { file: "…/cornerMOSlv.lib", section: mos_tt }
      - { file: "…/cornerMOShv.lib", section: mos_tt }
      - { file: "…/cornerRES.lib",   section: res_typ }
      - { file: "…/cornerCAP.lib",   section: cap_typ }
      - { file: "…/cornerDIO.lib",   section: dio_tt }
      - { file: "…/cornerHBT.lib",   section: hbt_typ }
```

`file` resolves against `$PDK_ROOT` exactly like `lib_path`. Omit `section` and
the entry is emitted as a plain `.include` instead.

Why explicit pairs rather than deriving the section from the corner name:

* **The section name is not the corner name.** MOS says `mos_tt`, resistors say
  `res_typ`, caps `cap_typ`, diodes `dio_tt`, HBTs `hbt_typ`. No suffix rule
  covers that.
* **`cornerMOSlv.lib` and `cornerMOShv.lib` use identical section names.** The
  *file* is the only thing distinguishing low- from high-voltage devices, so a
  section name alone is ambiguous.

A corner with no `includes:` emits `.lib "<lib_path>" <corner>`,
as sky130 does.

### Compiled Verilog-A models (`osdi:`)

If the PDK's device models are Verilog-A (SG13G2's MOSFETs are PSP 103),
ngspice runs them only as compiled OSDI plugins. Declare them:

```yaml
library:
  osdi:
    - "ihp_sg13g2/ihp-sg13g2/libs.tech/ngspice/osdi/psp103.osdi"
    - "ihp_sg13g2/ihp-sg13g2/libs.tech/ngspice/osdi/psp103_nqs.osdi"
```

Paths resolve against `$PDK_ROOT` like everything else. Declaring them states
a **fact about the PDK**, not a build step — silk never compiles Verilog-A;
that is environment setup (openvaf + the PDK's own compile script), the same
category as installing ngspice. What the declaration buys:

* ngspice decks that need PDK models load the plugins with `pre_osdi <path>` lines at the top
  of their `.control` blocks — ngspice executes these **before parsing the
  circuit**, so no `.spiceinit` or global state is involved;
* On ngspice, missing compiled plugins raise `SimulationError` with
  installation instructions when simulation starts. Netlist generation can
  proceed without the compiled plugins.
* `python -m silk.doctor` warns when declared OSDI plugins are missing;
* Xyce can use a PDK that declares OSDI plugins when the selected corner
  supplies `xyce_includes`, or when it uses the global `xyce_lib_path`.
  Generic corner `includes` take precedence over the global path.
  For a Monte Carlo sample, the selected primary library must be the
  declared Xyce library. If the sample uses a wrapper, its process includes
  must contain that library. Silk checks the selected model files before
  launching Xyce.
* Ngspice batch-write mode (`save_device_currents`) refuses OSDI models because it
  emits no `.control` block.
* a compiled plugin must also be loadable by the selected ngspice binary.
  `silk.doctor` tests this with a circuit-free `pre_osdi` deck and reports
  loading errors with a `SILK_NGSPICE_BIN` hint. An ngspice simulation that
  encounters an incompatible plugin raises `SimulationError`. See
  [installing-the-pdk.md](installing-the-pdk.md) for setup.

**Cross-family corner pairing is yours to decide.** The PDK does not state
which resistor corner belongs with slow MOS; IHP's own xschem templates ship
only typical pairings. silk's `sg13g2.pdk.yaml` pairs slow MOS with worst-case
sheet R/C, and says so in a comment. Check it against your signoff.

### Units

`pdk_unit` describes model units; `user_units` describes author units.

| | `pdk_unit:` | `user_units:` |
|---|---|---|
| **file** | device catalog | manifest, or `load_pdk(user_units=…)` |
| **scope** | one per parameter | one per PDK load |
| **answers** | what unit the **PDK's models** expect | what unit the **circuit author** writes |
| **values** | `base` `u` `n` `p` `m`, or absent | `pdk`, `si`, or any of those prefixes |

`pdk_unit:` is a **fact about the foundry models** — read it off the `.subckt`
lines, it never changes. sky130's take µm (`pdk_unit: u`); GF180MCU,
SG13G2 and ASAP7 take metres (`pdk_unit: base`). Declare `pdk_unit` explicitly for
dimensional factory parameters; the legacy constraint path can infer it
from a suffixed minimum.

`user_units:` is the unit **the team writes in**. It lives in the manifest, not
at each call site, so every engineer using a PDK writes the same unit by
default — the shared file is what makes a team consistent.
`load_pdk(user_units=…)` overrides the manifest for that load.

**All silk manifests declare `user_units: u`** — microns. That is what lets one
circuit source target any of them.

**`pdk_unit:` values are PREFIXES, not units** — the same table serves lengths
(metres → µm) and capacitances (farads → pF), hence `u`/`p` rather than
`micrometre`/`picofarad`. **`base` means no prefix**, the SI base unit as-is. It
avoids confusion with `m`, which means *milli*.

#### One interpreter, one accessor

`BasePDK` is the **only** code that reads a device catalog and interprets
these two declarations. Everything downstream that needs a device's geometry
— `silk.layout`'s area and wire models first — asks the PDK layer for it in
canonical micrometres through `device_geometry_um(device, pdk)` (or
`pdk.device_geometry_um(device)`), which applies the same author→PDK factor
emission applies to caller-supplied values, leaves catalog defaults alone,
and then converts the `pdk_unit:` to µm. A geometry parameter with no
recognised `pdk_unit:` is a catalog defect and raises there; nothing in silk
assumes "untagged means microns". So: tag every W/L (`u` or `base`), and do
not write a second unit table anywhere — see
[api-reference.md §BasePDK](api-reference.md#basepdk).

#### Writing one unit everywhere

Nothing to pass — the manifests already declare microns:

```python
from silk import load_pdk

pdk = load_pdk('sky130')
device = pdk.nmos1p8('M1', d='out', g='in', s='0', b='0', w=1.0, l=0.3)
print(device.to_spice())
```

For the corresponding MOS factories, `w=1.0, l=0.3` emits geometry as follows
(the complete device lines also contain pins, model names and other parameters):

```text
sky130:   w=1 l=0.3
gf180mcu: w=1u l=300n
sg13g2:   w=1u l=300n
```

Other settings:

* `user_units='si'` — the author writes SI base units (`w=1e-6`). Equivalent to
  `user_units='base'`.
* `user_units='pdk'` — the author writes whatever that particular PDK wants, so
  nothing is scaled. With this setting, `w=1` means a micron on sky130
  and a metre on GF180MCU; use explicit author units for portable code.

#### `quantity:` — prefixes apply per dimension

A length in µm scales by 1e6; an **area** in µm² by 1e6 **squared**. Declare
`quantity: area` on such a parameter:

```yaml
area:
  pdk_unit: p
  quantity: area      # default is `length`
```

sky130 diode area uses `pdk_unit: p` because its model expects square
micrometres: the conversion from m² is 10¹². `quantity: area` makes
`area=0.09` written in µm² emit as `0.09`, rather than applying a length
conversion. The supported quantities are `length` (the default) and `area`.

Common geometry units do not make device names or electrical behavior
interchangeable. Select the appropriate factory (`nmos1p8`, `nmos3p3`, or
`nmos_lv`) and resize the circuit for the target process.

## 5. Loading & discovery

```python
import silk.pdk

print(silk.pdk.available())        # ['gf180mcu', 'sg13g2', 'sky130']
silk.pdk.manifest('sky130')         # -> the parsed manifest dict

pdk = silk.pdk.load_pdk('sky130')   # resolves lib_path against $PDK_ROOT
```

`load_pdk(name, *, pdk_root=None, library_location=None, corner=None,
user_units=None)` overrides, all optional:

- `pdk_root` — root to resolve library paths against. By default, the
  `PDK_ROOT` setting comes from the environment, then the user settings file,
  then `~/pdk`; see [settings.md](settings.md).
- `library_location` — replaces the main library path only. Extra includes,
  per-corner include files and OSDI paths still resolve against the PDK root.
  Its existence is checked when running a deck that references PDK models.
- `corner` — overrides the manifest's `default_corner`; membership in the
  declared corner map is not checked at load time.
- `user_units` — `'pdk'`, `'si'`, `'base'` or a prefix such as `'u'` or `'n'`,
  overrides the manifest's `user_units`.

`load_pdk` resolves the library path without requiring the model file to exist;
the packaged catalog remains usable for behavioral simulation and netlisting.
Running a deck containing a PDK device with `simulate()` raises `SimulationError`
if its library is missing, naming the path and installation advice. This applies
to both resolved and explicitly supplied library paths. Run
`python -m silk.doctor` first to report missing libraries before simulation.

Once loaded:

```python
from silk import load_pdk

pdk = load_pdk('sky130')
pdk.corners          # {'tt': {...}, 'ff': {...}, ...} — the full declared map
pdk.default_corner    # 'tt'
```

`Module.simulate(corner=...)` defaults to `pdk.default_corner` when `corner`
isn't passed.

## 6. Validate before you ship

The validator works on **any registered PDK by name** (`--pdk`), resolving the
catalog/lib/corners from its manifest — or on a raw device-details yaml
(`--yaml`) before you've written the manifest:

Run from the silk source checkout with its environment activated, or use
`.venv/bin/python`. Replace `mypdk` and the example paths with your own values. Static validation
needs the installed model files to check definitions, but does not run a simulator.

```bash
# Once your manifest exists — validate the whole PDK by name:
python -m silk.pdk.validate --pdk mypdk            # static (fast, no simulator)
python -m silk.pdk.validate --pdk mypdk --simulate # + per-device ngspice smoke-sim

# Before the manifest exists — validate a device-details yaml directly:
python -m silk.pdk.validate --yaml path/to/my_device_details.yaml --lib /path/to/lib.spice
```

`--pdk` defaults to `sky130`. Exit code `0` = clean, `1` = issues reported
(including `missing_definition`, `arity_mismatch`, `wrong_emission`, `sim_failed`, and the
catalog-only `unsourced_rating` / `bad_provenance` / `rating_convention` from
§3's ratings convention), `2` =
the PDK name, catalog file or model library cannot be resolved. Full details, the
checklist for individual devices, and the pytest regression-guard pattern
(`test_real_pdk_has_no_validation_issues` / `test_all_devices_simulate`) are in
`docs/pdk-validation.md` — read that before authoring a new device-details YAML;
this guide only covers wrapping it in a manifest.

## 7. Checklist: adding a new PDK

1. Write (or point to) the device-details YAML — see §3 and
   `docs/pdk-validation.md`. Any `junction_ratings` you declare need a
   `junction_ratings_provenance` block (§3, "Junction ratings").
2. Write `silk/pdk/data/<name>.pdk.yaml`: `name`, `device_details` path,
   `library.lib_path`, `library.default_corner`, `library.corners` (every
   corner you support, author-declared).
3. Omit `class` to use `BasePDK`; no shipped PDK needs a subclass. If you
   add custom behavior, the optional `class:` field selects its subclass.
   Corner-path resolution belongs in the manifest includes.
4. Drop both files under `silk/pdk/data/` (device-details YAML can live
   elsewhere if `device_details` in the manifest points at it correctly —
   the path is relative to the manifest's directory).
5. Confirm discovery: `python -c "import silk.pdk; print(silk.pdk.available())"`
   should list your PDK; `silk.pdk.load_pdk('<name>')` should load it. Restart
   Python if discovery was already cached before you added the manifest.
6. Add the region-policy entry described in §1 and ensure the YAML files
   are covered by `[tool.setuptools.package-data]` in `pyproject.toml`.
7. Declare junction-geometry ownership for the families that need it.
   Choose a mode and cite its source. Validate expression rules, units and
   references, then compare emitted
   geometry against the PDK netlister across representative inputs and overrides.
   See [Junction geometry](#junction-geometry-junctiongeometry). For devices
   that support automatic footprint estimates, cite and validate each
   [layout rule](#layout-footprints-layoutgeometry).
8. Run `python -m silk.pdk.validate --pdk <name>` (static, then add
   `--simulate`) and fix everything it reports before shipping. Don't drop
   the `--pdk` flag — the bare command defaults to validating **sky130**,
   not your new PDK.
