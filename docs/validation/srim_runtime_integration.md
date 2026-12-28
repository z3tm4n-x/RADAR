# SRIM in the ordinary calculation path — 2026-12-01

> Historical only. The runtime and CLI described below were retired after
> [2d67c92](https://github.com/z3tm4n-x/RADAR/tree/2d67c9207c5fdf11ce04725ac47cf4f1abe551da).
> See [current project handling](../usage.md) and [offline comparisons](../../tests/archive/README.md).

## Delivered change

The authenticated native SRIM Al/Si inventory can now be selected in the normal
`radar run` command and Python calculation API. It is no longer available only
through separate validation runners. This is an explicit, diagnostic HZE
provider inside the OST profile, **not approval of a normative release**.

The path is CLI/project I/O → calculation → configured SEP/GCR pipelines →
native HZE transport → ordinary spectrum and particle-balance output tables.
Proton energy transport, source models, geomagnetic calculations and ERB remain
unchanged. Selecting SRIM prevents loading or using both legacy HZE tables;
there is no fallback to those tables for missing native ions.

Default runs without the new option retain their old behavior. The local bundle
path is not saved in project configuration. Every repeat calculation must
explicitly select the bundle again; result metadata retains the bundle SHA256
and the native Al/Si member hashes. Neither SRIM executables nor local archives
are distributed with this code change.

## Use

For an existing project file, in PowerShell:

```powershell
.venv/Scripts/python.exe -B -m radar run INPUT.json --output RESULT.json --srim-hze-bundle outputs/srim_upper_full_20261105/observed_upper_full.zip --srim-hze-sha256 d4754dce59446a44d8c96ffe9853feb4102a70ade2e3e839737eaff63289434c
```

Both flags are required together. The archive and its individual records are
authenticated once before calculation or project-file writes. Incorrect SHA,
missing files and malformed ZIP input fail without modifying the project.

Python callers may pass `srim_hze=SrimHzeTransportOptions.from_bundle(...)` to
`execute_calculation`, `calculate_project_file`, or either configured SEP/GCR
pipeline. The options also accept explicit energy and LET display edges.

## Transport and boundary policy

No new stopping formula or model splice was introduced in this step. The
previously exercised bounded operator is reused:

- Al path increments integrate **electronic plus elastic nuclear stopping**
  analytically through the piecewise log-log interpolant. The inverse uses the
  same interpolant. Native projected range is not substituted for path range.
- The first positive tabulated energy defines only a coordinate origin, not a
  known range to rest. Below-anchor residuals remain in a separate unresolved
  category; this category must not be presented as a proven stopped population
  or as a numerical-error percentage.
- Incident particles outside the Al table domain remain explicitly accounted
  for. No high-energy extrapolation, endpoint normalization or CATIMA splice
  is performed. In particular the GCR high-energy tail has not disappeared.
- Silicon LET uses electronic stopping only. The original source measure is
  integrated over every LET-bin preimage, rather than differentiated/inverted
  through a turning point or reconstructed from a display histogram.
- PEAK keeps rate units; CUMULATIVE keeps mission fluence. The transport applies
  no additional time, angular or material-density multiplier. Literal source
  mass parameters remain unchanged.

Combining already aligned explicit LET bins now sums their ordinates without
reconstructing logarithmic boundaries from arithmetic centers. This preserves
the exact common edges, including zero, and their particle integral. Legacy
requests for a different/common-center grid retain the existing rebinning path.

## Result contract

Each source/shield exports individual energy spectra, individual and aggregated
HZE LET spectra, and a support ledger. Individual LET tables are **not** added
a second time to the aggregate assessment product. The ledger contains source
integral, supported exit integral, display-window losses, unsupported Al input,
below-anchor residuals, Si-domain losses and separate balance residuals.

Missing native pairs have rows with reasons and null numerical fields, not
fabricated zero spectra. All missing-case reasons also reach the pipeline and
release checks, even when no output spectrum can be made. Fractions use the
original finite source integral, not a renormalized represented subset. Unknown
source tails beyond that declared interval remain unknown.

The old optional proton/mixed direct-ionization LET diagnostic is not generated
with this HZE route; an explicit warning records that omission when requested.
The proton energy calculation is unchanged. No dose or SEE implementation step
is claimed here.

## Checks and present boundary

Portable tests cover routing through both sources and both modes, the five
positive reference shields, zero-thickness lower-level identity, exact LET-bin
aggregation, missing pairs, immutable runtime inventory, disabled legacy HZE
loaders, source mass consistency, units, saved metadata and fail-before-write
CLI errors. The pre-existing public `ShieldingConfig` still requires positive
thickness; zero remains a separately exercised lower-level control.

Final focused/regression verification: **432 passed**, no skips or failures
(`outputs/pytest_srim_runtime_release_20261201.xml`). Ruff and strict mypy passed
for all 16 changed/new Python files. Historical Si/paired-control tests were
also exercised separately: 139 passed; historical reports were not rewritten.

Real ordinary CLI runs used GEO 35786/35786 km, inclination 0°, launch 2026,
five years, SEP probability 0.1, Kp=4 and Al 0.1 g/cm², in both modes. They used
the full authenticated 84-pair inventory and the default source rosters, not
synthetic source fixtures. Each saved result contained 341 spectrum tables,
two support ledgers and the existing explicit SEE placeholder. The ledgers
contain 24 SEP and 91 GCR requested ion cases; seven GCR pairs (Z=84–89,91)
are absent from the native inventory and remain explicit missing cases.
Their saved 81-point on-orbit spectra are exactly zero in both modes; current
OST parameters have C=0 and no NEK/AKL entries for these species. This is a zero
contribution in the implemented source model, not physical absence of the ions.

Independent read-only verification of the saved results confirmed exact bin
edges in 220 native spectral tables, the separation of 108 species-LET tables
from two aggregate LET tables, and binwise equality of each aggregate to its
species sum. Maximum relative particle-balance and LET-balance residuals were
2.15e-16 and 2.21e-16, respectively. Both snapshots reload through the normal
project reader and have `has_errors=false` (distinct from release eligibility).

Local integration artifacts (not committed):

- `outputs/stage4_native_runtime_peak_verified_20261201.json`, SHA256
  `2f96322a4d141efae60d5ac3fa8a4f23aeb152a4f32bce21eadeb55584360039`;
- `outputs/stage4_native_runtime_cumulative_result_20261201.json`, SHA256
  `469496ff1f84684d4b1e26d7be4fe5697e4852441b4f959399e47647dae39cfe`.

These are integration runs, not the complete LEO/GEO/HEO acceptance matrix or a
claim of full energy coverage/convergence. `normative_release` remains
`INCOMPLETE`; the default OST resource audit and its five findings are not
silenced or reclassified by selecting this runtime provider. The next physical
closure is the unsupported-energy policy/data, especially the GCR upper tail.
