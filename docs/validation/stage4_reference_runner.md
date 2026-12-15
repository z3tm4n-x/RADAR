# Stage 4 reference spectrum runner

`radar.validation.stage4_spectra` is the long-running diagnostic runner for the
approved Stage-4 matrix. It executes OST 134-1044-2007 SEP/GCR and the selected
ERB pipeline for:

- LEO: 400/400 km, 51.6 degrees;
- GEO: 35786/35786 km, 0 degrees;
- HEO: 500/39700 km, 63.4 degrees;
- launch year 2026, five mission years and SEP exceedance probability 0.1;
- aluminium depths 0.01, 0.1, 1, 3 and 10 g/cm2;
- both `peak` and `cumulative` assessment modes.

The canonical matrix uses the existing default **Kp=3**. The earlier saved
GEO SRIM/CATIMA runtime checks used Kp=4 and must not be treated as identical
inputs when comparing this matrix. No source, orbit or transport formula is
changed by this runner.

Run a separate six-case matrix for each engineering model from the repository
root. Use the same CATIMA bundle for both. AE8/AP8 requires local SpacePy/IRBEM;
AE9/AP9 requires the local IRENE installation and `RADAR_IRENE_HOME`. See
[offline setup](../../README.md). Each report needs a new path.

```powershell
.venv\Scripts\python.exe -m radar.validation.stage4_spectra `
  --erb-model AE8/AP8 --output outputs\validation\stage4-ae8.json.gz
.venv\Scripts\python.exe -m radar.validation.stage4_spectra `
  --erb-model AE9/AP9 --output outputs\validation\stage4-ae9.json.gz
```

Unlike `radar init`, the reference runner preserves the historical OST
Appendix A matrix **when the option is omitted**, for replay of the archived
commands below. This is not the AE8/AP8 v5 calculation. The profile controls
the recorded inputs, runtime model, audit scope and bundled resource hashes.
An audit from a different profile is rejected. Do not edit the runtime code
or bundled data while a matrix is running: the runner compares hashes at both ends.
The AE9/AP9 matrix tests the normal ten-orbit Mean path, not a mission-wide
scenario. Neither profile grants normative release.

The output is deterministic for a fixed program and data release: it contains
no timestamp, elapsed time or host-dependent path. A smaller developer smoke
run can be requested without changing the fixed full-matrix definition:

```powershell
.venv\Scripts\python.exe -m radar.validation.stage4_spectra `
  --scenario LEO --mode cumulative `
  --output outputs\validation\stage4-leo-cumulative-smoke.json
```

The JSON records the complete input contract, program and model versions,
strict profile-scoped normative-data audit, and every selected on-orbit and
behind-shield spectrum. Each spectrum entry includes product kind, physical
quantity, units, species, completeness, reasons, grid extent and a trapezoidal
or bin-conservative integral according to the ordinate basis. Every positive shield depth records its
required, observed and missing product kinds. It also records typed product
signatures so a kind is not considered complete unless all required particle
groups are present: proton and HZE for SEP/GCR energy spectra, proton and
electron for ERB, and the canonical aggregate HZE direct-ion LET product
behind shielding. Protons are not included in that canonical LET product.
The LET role, product enum, particle enum and `ParticleSpecies.is_aggregate`
identify it; display labels are never parsed.

Schema `radar.stage4.spectrum-reference.v5` checks the exact multiset of shield
depths against the calculation configuration, including missing, unexpected
and duplicate depths. It also verifies each spectrum's actual shield, source,
location, mode and typed contract instead of trusting its enclosing stage.
The exact OST ion roster is checked on orbit, at every positive depth and at
zero shielding: the positive-abundance B.9 entries for SEP and H through U for
GCR. A partial ion selection remains a diagnostic calculation.

Each spectrum carries the contract trace needed to reproduce and audit the
artifact: angular and temporal bases, mission duration, shielding descriptor,
complete model reference with document/dataset references, and every structured
transformation step with its parameters. Version 5 also saves the actual `x`
and `y` arrays and explicit bin edges, not only their extents and integrals.

Zero shielding is checked separately through the low-level transport functions
at 0 g/cm2. It is never inserted into `ShieldingConfig`, whose public contract
continues to require positive thicknesses. The report records exact equality,
maximum differences, tolerances, missing products and explicit incomplete
reasons for these identities. Product keys must match one-to-one, without
missing, extra or duplicate spectra. Identity equality and release readiness
are separate gates: identical incomplete spectra still cannot be released.

## Explicit native HZE providers

The original default remains unchanged. To evaluate the current whole-domain
CATIMA alternative, explicitly select its authenticated portable bundle:

```powershell
.venv\Scripts\python.exe -B -m radar.validation.stage4_spectra `
  --catima-hze-bundle outputs\catima_runtime_100_20261201.json `
  --catima-hze-sha256 a4878a0e9f34b289c0673e75dd0b6e1e09e344393f0ffb7a91b039f1e361f283 `
  --output outputs\validation\stage4-catima-matrix.json.gz
```

SRIM uses the mutually exclusive pair `--srim-hze-bundle` and
`--srim-hze-sha256`. In Python, `execute_stage4_reference_case` and
`run_stage4_reference_validation` accept `hze_transport=...`. A custom case
executor cannot be combined with a selected provider: this would otherwise
allow a provider label to be attached to a different calculation silently.

The bundle is authenticated before work. The native route uses the ordinary
SEP/GCR pipelines and the selected provider at every positive shield and in
the low-level zero-shield check. It does not load the legacy HZE transport
tables; proton and ERB calculations are unchanged. The report records provider
and bundle SHA, plus hashes of current RADAR Python code and packaged normative
inputs. A mid-run change to that code or data prevents report completion.

Each positive-depth `native_hze_transport` section and the corresponding
zero-depth section retain every requested ion case, including missing pairs
with null ledgers and explicit reasons. The section includes the primary and
LET support ledgers, finite-source units, dataset references and individual
HZE LET arrays. These individual LET spectra are diagnostic members, **not an
additional assessment contribution**: the ordinary spectral stage contains
the canonical aggregate only once. The seven zero-model GCR species without
native table pairs remain missing cases; no tables or zero spectra are invented.

The original strict zero-identity verdict is deliberately unchanged. Native
transport adds diagnostic provenance/reasons and uses the equivalent `Al`
material label, so that strict metadata identity is false even with unchanged
energy arrays. The additional `native_zero_numeric_identity` tests exact
one-to-one typed product keys; `x`, `y`, explicit edges and ordinate basis;
units, particle/species, source, mode, angular/temporal basis and mission duration;
and actual Al zero thickness. Only this additional check recognizes the `Al`
alias. All changed metadata is recorded before/after. Its success cannot turn
the strict metadata gate or a normative release gate green. Positive native
stages likewise recognize only `Al`/`aluminium` as the same declared material,
so correct native labels do not produce a false depth-mismatch warning.

Output paths must be new: existing reports are refused before calculation and
are never overwritten. A `.gz` suffix selects deterministic gzip compression
of the same sorted, indented finite JSON plus newline; ordinary `.json` remains
supported. The CLI writes case-start/completion progress to stderr when an
output file is selected, preserving stdout JSON. Python callers may supply a
`progress` callback; it does not change calculation inputs or report contents.

## Status and limits

This artifact is always marked `diagnostic_only`, `numerical_gold: false` and
`normative_export_allowed: false`. Its calculated values are not frozen by unit
tests. Formula/data verification, numerical convergence, physical qualification
and cross-code comparison remain separate evidence. A COSRAD comparison needs
its version, matched settings and exported precision; COSRAD is not treated as
an error-free numerical or physical truth standard.

Current unverified or incomplete normative resources and any pipeline
incompleteness are copied into `release_gate.blockers`; they are never hidden or
replaced with synthetic spectra. By default the command succeeds when the
diagnostic calculation itself completes. CI or a controlled release check may
add `--fail-on-release-blockers` to request exit code 1 whenever blockers remain.
