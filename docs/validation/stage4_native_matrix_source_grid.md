# Native HZE orbit matrix and source-grid checks — 2026-12-01

Follow-up: [event-aware GCR source/orbit grids and HZE validation](stage4_event_grid_integration.md).
The historical uniform-grid results below are retained, not relabelled as
results of the event-aware calculation.

## Fixed scope

This checkpoint exercises the current OST source/orbit pipelines and the
explicit diagnostic CATIMA HZE path. It does not choose CATIMA as the default,
qualify its physical accuracy, implement dose/SEE, or declare Stage 4 complete.
The immutable 100-points-per-decade stopping bundle is
`outputs/catima_runtime_100_20261201.json`, SHA256
`a4878a0e9f34b289c0673e75dd0b6e1e09e344393f0ffb7a91b039f1e361f283`.

The canonical matrix is LEO 400/400 km, 51.6 degrees; GEO 35786/35786 km,
0 degrees; HEO 500/39700 km, 63.4 degrees. All use launch 2026, five years,
mean solar-cycle activity, SEP exceedance probability 0.1 and **Kp=3**.
The previous GEO integration snapshots used Kp=4 and are not substituted for
these cases. Positive aluminium shields are 0.01, 0.1, 1, 3 and 10 g/cm²;
zero shielding is checked separately below the public positive-shield config.
Both PEAK and CUMULATIVE retain their own quantities, units and source states.

## Three independent numerical questions

| Check | Changed | Held fixed |
| --- | --- | --- |
| Previous stopping-grid check | CATIMA stopping nodes 100 to 200 per decade | Saved GEO source arrays, access policy, physics |
| Current source-grid check | Actual source evaluation nodes, with new geometric midpoints | Source parameters, endpoints, orbit sampling/access policy, CATIMA 100 grid |
| Separate orbit-grid question | Orbit/time/MLT sampling | Must keep the source and stopping choices fixed |

A positive result in one column is not evidence that the others converge.
COSRAD is a separate implementation for matched comparisons, not a truth
oracle or an automatic authority to modify a coefficient.

## Reference matrix report

The version-5 reference runner executes the normal SEP, GCR and ERB pipelines,
including their existing proton paths. It records full x/y arrays, units,
source and transformation references, typed rosters, missing cases and all
five positive shields. Individual HZE LET spectra and support ledgers are
separate from the aggregate assessment spectrum, avoiding double counting.

The prior strict zero-shield identity includes provenance equality. It stays
available unchanged. A new native numeric identity separately checks exact
energy arrays, bin edges and the physical/unit/time contract, while recording
diagnostic provenance changes. Neither identity approves normative export.
An absent Al/Si pair has null transport/LET ledgers, not an invented zero.

```powershell
.venv/Scripts/python.exe -B -m radar.validation.stage4_spectra --catima-hze-bundle outputs/catima_runtime_100_20261201.json --catima-hze-sha256 a4878a0e9f34b289c0673e75dd0b6e1e09e344393f0ffb7a91b039f1e361f283 --output outputs/validation/stage4_native_matrix_20261201.json.gz
```

All six reference cases completed. Report SHA256:
`053c7858020db3416e841d6942deeb7bcc52f1bfc1a24bd4e6d035974df2cc08`.
It records 4140 native HZE cases. Missing pairs remain explicit for GCR
Z=84–89 and 91: 210 positive-shield cases and 42 zero-shield cases. Their
current source model is exactly zero on the declared grid, but their missing
transport tables are not represented as available zero-valued results.

A separate read-only checker verified the saved report, rather than rerunning
its report-generation functions:

- All six configurations match the canonical orbit/mission/mode/shield inputs.
- All 702 SEP/GCR on-orbit spectra, including complete metadata and traces,
  exactly match source-grid level 1; code/data pin maps also match exactly.
- All 3240 supported positive-shield HZE energy-bin integrals match their
  support ledgers; all 60 aggregate LET arrays equal the direct sum of the
  available individual spectra on their common bin edges.
- All 12 native source-level numeric zero identities pass. Strict provenance
  identities and normative gates remain separate and do not pass merely
  because the numerical zero identities do.
- Maximum relative energy/LET balance residuals are 2.093e-16/2.219e-16.
  These measure arithmetic conservation, **not physical model accuracy**.

Independent check record:
`outputs/validation/stage4_native_matrix_independent_final_20261201.json`,
SHA256 `1920ec6d8ebd97bddda7b79005e8fed1bf316d0776306a95ea35ef5a85680c6e`.
All artifacts remain diagnostic; completion of this six-case run is not
completion of the normative acceptance matrix with qualified final data.

## Actual source-grid refinement

The source-grid runner evaluates the OST formulae again, not an interpolation
of the old ordinates. Each old node is retained exactly. The initial comparison
is GCR 81 to 161 nodes, SEP HZE 165 to 329, and SEP protons 83 to 165. Source
interval endpoints are unchanged: this is not a source-domain extension or
a statement about unmodelled tails outside those finite intervals.

External source states are calculated once per density with the same monthly
solar history, then the ordinary geomagnetic operator is recomputed for the
exact new rigidity nodes on each orbit. Existing source ordinates must match
exactly; common on-orbit ordinates have a separately recorded tight floating-
point check because the access accumulation/interpolation arithmetic can
depend on the neighbouring rigidity nodes. Spectra are never renormalized or
modified to force equality.

Source integrals include protons and HZE before and after geomagnetic access.
Protected convergence in this runner is **HZE only**: original-source measures
are transported through Al and mapped to electronic Si LET. Checks include
source/exit/support budgets and LET integrals above 1, 5, 10, 20, 40, 60 and
100 MeV·cm²/mg, with species and source aggregates reported separately. These
are selected integrals, not a bound for every narrow LET bin or sensitivity.

```powershell
.venv/Scripts/python.exe -B -m radar.validation.source_grid_matrix --bundle outputs/catima_runtime_100_20261201.json --sha256 a4878a0e9f34b289c0673e75dd0b6e1e09e344393f0ffb7a91b039f1e361f283 --output outputs/validation/stage4_source_grid_20261201.json.gz
```

Relative changes use the previous positive integral as the denominator, with
strict acceptance below 1%. A zero reference is not assigned a fabricated
0% change. Both-zero, zero-to-positive, positive-to-zero and missing-table
cases are explicit. Absolute changes normalized to the whole incoming source
are separate quantities. A small full-source-normalized difference does not
erase a large relative difference in a rare LET tail.

The full two-density workload has 8280 requested HZE cases, of which 504 are
explicit missing-pair cases (seven current zero-model GCR species at each
mode/shield/orbit/density). This leaves 7776 supported transport evaluations.
The preflight checks the work limit before expensive calculation.

## Orbit and release limitations

Production geomagnetic access still uses its bounded window: at least 16 days
and 10 orbits, 60 nodes per orbit, 24 independent MLT samples, initial relative
RAAN=0, maximum 400000 orbit samples. Canonical LEO/GEO/HEO use 14959/963/1936
orbit samples respectively. The five-year HEO time-history diagnostic is a
different workload and is not silently invoked or claimed here.

ERB uses the current magnetic-coordinate model and its default 48 by 36
anomaly/node sampling. Old ERB convergence results predating the L/B branch
correction are not acceptance evidence for the current model. This checkpoint
does not refine ERB orbit sampling or the proton secondary-particle quadrature.

Finite-window mission representativeness, mean-access use in peak calculations,
independent MLT averaging, ERB ensemble-versus-trajectory assumptions, source
model qualifications and data-provenance findings remain explicit. Below-
anchor residuals are not classified as proven stopped particles. The full
reference report and source-grid report remain diagnostic and INCOMPLETE.

Reports use exclusive new paths. A `.gz` suffix selects lossless deterministic
gzip, preserving the exact JSON numbers and omitting time/path header fields.
This limits disk use without deleting or overwriting earlier evidence.

## First measured source-density step: 1 to 2

The full source-grid run completed for all three orbits. Its compressed report
is `outputs/validation/stage4_source_grid_20261201.json.gz`, SHA256
`f3669081f1d9f0abbe3c71885f1f6c0ce1a5651e7803eac5c0995f0cfaf1c1a6`.
It retains 8280 requested cases: 7776 evaluated and 504 missing. All 1296
supported zero-shield identities passed across both density levels.

All 22990 old external ordinates reproduced exactly. For each orbit the same
22990 common on-orbit ordinates changed by at most two binary64 ULP, at most
3.74e-16 relative to a positive old value. The predeclared limit was eight ULP;
no values or tolerances were adjusted to force this check to pass.

The full external/on-orbit source integrals, including protons, all changed
by less than 1%. The largest change was 0.329758%, in the external cumulative
SEP proton integral. Supported HZE exit integrals and full represented
energy/LET integrals also passed; their largest change was 0.535102%.

The selected LET-threshold integrals did **not** all pass. Among 35760 positive
individual HZE comparisons, 446 changed by at least 1%: 324 LET-threshold
comparisons and 122 unresolved-low-residual bookkeeping comparisons. These
are 413 distinct orbit/source/mode/ion/shield cases, not 446 different ions.
There were no zero-to-positive or positive-to-zero transitions.

| Orbit / source | Largest HZE input change | Largest supported exit change | Largest LET-threshold change | Threshold comparisons >=1% |
| --- | ---: | ---: | ---: | ---: |
| LEO GCR | 0.303220% | 0.371795% | 9.225524% | 98 |
| LEO SEP | 0.095052% | 0.322710% | 0.469163% | 0 |
| GEO GCR | 0.268769% | 0.535102% | 7.771409% | 121 |
| GEO SEP | 0.155273% | 0.374838% | 1.075105% | 2 |
| HEO GCR | 0.266391% | 0.534716% | 9.005272% | 103 |
| HEO SEP | 0.102255% | 0.374856% | 0.635608% | 0 |

The worst individual tail is peak GCR carbon on LEO, Al 0.01 g/cm²,
LET >=5 MeV·cm²/mg: 3.379120495052878e-7 to 3.067378919879736e-7
cm^-2 s^-1. Its 9.225524% relative change refers to that tail, not the whole
incoming carbon flux (the difference divided by the latter is 1.5952e-9).
The second denominator does not make the first comparison pass.

Eight of 1170 positive aggregate comparisons failed, all in PEAK LET
thresholds. The largest aggregate change was 6.029267%: LEO GCR,
Al 0.1 g/cm², LET >=20. At the same shield/threshold the GEO and HEO GCR
changes were 5.732889% and 5.729518%. Cumulative aggregate comparisons passed
on this step, which does not imply that every individual cumulative ion tail
passed. Low-residual bookkeeping is not a physical stopped-particle estimate.

Independent recomputation from the saved level values, without calling the
comparison functions, reproduced 1872 source integrals by direct `fsum`
trapezoids, 216 source aggregates, 62208 individual HZE metric differences,
1836 aggregate differences and 1404 external/orbit source comparisons,
including their denominators and strict threshold decisions.

The second fixed check is 2 to 4, with the same physics, stopping data, orbit
policy, endpoints, complete roster and thresholds. It is not a selective
removal of rows that failed the first comparison:

```powershell
.venv/Scripts/python.exe -B -m radar.validation.source_grid_matrix --bundle outputs/catima_runtime_100_20261201.json --sha256 a4878a0e9f34b289c0673e75dd0b6e1e09e344393f0ffb7a91b039f1e361f283 --max-level 4 --max-transport-cases 13000 --output outputs/validation/stage4_source_grid4_20261201.json.gz
```

## Second measured source-density step: 2 to 4

The extended run completed with source factors 1, 2 and 4: GCR
81/161/321 nodes, SEP HZE 165/329/657 and SEP protons 83/165/329.
Report: `outputs/validation/stage4_source_grid4_20261201.json.gz`, SHA256
`c1ce388c2af9c4ce8dbd51c93aad0988d03a0474b5c8b910896ade547839a1cd`.
The three-density workload is 12420 requested HZE cases, with 756 missing
pairs and 11664 supported evaluations. Every original level-1/2 source,
orbit, transport and comparison record reproduced exactly; the figures
below describe **only 2 to 4**, not the report-wide union of both steps.

All 936 new source integrals, 108 new aggregates, 62208 individual HZE
comparisons, 1836 aggregate comparisons and 1404 source comparisons were
independently recomputed from saved values. They matched, including the
denominators and strict acceptance flags. All 648 new supported zero-shield
checks passed. External common ordinates are exact; each orbit's 45746
common ordinates differ by at most two ULP. There are no zero transitions.

All full source integrals, including protons, pass: the largest change is
0.211101%, for GEO on-orbit cumulative SEP protons. The largest supported
HZE exit/full represented energy/LET change is 0.140723%, also below 1%.

| Orbit / source | Largest HZE input change | Largest supported exit change | Largest LET-threshold change | Threshold comparisons >=1% |
| --- | ---: | ---: | ---: | ---: |
| LEO GCR | 0.079603% | 0.096966% | 5.824692% | 30 |
| LEO SEP | 0.029856% | 0.074257% | 0.142376% | 0 |
| GEO GCR | 0.071680% | 0.134146% | 5.521956% | 17 |
| GEO SEP | 0.122137% | 0.140723% | 0.547383% | 0 |
| HEO GCR | 0.071820% | 0.133716% | 5.524010% | 18 |
| HEO SEP | 0.031012% | 0.094130% | 0.155515% | 0 |

There are **69 failures among 35760 positive individual comparisons**:
65 LET-threshold integrals and four unresolved-low-residual values. All are
GCR PEAK, covering 68 distinct orbit/ion/shield cases. Every individual
CUMULATIVE and SEP comparison passes on this step. No threshold failure
occurs at shields 1/3/10 g/cm² or at LET thresholds 1/100.

The worst relative individual change is LEO GCR chromium, Z=24, Al 0.1 g/cm²,
LET >=20: 8.876527686173233e-6 to 8.359497294665724e-6 cm^-2 s^-1,
or 5.824692% of that tail. This is not a 5.8% change in the full chromium
flux, and passing the full-flux check does not qualify this tail.

Three of 1170 positive aggregate comparisons remain above the limit, all
GCR PEAK at Al 0.1 g/cm² and LET >=20 MeV·cm²/mg:

| Orbit | Previous integral, cm^-2 s^-1 | Refined integral, cm^-2 s^-1 | Relative change |
| --- | ---: | ---: | ---: |
| LEO | 0.0001596916941001689 | 0.00016451490294110946 | 3.020325% |
| GEO | 0.008487946200761147 | 0.008746875226219647 | 3.050550% |
| HEO | 0.00795140927849213 | 0.008194017170670512 | 3.051131% |

All SEP, CUMULATIVE and combined GCR+SEP aggregates pass on this step.
Combining sources is not a reason to ignore the failing GCR component.
All aggregate bookkeeping values pass as well; the four individual residual
failures are LEO GCR PEAK Z=30/31/32/33 at Al 0.1 g/cm². These remain
unresolved low-energy support, not identified stopped particles.

The aggregate threshold difference is dominated by **Fe/Z=26**, not the
worst-relative Cr tail: Fe increases by 4.0768–4.0992%, contributing
3.1614–3.1773 percentage points of the old aggregate. Cr partially offsets
this (about -0.32 points), Mn adds about 0.27 and Ni offsets about 0.083.
The aggregate difference was negative at 1 to 2 and positive at 2 to 4;
monotone convergence must not be assumed.

The next targeted task is to inspect the source-energy intervals and LET
threshold preimages for Fe, Cr, Mn and Ni at this shield/threshold, then
test an explicit refinement rule against the **entire** remaining roster.
Blindly increasing every grid or changing a physical coefficient to improve
these comparisons is not justified by this numerical result. Production
source-grid defaults and physics are unchanged at this checkpoint.

For reproducible follow-up, the remaining threshold inventory is fixed below.
Every entry is GCR PEAK; notation is `LET threshold: atomic numbers Z`.

| Shield, g/cm² | Failures common to all three orbits |
| ---: | --- |
| 0 | 20: 39; 40: 58; 60: 77 |
| 0.01 | 20: 38; 40: 55; 60: 72, 73 |
| 0.1 | 5: 16, 17; 10: 21, 22; 20: 24, 25, 26, 27, 28 |

Additional threshold failures:

- LEO only, shield 0: 5: Z20; 20: Z40; 40: Z59, 60, 62; 60: Z76, 78.
- LEO only, shield 0.01: 5: Z18, 19, 20; 10: Z28; 40: Z56; 60: Z74.
- LEO and HEO, shield 0.01: 20: Z20.
- GEO and HEO, shield 0.1: 10: Z23.

The four residual cases listed above are separate from this threshold list.

## Bounded follow-up: the controlling source discontinuity

The first follow-up examines only Cr/Mn/Fe/Ni, PEAK, Al 0.1 g/cm²,
LET >=20. It is not another full matrix or a new stopping-model comparison.
For all 36 saved ion/orbit/density cases, independent direct integration of
the source polylines over the incident-energy preimages reproduces the saved
LET integral (maximum relative residual 2.22e-16). Thus the remaining change
in these cases is already present in the represented incident source measure;
it is not introduced by the LET histogram or a missing angular/time factor.

The declared annual-step solar timeline explains the controlling feature.
For mission month `m`, the source evaluates `W(m + 0.5 - delay(E, A/Z))`.
The OST V.8--V.9 delay is energy-dependent; the current application timeline
holds each annual Wolf number constant for twelve months. Crossing a year
boundary therefore produces a discontinuity as a function of energy. The
annual step is a declared RADAR convention, **not an extra OST prescription
or an observed physical energy threshold**. It has not been smoothed or
changed to fit the result.

For the four controlling ions, month index 59 (December 2030) crosses lagged
month coordinate 48. Wlag changes from 21.3 to 11.7, and the pointwise peak
switches from month index 47 to 59, with an approximately 29.4% upward jump.
The continuous NEK contribution is included; no component is discarded.

| Ion | Incident energy interval contributing to LET >=20, MeV/source A | Active source jump, MeV/source A |
| --- | --- | ---: |
| Cr | 25.436846–27.513329 | 27.738823 |
| Mn | 25.647094–28.220469 | 27.013019 |
| Fe | 26.447970–29.539887 | 28.263817 |
| Ni | 27.661340–31.954066 | 29.599740 |

For chromium the jump lies just outside the integration interval but inside
an interpolating source cell. Ordinary linear interpolation spreads the
higher value into the interval. For the other three ions the jump lies
inside it. This explains why uniform refinement can move the tail result
in either direction while changing the full source integral only slightly.

Localization record:
`outputs/validation/gcr_peak_tail_localization_20261201.json`, SHA256
`441c31b0767b2062bd22c928642a370ac96b5a12fa333f78655387cf28fa39ed`.
It pins the preceding full source-grid report and the same CATIMA bundle.

The optional `radar.gcr.lag_boundaries` helper locates annual Wlag changes
using the **actual production floating-point predicate**, not a substitute
solar model. It retains verified left/right energy values, month and Wolf
states, checks a local floating-order neighbourhood, and has explicit work
budgets. Its opt-in grid union preserves every old point and both finite
endpoints. Both sides must be re-evaluated by the source model, not assigned
interpolated ordinates. A lack of events is not a convergence PASS.

This utility does not change ordinary calculation defaults, source formulae,
stopping data, orbit sampling or release flags. It is a bounded implementation
step toward event-aware source grids; the complete remaining ion/threshold
roster still has to be checked before any production-grid replacement.

A bounded cross-check used the published helper on the four local source
domains. All 17 annual transitions matched the independent bisection; each
returned pair was adjacent binary64 values with verified left/right states.
Only those guard nodes were added to the old level-2/4 source grids, and the
source formulae were evaluated again. No LET-preimage endpoint was inserted
to favour this particular integral, and no orbit-access interpolant was used.
For the **external** source integral over the same incident preimages, the
new level-2 to level-4 changes are:

| Ion | Relative change with both source-jump sides retained |
| --- | ---: |
| Cr | 0.00295577848% |
| Mn | 0.000353208281% |
| Fe | 0.00648507681% |
| Ni | 0.00337968697% |

These are four local external-spectrum checks, not new results for the full
on-orbit matrix and not a bound for all 69 remaining comparisons. They show
that explicit event nodes address the diagnosed source interpolation issue
without changing the solar policy or stopping model. The next integration
step is to carry event-aware source grids through the actual orbit operator
and recheck the complete fixed remaining roster.

Frozen helper SHA256:
`f9dad843883a034149c960459e3051eb5aa492086acdb940ae193f110726e306`.
Independent cross-check record:
`outputs/validation/gcr_lag_helper_crosscheck_final_20261201.json`, SHA256
`501eafd2e414751a20d1f316229dda3408f1729007e28c11ef03711cc4df39d4`.
The focused follow-up regression passed 240 tests, including 24 new helper
checks and existing GCR, solar-timeline, source-grid and CATIMA transport
checks; Ruff and strict mypy passed. JUnit:
`outputs/pytest_lag_20261201.xml`, SHA256
`a4c1d6dbee1ef5bad4d8b68fc1e49aaeefffcd9c302fe3a9ee6ae6937c2439fa`.

## Regression evidence

The focused suite passed **357 tests**, with no failures, errors or skips:
reference runner and native provider, source-grid/report I/O, Stage-4
acceptance, geomagnetic access/qualification/orbit frames, and CATIMA
transport/pipeline tests. JUnit:
`outputs/pytest_stage4_matrix_20261201.xml`, SHA256
`03d8b87cad0adf5a4f30708b6e8112eeaa86fd30d7d7be1d3af430d51d113ff5`.
This is the current focused run, not a claim that the full historical suite
was rerun. Unit regressions, raw-report arithmetic checks and physical
qualification are different forms of evidence.
