# Secondary protons: bounded depth-integration check

## Fixed comparison and scope

This continues the [original-source panel check](secondary_original_source_panels.md).
The next independent numerical axis is the depth integration: 24 versus 48
base depth intervals. These are integration intervals inside the same
Al 0.1 g/cm² shield, not different shields or a new 3D geometry.

The six saved GEO GCR proton sources remain unchanged: source-grid factors 1/2/4, each
in PEAK and CUMULATIVE, 35786/35786 km, inclination 0 degrees, launch 2026,
five mission years and Kp=3. The outer incident quadrature stays at subdivision
1, the output at the same 81 bins, survival integration at 64 steps and the
added depth-crossing budget at 128. No formula, coefficient, stopping or
nuclear table, source model, temporal factor or ordinary pipeline default is
changed. There is no automatic continuation to depth 96 for the full batch.

The baseline is the completed depth-24 report
`outputs/validation/proton_incident_panels_s1_20261201.json`, SHA256
`b0433f1acd0f6ea9d967586fa645a79b52bf7a07ae21c566956fdaa8480e56bd`.
It is reused rather than rerunning the same transport to manufacture a new
baseline. The shared source-independent response permits one six-source batch,
not six redundant response calculations.

## Runner changes and guards

`scripts/validate_proton_incident_panels.py` now accepts `--depth-steps 24|48`,
default 24. It passes the selected value to the unchanged operator and stores
it in the report. Other controls are unchanged. The output check additionally
requires the exact requested bin edges and the exact paired source history,
not just compatible dimensions or temporal units.

The script SHA changed from
`dd21893186f5da177c50b2c75e5a470207001bc876521d9c444c49ec7c577304` to
`dccb35d6f479a91a470e3c710131c52f2baf2ccc91ca1ab0c75dcb1f128a365d`.
This reviewed runner change is the **only** allowed difference between the
196 input pins of the two depth reports. All 195 other pins must match and
the physical source tree/data must remain unchanged. Output metadata may
change only in the final trace's `depth_steps`, apart from the numerical
ordinates themselves. The source records, partition records, qualification
flags, units, warnings and other controls must match exactly.

The full depth-48 batch is bounded before launch by 8192 vector responses and
an external 900 s subprocess watchdog, with a matching CLI completion budget.
No over-budget partial spectrum may be published as a completed result.

Pairwise acceptance measures for every fixed source/mode are the absolute
relative change of the common-window secondary integral and
`sum_j(abs(N48_j-N24_j))/sum_j(N24_j)`, with bin counts clipped to the same
comparison window. The latter prevents cancellation between bins; it is not
a maximum pointwise relative error. Positive/zero transitions are reported
separately. The declared threshold is <1%, not a physical-accuracy claim.

## Completed depth 24-to-48 comparison

The single depth-48 batch completed in 580.403 s within its predeclared 900 s
watchdog. It used the same 1916 vector response energies and all six original
sources. Independent verification found exactly the one allowed runner-pin
change, with all 195 other pins unchanged and matching live files; all source,
geometry, partition, unit, warning and non-depth metadata checks passed.

Relative changes in percent, each compared against its own depth-24 result:

| Source factor / mode | Secondary integral | Normalized L1 bin counts | Maximum positive-bin change |
| --- | ---: | ---: | ---: |
| 1 PEAK | 0.0000566782% | 0.00207000% | 0.0466526% |
| 1 CUMULATIVE | 0.0000565989% | 0.00207398% | 0.0467183% |
| 2 PEAK | 0.0000566695% | 0.00206992% | 0.0466502% |
| 2 CUMULATIVE | 0.0000565913% | 0.00207391% | 0.0467163% |
| 4 PEAK | 0.0000566710% | 0.00206994% | 0.0466509% |
| 4 CUMULATIVE | 0.0000565921% | 0.00207392% | 0.0467168% |

All six integral/L1 comparisons satisfy the declared <1% criterion. There
are no zero-to-positive or positive-to-zero output-bin transitions. The
largest positive-bin relative change is in bin 0, source factor 1 CUMULATIVE;
this measure is reported separately from the normalized L1 total.
Source-factor 2-to-4 changes at depth 48 remain 0.00943068060% PEAK and
0.00765859703% CUMULATIVE. These numbers establish the observed pairwise
stability of the base-depth policy for this batch, not a complete depth
error bound or physical validation.

Calculation: `outputs/validation/proton_incident_panels_s1_depth48_20261201.json`,
SHA256 `598e66ddac84837192b928161c4f977863bdb94433eeab98ab38ef0bce732052`.
Independent check: `outputs/validation/proton_depth_24_48_verified_20261201.json`,
SHA256 `6471a74325762200df17961f206526be0717e376f0ff48cf2d10759a4e676825`.
Verifier: `outputs/verify_proton_depth_pair_20261201.py`, SHA256
`3bbb54277fd5efce42f6c4d516275c8d443c3918d79f2554daef665cc35a2c38`.
The check used independent Decimal histogram integrals and validated the
stored source/legacy comparisons without recomputing transport.

## Geometry-only crossing preflight

Before a more expensive crossing-aware reference, a separate preflight
reconstructed the exact 1916 rounded incident response energies from the
saved source panels. All transport response functions were disabled with
fail-fast guards: **zero transport responses** were evaluated.

The existing base-depth rule includes mapped physical/table knots in addition
to the requested uniform intervals. Its complete work inventory is:

| Existing depth policy | Incident energies covered | Depth intervals | GL4 points |
| --- | ---: | ---: | ---: |
| Base 24 | 1916/1916 | 77592 | 310368 |
| Base 48 | 1916/1916 | 123576 | 494304 |

The increase is approximately 1.59264 in depth-sample count, not exactly 2.
This is not a measured runtime ratio.

The crossing-aware geometry retained per-energy reachable primary/PDF cells.
For grouping, a conservative range hull is used; the existing depth operator
then filters events for each actual incident energy. A filtered partition
from one energy is never reused as if it covered another energy. Raw event
geometry may be cached only under fixed tables, output bins and shield.

Predeclared limits were 60 s wall time, 1,000,000 cumulative depth intervals,
8192 events and 32768 attached records per diagnostic partition, and 200000
cached geometric events. These are
**preflight-only** limits; the actual transport's 128-knot policy was not
increased. The preflight stopped at its interval limit in 3.630 s and remains
incomplete:

| Active-crossing geometry | Incident energies covered | Depth intervals | GL4 points |
| --- | ---: | ---: | ---: |
| Base 24 plus active crossings | 991/1916 | 487848 | 1951392 |
| Base 48 plus active crossings | 991/1916 | 511632 | 2046528 |

The counted energies span only 1.0001144389936263 to 12.526961032830114 MeV,
59 of 152 reachable-cell groups (the last partial). The 30–200 MeV
region was **not** counted in this partial pass. There was no partition
fallback or missing PDF support within the processed part. Its interval
totals are not extrapolated to a full runtime. The preflight is not a
completed crossing-aware spectrum calculation.

Report: `outputs/validation/proton_active_depth_preflight_20261201.json`,
SHA256 `ee97a515eacad6d8516ac4cbb00142650e2d77a863e56e444dcbab0a367a60a9`.
Script: `outputs/preflight_proton_active_depth_20261201.py`, SHA256
`fef45c7a032c0c7886334feba1375486c81b8a7262d6a0ed83e0e715e7e49cd6`.
The limit exit occurs before the worker's final pin check; any later live-pin
verification is separate evidence, not a retroactive claim that this raw
partial report completed that check.

A separate no-transport audit checked all 1916 base energies, 991 distinct
counted active energies, the partial-group accounting, interval totals and
exact active-path equality for every retained row. All 192 physical code/data
pins matched live files and remained stable during **that later audit**.
Report: `outputs/validation/proton_active_depth_preflight_verified_20261201.json`,
SHA256 `1bbc681281f96eae19e3a513e8ed8dcd6ec2a490bf99c3f4e7227b1601c307d1`.

## Bounded local crossing-response pilot

Before seeing response values, five targets were fixed at 30, 100, 150, 198.8
and 200.17 MeV. The nearest actual S1 response energy was selected, ties lower:
29.964827835194672, 100.03832413987027, 150.0290899296979,
198.79603651452553 and 200.11267121374397 MeV. The last lies in the retained
partially supported entrance strip above 200 MeV.

At each energy the declared variants were base48, full reachable-cell active48
and the same active partition with base96. This is a fixed-energy response
per **one incident proton**, not a flux, fluence, or recalculated source
integral. Physical operators, the 81 output bins, 172 incident table knots,
Al 0.1 and survival64 were unchanged. All metrics use the same common window,
clipping raw bin counts by overlap width divided by bin width. No time factor
is applied. All five diagnostic active partitions passed geometry preflight
without missing PDF support or a partition fallback; their integration
accuracy still had to be tested.

The predeclared limits were 15 vector responses, 200000 GL4 depth samples and
300 s enforced by a parent watchdog. The exact preflight required 82324 GL4
samples. Pure arithmetic and mocked serialization checks ran before physical
responses; the fixed preflight was authenticated again by the worker.

The watchdog stopped the pilot after **300.012 s**, with **13/15 responses**
saved. Four energy triplets completed; at 200.11267121374397 MeV only base48
completed. No retry or timeout increase was performed. The two comparisons
requiring its missing active responses remain explicitly **UNAVAILABLE**,
not zero or passed. All eight available comparisons were independently
recomputed from saved raw counts:

| Actual energy, MeV | Base48 to active48 integral change, absolute | Base48 to active48 normalized L1 |
| --- | ---: | ---: |
| 29.964827835194672 | 0.000006753073% | 0.001248173% |
| 100.03832413987027 | 0.000007955979% | 0.001061241% |
| 150.0290899296979 | 0.000004999371% | 0.000956970% |
| 198.79603651452553 | 0.000002606531% | 0.000873826% |
| 200.11267121374397 | UNAVAILABLE | UNAVAILABLE |

For the four completed active48-to-active96 comparisons the integral and
normalized L1 differences are below 6e-14%, at floating-point roundoff level.
All eight available pairs satisfy both registered <1% criteria, with no
zero/positive bin transitions. This is evidence for **four local responses**,
not completion of the five-point pilot or the full source-spectrum depth
check. At the first energy, base48 took 0.826 s while active48 took 87.457 s;
the complete crossing approach has a substantial runtime cost in this case.

The raw partial report has no worker `done` record or final pin confirmation.
Subsequent arithmetic/live-pin auditing is separate evidence. Completed raw
responses are retained and are not recomputed to conceal the budget exit.

- Pilot script: `outputs/probe_proton_depth_crossings_20261201.py`, SHA256
  `3cda2c364c27b7cce5d0576e7bfe7f03d7a0842d0877eda9073d283b48ca67d0`.
- Authenticated preflight: `outputs/validation/proton_depth_five_energy_preflight_v2_20261201.json`,
  SHA256 `99c630d8160a608cfd2a04fedfaacffe3d6d9aaad396e4bf6f197b1f4aa41242`.
- Partial pilot: `outputs/validation/proton_depth_five_energy_probe_20261201.json`,
  SHA256 `d707b7bc1ecece5e03466783c55e604da7022d5354de2a2474350422f3cba477`.
- Saved-count arithmetic audit: `outputs/validation/proton_depth_five_energy_probe_arithmetic_20261201.json`,
  SHA256 `9983c75c4dfe0f7076e4185dd6e5083e192f43caa0d4653f16ce7cb3c9350738`.

At the 2026-12-01 checkpoint, the next finite calculation was only the two
missing active responses at 200.11267121374397 MeV. The separately bounded
continuation is recorded below; it does not turn the original timed-out
invocation into a completed one. Broader crossing-aware qualification and
runtime improvements remain separate from this local pilot.

## Two-response continuation, 2026-12-02

Only the missing active48 and active96 responses were calculated, under a
new predeclared 120 s parent watchdog and a cap of two responses / 10016 GL4
depth samples. The previous 13 responses were authenticated and reused, not
recomputed or overwritten. The continuation reproduced the complete original
geometry preflight exactly and rejected any missing set other than those two
fixed-energy responses. Its wrapper passed a mocked two-call/serialization
check before any physical calculation. Physical source code/data, the pilot
script and all original inputs remained unchanged.

The continuation completed in **35.174 s** (active48: 16.865 s; active96:
17.384 s). At 200.11267121374397 MeV, with the same fixed comparison window:

| Comparison | Absolute relative integral change | Normalized L1 bin counts |
| --- | ---: | ---: |
| Base48 to active48 | 0.000012847690% | 0.001112649% |
| Active48 to active96 | 2.01e-14% | 4.51e-14% |

Together the two immutable runs now supply all **15 responses / 10 local
comparisons**. All ten satisfy the declared integral and normalized L1 <1%
criteria. The maximum base48-to-active48 integral difference over five energies
is 0.000012847690%; maximum normalized L1 remains 0.001248173%. This completes
the registered five-energy pilot **across two runs**, not the original 300 s
invocation and not a complete source-spectrum crossing-aware convergence test.

Continuation script: `outputs/resume_proton_depth_tail_20261202.py`, SHA256
`b1c0f813c57997d95b67a774c827fd8d93f3cfb44240dd8be0953826f1750c15`.
Its zero-response preflight:
`outputs/validation/proton_depth_tail_resume_preflight_20261202.json`, SHA256
`9a8741b45917feebf5ac1574e81047ca90bec6030c3250cc4d048ed781ff1dd7`.
Completed continuation: `outputs/validation/proton_depth_tail_resume_20261202.json`,
SHA256 `74e1b338039ebe633169d3590c04658f637c8077e6ed509256f04587b572cf83`.

The original partial pilot was independently audited without transport;
its eight available and two unavailable comparisons were preserved as history:
`outputs/validation/proton_depth_five_energy_probe_verified_20261201.json`,
SHA256 `07fd7814395a3df5dd9a4148e9d8a71fa55dd5e1594d38cc6582f77b4eb9846e`.

A separate merged audit authenticated both runs, preserved the old 13 records
exactly and added only the two registered missing keys, with no duplicates.
It verified all 15 responses / 82324 planned GL4 samples, independently
recomputed the ten comparisons with Decimal arithmetic, and checked all 192
physical code/data pins and six fixed artifacts before and after the audit.
There are no zero/positive transitions; the maximum individual positive-bin
relative change among these local pairs is 0.019225970%. The older timeout
and newer successful final pin check remain distinct.
Merged audit: `outputs/validation/proton_depth_tail_resume_verified_20261202.json`,
SHA256 `31f1821755b18e648f161797939972d3514011a8689ec33397ce53c087bebd9d`.
The audit did not recompute any transport response; complete local coverage
does not set full-source, physical-accuracy or release flags to true.

## Subsequent scheduling follow-up

The [original-bin depth scheduler](secondary_bin_local_depth.md) now retains
each original bin's full reachable partition separately. Its ten responses
at these same five energies agree with the saved full-union calculations at
roundoff level, with substantially less measured work. This is a new opt-in
numerical schedule, not removal of physical events or qualification of the
complete source integral. The historical findings below remain valid for the
default shared-partition policy.

## What this can and cannot close

Despite the small depth 24-to-48 changes, both base rules may miss the
same narrow PDF/output-boundary feature. The whole added crossing partition
is currently discarded when its 128-knot budget is exceeded, with an explicit
warning. A small base-depth pairwise change cannot clear that warning or
establish a complete depth error bound.

The reference-frame, angular-transport, higher-generation, finite reaction/
range-domain and source/orbit limitations also remain. This step does not
change production defaults, authorize normative export, or complete Stage 4.

## Regression

All 501 focused tests passed in 42.79 s, including the seven new cases for
depth selection, unchanged controls, malformed depth arguments, altered
interior bin edges and a same-mode/different-source history substitution.
JUnit: `outputs/validation/proton_depth_24_48_regression_20261201.xml`, SHA256
`ae3a09298e991e46acde223f51b8a4437ac4f2085bfde4edd202569357116e88`.
Ruff and strict mypy passed on the changed runner and test module. The tree
collects 7608 tests; the full repository suite was not rerun at this checkpoint.
The 56 operator/runner tests were also repeated on 2026-12-02 and passed in
1.16 s after the separate continuation. Raw reports, reference archives and
local diagnostic scripts remain local; they are not published as repository
fixtures or correctness oracles.
