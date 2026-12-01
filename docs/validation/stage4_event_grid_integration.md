# Event-aware OST GCR source/orbit grids and HZE validation

Follow-up: [separate proton output grids](stage4_proton_output_grids.md) resolve
the positive-shield bin-construction failure described in this historical
checkpoint. The source/orbit/HZE results and their evidence hashes below are
retained unchanged.

## Scope and unchanged physics

This continues the [native matrix/source-grid checkpoint](stage4_native_matrix_source_grid.md).
The diagnosed annual-lag source jumps are now handled by an explicit opt-in
`OstGcrModel(lag_boundary_grid=True)`. The real source model, geomagnetic
operator and native HZE transport are exercised below. At this checkpoint the
complete ordinary GCR pipeline was **not yet compatible** at positive shielding:
its proton operator needed a separate output grid, as documented at the end
of this note and implemented in the follow-up linked above.
The default remains `False`; project settings, source coefficients and solar
timeline conventions are unchanged. This is a numerical representation of
the existing declared model, not a new physical spectral model.
The annual-step solar timeline is an application policy, not an OST
prescription or a measured forecast of a future solar cycle.

For each literal source A/Z, the planner finds all relevant annual boundaries
over the complete mission, retaining both verified energy-side values. Each
ion receives the union of its base grid and those guards. Every monthly source
is evaluated again at the actual union nodes. All components of an ion share
its grid, as do mean, PEAK and CUMULATIVE products; different ions may have
different grids. Original nodes and finite endpoints are retained exactly.
The whole ion roster is assembled before applying the existing completeness
contract; singleton intermediate evaluations must not create spurious
missing-ion findings in a complete final source.

Boundary discovery is cached by identical literal A/Z within one plan, not
repeated for every mission month. Discovery and source-node work have explicit
limits; exceeding a limit raises before any monthly source calculation, never
silently truncates an ion roster. Each spectrum records the grid policy,
base/final/event counts, literal A/Z, mission timeline, exact guard nodes and
base/guard hashes. The ordinary source formula and time weighting are reused.

## Numerical prerequisites

### Floating-point evaluation at annual boundaries

The production expression for `m + 0.5 - delay(E)` can fluctuate around an
integer by a last-bit rounding difference. For example, Fe month 17 around
487.6146156391825 MeV/source A has alternating false/true evaluations of the
`coordinate >= 12` predicate in a small floating-point neighbourhood. Treating
the first adjacent false/true pair as a globally monotone boundary is unsafe.

The finder checks actual neighbouring values and expands a bounded guard
window when needed. A locally nonmonotone case retains the verified wider
interval and an explicit flag, rather than inventing an exact mathematical
root. The grid trace records non-adjacent bracket counts and the largest
relative bracket width. Failure to establish the required sides within the
budget remains an error. This is a local floating-point audit, not a proof of
global monotonicity or physical model accuracy. The scalar OST delay formula
and the annual-step Wolf-number timeline are unchanged.

### Stable integral on neighbouring energy nodes

The existing auxiliary integral spectra use local power-law interpolation.
At two adjacent guard energies, a finite ordinate jump produces an enormous
power exponent. The old separate powers of energy could overflow even though
the interval integral is finite. A numerically stable fallback evaluates the
same antiderivative:

`h = ln(E1/E0)`, `u = ln(J1/J0) + h`,
`I = E0 J0 h expm1(u)/u`, with the continuous limit at `u=0`.

For positive `u`, its equivalent upper-endpoint expression avoids `exp(u)`.
`log1p` retains a representable small energy separation. Ordinary
well-conditioned cells keep their previous arithmetic. No guard cell is
dropped, replaced by a trapezoid, assigned extra time, or renormalized.
Independent high-precision antiderivatives test this fallback.

A final arithmetic review also tests magnitudes far outside the radiation
grids. Either intermediate product `energy*h` or `value*factor` may become a
nonzero subnormal number and lose relative precision before multiplication,
even when the final integral is ordinary and representable. Such intermediates
use the existing log-domain expression, as do zero/infinite intermediates.
Four extreme-scale Decimal references and a genuinely underflowing final area
cover this case; tolerances for the original guard/ordinary-cell tests are
unchanged. This is floating-point hardening, not a physical-domain extension.

Geomagnetic penetration lookup uses binary search for the same interpolation
interval as the previous linear scan. Boundary checks and interpolation
arithmetic, including rounding at exact knots, are retained. This avoids a
linear scan of the expanded rigidity grid for every energy and mode without
changing the access model or orbit samples.

## Fixed validation matrix

The existing source-grid runner has the explicit switch below. It evaluates
GCR on the event-aware grids and leaves SEP unchanged. Refinement changes only
the base nodes (levels 1/2/4); the per-ion guard nodes stay fixed. It does not
attempt to insert geometric midpoints between adjacent floating-point guards.

```powershell
.venv/Scripts/python.exe -B -m radar.validation.source_grid_matrix --bundle outputs/catima_runtime_100_20261201.json --sha256 a4878a0e9f34b289c0673e75dd0b6e1e09e344393f0ffb7a91b039f1e361f283 --gcr-lag-boundary-grid --max-level 4 --max-transport-cases 13000 --output outputs/validation/stage4_event_grid_final_20261201.json.gz
```

Canonical LEO/GEO/HEO, launch 2026, five years, Kp=3, SEP probability 0.1,
both modes and shields 0/0.01/0.1/1/3/10 g/cm² are retained. CATIMA stopping
data and its 100-points-per-decade grid are fixed. Every old failure and every
previously passing ion/source/mode/shield metric remains in the comparison.
Missing table pairs remain null and INCOMPLETE. External common ordinates
must be exact; on-orbit common ordinates retain the previously fixed eight-ULP
rounding ceiling. Actual orbit access is recomputed at the new rigidity nodes.

This matrix checks source integrals (including protons) and primary HZE
energy/LET support, full integrals and seven selected LET thresholds. It does
not establish proton secondary-particle convergence, ERB orbit-grid
convergence, stopping-model physical accuracy or normative-release readiness.

## Measured result: fixed source-density step 2 to 4

The three-level run completed all 12420 requested HZE cases: 11664 supported
evaluations and 756 explicit missing-pair cases. All 1944 supported zero-shield
energy identities pass. The missing GCR pairs Z=84-89 and 91 remain missing;
their current zero source values do not qualify nonexistent transport tables.

The comparison criterion and denominators are unchanged: absolute change
relative to the previous positive metric must be strictly below 1%; zero
and missing references are classified separately. Every one of the previous
69 failing individual comparisons now passes (LEO 34, GEO 17, HEO 18), and no
new failures appear. The largest change among those 69 is 0.233885%.

All 35760 positive individual HZE metric comparisons and all 1170 positive
aggregate comparisons on **2 to 4** pass. There are no zero-to-positive or
positive-to-zero transitions. Full source integrals, including protons,
also pass before and after geomagnetic access.

| Orbit | Largest source-integral change | Largest individual LET-threshold change | Largest supported-exit change | Largest aggregate LET-threshold change |
| --- | ---: | ---: | ---: | ---: |
| LEO | 0.082075% | 0.310124% | 0.082224% | 0.112527% |
| GEO | 0.211101% | 0.547383% | 0.140723% | 0.269360% |
| HEO | 0.082075% | 0.267527% | 0.106769% | 0.141431% |

On the 2-to-4 step, the largest individual change across *all* recorded metrics is 0.587482%
(GEO cumulative GCR He, 0.01 g/cm², unresolved-low-residual ledger). The
corresponding aggregate maximum is 0.587014%. These are unresolved-support
bookkeeping quantities, not physically established stopped-particle fluxes.

The coarser **1 to 2** step still has eight individual failures, with maximum
1.347057%. Thus the report-wide two-step summary must not be described as
entirely passing. The acceptance result above is specifically the complete,
predefined 2-to-4 comparison, not a selection of successful rows. This checks
the selected integrals and seven LET thresholds, not every narrow bin, all
possible device sensitivities or the absolute accuracy of the physical model.

## Independent checks and frozen evidence

Two separate read-only checks recomputed saved values without invoking the
runner's comparison helpers. The full three-level check recomputed 2808 source
integrals, 324 HZE aggregates, 124416 individual metric differences and 3672
aggregate differences. It checked the complete case inventory, all zero-shield
identities and all old failures. Previous external nodes reproduce exactly;
previous common on-orbit nodes differ by at most two ULP, below the unchanged
eight-ULP ceiling. The second check independently verified the full last-step
inventory, 65448 comparison calculations and the 69-case regression set.

The full 92-ion boundary preflight used 89 distinct literal A/Z ratios, 675308
coordinate evaluations, 8922 boundary candidates and 1555560 ion/energy/month
source evaluations. At base density 1, per-ion union grids have 269-369 nodes.
The largest recorded floating boundary-bracket width relative to energy is
1.44175e-14; this is a local representation width, not a physical error bound.

Local evidence is retained under `outputs/validation/`, excluded from Git:

| Artifact | SHA256 |
| --- | --- |
| `stage4_event_grid_final_20261201.json.gz` | `95a5bf73f5e80d440eac8b1cd1a67d05f61ddae11aa6e43aac22d953482f1173` |
| `stage4_event_grid_final_recheck_20261201.json` | `293eb3509aecbcc47c1447825f69977759b96f6a47d1fbfc5edf321df525eda8` |
| `stage4_event_grid_20261201.json.gz` | `09e18dff51af3e5eb758223cc448265aa034f352dba27a38da42edda9dbf0394` |
| `stage4_event_grid_independent_20261201.json` | `bed1761442f0b9d7b366bf471e883c121d735b57500aee94350ae121a28ff737` |
| `stage4_event_grid_child_audit_20261201.json` | `92d28d05b111e4a27b987da8a5ab3c1f27d60b11b42ef1822fe13038783e3698` |
| `gcr_event_grid_preflight_20261201_independent.json` | `90ee4e5ac9b8599a7e2f36a552511840fe1107e81e5e18ce7ecbc000d20432fa` |

After the final extreme-scale arithmetic guard, the entire matrix was run
again on the final source bytes. A separate read-only comparison verified
exact equality of every input, numerical result, trace, warning and decision
in the two full reports. Only the implementation pin for
`src/radar/core/spectrum_ops.py` changed (from `7532b8b6b78ca1395662599c234f37dcf54cba9924c3d446507f0bba4ae44809`
to `2491cb7fa341db5d02df8c0c67a63896ff61be87cef3cce3e7a940888c105734`).
All final code/data pins match the working source. Thus the independent
arithmetic checks above apply to the same numerical values in the final
report; earlier report bytes and hashes have not been rewritten.

The previous uniform-grid report remains unchanged:
`stage4_source_grid4_20261201.json.gz`, SHA256
`c1ce388c2af9c4ce8dbd51c93aad0988d03a0474b5c8b910896ade547839a1cd`.
Its 69 failures are the historical comparison set, not event-aware results.
Code/data hashes in each report identify the calculation snapshot. Passing
this numerical test does not clear provenance, source/model, orbit-policy or
proton-secondary release restrictions. All reports remain `INCOMPLETE` with
`normative_export_allowed=false`.

## Automated regression snapshots

Before the final extreme-scale arithmetic guard, the full suite completed:
**7312 passed**, no failures, errors or skips, in 1293.78 seconds. JUnit:
`outputs/pytest_stage4_event_full_20261201.xml`, SHA256
`286846a806dd319e6fad0ee87998455a385bcb0086f06ea39fc781a13d5db00d`.
That full-suite result is not relabelled as a later source snapshot.

On the final arithmetic implementation, all 28 numerical tests pass, including
the five added extreme-scale cases. Ruff and strict mypy pass for all ten
changed/new source and test modules. The complete numerical matrix was also
repeated on this final implementation, as recorded above.

The expanded affected-module run on the **final** implementation completed
**663 passed** in 565.17 seconds, across 31 modules, with no failures, errors
or skips. It covers all 14 `test_gcr_*` modules; spectrum operations and event
numerics; ERB Appendix E; source-grid/native/acceptance harnesses; CATIMA and
both SRIM integration suites; proton/geomagnetic penetration, local-time
provenance and the five OST penetration/orbit integration suites. JUnit:
`outputs/validation/event_numeric_final_slice_20261201.xml`, SHA256
`b445c2a5956c163f4968fd1f0fe94ac2c12ae90f47f1614b705ecae34b821ef1`.
The five new arithmetic stress cases are included in this count.

Only the disposable `outputs/p4evt` full-suite fixture directory was removed
after its successful completion (400892100 bytes of regenerable test files).
The full-suite JUnit, final-slice JUnit, source inputs, default compatibility
baselines and every calculation/audit report were retained.

## Ordinary-pipeline limitation at this checkpoint and planned follow-up

A separate canonical GEO PEAK smoke (2026, five years, all 92 GCR species,
Al 0.1 g/cm², the fixed CATIMA bundle, event-aware source enabled) reaches the
source, orbit and native HZE calculations, then fails constructing the primary
proton spectrum: `Each spectrum center must lie inside its bin edges.` It is
not counted as a successful end-to-end pipeline run.

The proton source has 369 point samples, including 138 adjacent-binary64
pairs. The existing proton output uses every source point as an output-bin
centre. Between adjacent floating-point values, a strictly interior bin edge
cannot be represented; for example, 1.0016482205670898 and 1.00164822056709 MeV.
The strict spectrum contract is correct and must not be relaxed. Source
guards must not be removed, shifted by epsilon, or replaced by interpolation
on a coarser source to make the output contract pass.

The next bounded change is **separation of source samples and output bins**:

1. Add an explicit optional output-energy grid to the primary, survived-primary
   and secondary proton operators; retain all original source nodes in their
   integration. Keep the existing default behaviour and metadata unchanged.
2. Resolve a common output grid in GCR orchestration. Only an explicitly
   event-aware `OstGcrModel` may automatically use its declared base grid for
   output. Do not recover it from labels or by subtracting guard nodes.
3. Keep input quadrature, source-domain checks and adaptive-secondary source
   partitions separate from output edges and output-array indexing. Preserve
   all TENDL, finite-domain and physical-model warnings. Do not silently change
   the default secondary quadrature or its interpolation assumptions.
4. Preserve exact zero-shield source-grid identity. Validate positive-shield
   output grids strictly; reject invalid or unrepresentable grids rather than
   perturbing them. All primary/secondary/total output contracts must match.
5. Test mapped integrals against an independent analytic reference, separate
   source/output sizes, unchanged source guards, zero shielding, all adaptive
   strategies and exact default compatibility. Repeat the ordinary full-roster
   smoke, targeted regressions and full suite before publishing that change.

Before that change, nine complete default proton-operator results have been
saved to `outputs/validation/proton_grid_default_baseline_20261201.json`,
SHA256 `11cca30d5ae97311ad536a279c268128bc73faf467f8559c020bcaf2a7d7efe5`.
They cover primary, survival and secondary at zero/positive shielding and
three adaptive-secondary strategies, including units, traces and flags.
This checkpoint does **not** implement the output-grid change or enable the
event-aware source by default. It closes the tested source/orbit/HZE numerical
issue while leaving the next integration requirement explicit.
