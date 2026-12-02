# Fixed-energy, original-bin depth scheduling

## Scope and unchanged model

This opt-in continuation of [the depth probe](secondary_depth_probe.md)
changes the scheduling of secondary-proton depth integration, not the physical
transport model. It uses the same original point sources, MF3/MF6 tables,
interpolation, stopping, nonelastic survival, GL4 rule and output-bin edges.
It does not add source-energy nodes coupled to depth/output crossings.

For each fixed incident energy, the existing operator calculates an integral
over depth for each output bin. A crossing relevant only to another bin need
not split this bin's integration. The new schedule retains **every event of
the original bin's own reachable partition**, then assembles its scalar count
into the original vector position. The mathematical integrals are unchanged;
different GL4 partitions need not produce bitwise-identical approximations.

The earlier candidate of pruning events by positive outgoing-PDF support was
not implemented. At the registered 29.964827835194672-MeV point it retained
4617 of 4619 events: common transport events 557 to 555, PDF events 4062 to
4062. More importantly, a full-bin range-availability or MT3 support gate can
change a nonzero result even when PDF density near the crossing energy is zero.
The existing gate semantics are therefore retained without such filtering.

## Implementation and contracts

- `prepare_bin_depth_plan` in `radar.shielding.proton_bin_depth` prepares all
  original bins for one incident energy without calling transport. It requires
  the complete canonical incident-knot set, binds immutable physical inputs,
  and records exact bin edge pairs, work counts and incomplete partitions.
- `calculate_bin_depth_response` invokes the unchanged scalar-bin response.
  Coverage extrema form an interval hull; missing-data flags use OR;
  counters sum **scalar-bin** work, not the old shared-vector depth samples.
- The source integrator selects this only with
  `IncidentPanelQuadrature(depth_partition_strategy="per_output_bin_active_cells")`.
  Its default remains `shared_legacy`. Existing numerical calculations and
  zero-shield delegation are unchanged; nonzero-result metadata gains explicit
  scheduling fields, so serialized traces are not claimed byte-identical.
- Vector and scalar-call budgets are checked for the whole invocation before
  the first response. The remaining depth-work budget is checked for an entire
  next vector before its first scalar call. Exhaustion raises without returning
  a partial spectrum. A bin's crossing-budget fallback is recorded separately
  and never represented as a proven zero or complete crossing calculation.
- No source rebinning, hidden mission-time factor, kinematic clipping,
  positive-density threshold or epsilon merging of events is introduced.

The runner `scripts/validate_proton_incident_panels.py` exposes the explicit
strategy, depth steps 24/48/96 and independent scalar/depth/crossing limits.
Increasing a limit is an explicit run setting, not a production-default change.

## Registered local comparison

The targets and reference responses are those already frozen in
`secondary_depth_probe.md`: actual incident energies
29.964827835194672, 100.03832413987027, 150.0290899296979,
198.79603651452553 and 200.11267121374397 MeV. The last point retains the
partially supported entrance strip above 200 MeV; it is not clipped away.
The original 81 output bins, 0.1-g/cm2 Al shield, comparison window and
survival setting 64 are unchanged. The older 13 responses plus the separate
two-response continuation are authenticated and reused, not recomputed.

The new no-transport preflight completed in 1.195 s: ten vector assemblies,
810 scalar calls and 341584 depth GL4 samples for the five energies at depth
48 and 96. There are no crossing-budget fallbacks or missing active PDFs in
these plans. The predeclared real-pilot limits are 120 s, ten vectors,
810 scalar calls and 500000 depth samples. Separate process-local recording
checks the actual scalar calls and their original bin geometry.

Geometric bin-times-depth work at depth 48 falls from 1512108 to 40568 at
the first energy and from 397872--449064 to 22276--23136 at the other four.
Repeated incident/depth work increases, so these ratios are **not** predictions
of wall-clock speedup.

## Measured result and independent audit

The pilot completed in **33.967128 s**, including preparation. All ten vector
assemblies / 810 observed scalar calls completed. Summed response time was
**32.758 s**, versus **324.393 s** for the ten corresponding saved full-union
responses (about 9.9 times less in these local runs, not a full-source forecast
or a controlled hardware benchmark).

All 15 registered comparisons pass: ten full-union-to-bin-local pairs at
matching depth settings, plus five bin-local 48-to-96 pairs. Independent
Decimal recomputation gives maximum relative integral change 8.815565e-16
and normalized L1 3.286756e-15, both **fractions, not percentages**. Maximum
relative positive-bin change is 1.177285e-13. There are no zero-to-positive
or positive-to-zero transitions; attenuation/stopping incompleteness flags
agree with the ten reference responses.

The independent audit verifies all original 81 edge pairs for each vector,
the actual scalar-call roster, count assembly, coverage extrema, flag ORs and
scalar-counter sums. All 191 old physical-code/data pins excluding the
explicitly changed source-integrator wrapper match the historical references;
the current wrapper plus new module give 193 unchanged live pins before/after.
The older timeout history is preserved, not reclassified as a successful run.

Local evidence (ignored outputs, not distributed numerical oracles):

| Artifact under `outputs/validation/` | SHA256 |
| --- | --- |
| `positive_pdf_crossing_counts_20261202.json` | `51a60b6c1a8bbbbe4038b3a6869aef9026577740accf03a55804d903491cebe0` |
| `proton_per_bin_depth_preflight_20261202.json` | `f4eec85083e7a3481a873f80886e5387e376379bb26c98ce0978f28ea9f2da42` |
| `proton_bin_local_depth_preflight_20261202.json` | `a9d0c52cfb828dc5da7b95a6a5ce9e18b36e3532504553342d0020b3c5057934` |
| `proton_bin_local_depth_pilot_20261202.json` | `4b92973dbc57ffb18bc97307e36e43c0a5d647c7d2548fd6748d2a5cfce7f705` |
| `proton_bin_local_depth_pilot_verified_20261202.json` | `2725c34c75d02e681e3f727d1988d989fcd612892a2ac0724920697892c2bb16` |

Pilot script `outputs/probe_proton_bin_local_depth_20261202.py`:
`c07379a923b407f9bbd9a819afeee26903fcfcc52ddf498fe25a5e6ddc3b4eea`.
Independent verifier `outputs/verify_proton_bin_local_depth_20261202.py`:
`4ca69a930a78c53892b60d61a5caed7b3e0c366767465c5c23c80e8b26f58dea`.
New helper:
`7ac2eaae9b7d61a57bcef93b7734197b3ecdd06013bf981e5c54ba24a98b83db`;
source-integrator wrapper:
`a00fb8b168db807a729b129cc85a20dcc9c31a9d6eab198d525aab7150294f45`.

After all numerical/geometry runs ended, independent review found a
metadata-only mismatch: the legacy schedule described a depth-work budget
that applies only to the bin-local option. Its diagnostic value now explicitly
says `not_applied_shared_legacy`; the bin-local value is unchanged. Current
wrapper SHA256 is
`3da3474d997f3ba3d4be0b01ecfbea759189626c78e7ca533c226c52e756fe27`.
Undoing only that metadata expression in memory reproduces the exact earlier
wrapper SHA above. No helper, physical operator or arithmetic changed; the
final regression covers both metadata values. Historical reports are intact.

## Complete full-source geometry inventory, no transport

The next preflight reconstructs the exact original six-source panel roster:
1916 distinct incident energies and the same 81 output bins, at depth 48.
It forbids all transport-response entry points. The first 60-s invocation
counted 1240 energies and timed out; its incomplete report was preserved.
A separately bounded 60-s continuation authenticated that exact prefix and
counted only the remaining 676 energies in 26.706 s.

The combined ordered, unique inventory contains:

- 1916 vector energies / **155196 scalar-bin responses**;
- **52277232 depth GL4 samples**;
- zero bin-partition fallbacks at the explicit 8192-knot / 32768-record limits;
- zero missing PDFs among the prepared, supported reachable primary cells;
- maximum 713 distinct crossings per bin and 40892 depth samples per energy.

The counts were independently recomputed from all 1916 case ledgers, including
each case's 81-bin sum. This is a complete **work/geometry inventory**, not a
computed radiation spectrum, a wall-time prediction, or full-source numerical
convergence. The original source support and omitted-unknown mass ledger are
unchanged; no missing active-cell PDF does not mean complete TENDL coverage.

Evidence under `outputs/validation/`:

| Artifact | SHA256 |
| --- | --- |
| `proton_full_bin_depth_preflight_20261202.json` | `8ef284f4acc611b3ec0f93c6fc81e030e920d7f7a4643f2e38202db691f79295` |
| `proton_full_bin_depth_tail_preflight_20261202.json` | `5ed595c502442ca9aa7a336ef7ee47a49d3c968951656aa89d40fd497715423f` |
| `proton_full_bin_depth_combined_preflight_20261202.json` | `21b6b8af18543c6c3655070fc400a477d9e47648960dee98724897a7db3a9e58` |

Local scripts `outputs/preflight_full_proton_bin_depth_20261202.py` and
`outputs/preflight_full_proton_bin_depth_tail_20261202.py` respectively:
`d402a6e889e76e08ab89bc401ed074906572224d693ffa13492125cc7c6bb79a`,
`d6414b42a979a7e1ba5921f8e206bae71a12759fbff76cead2c965af25d20228`.
Both invocations preserve the same 191 old physical pins and the then-current
wrapper/helper pins. The combined report retains the original timeout rather
than relabelling that invocation as complete.

## Regression coverage

The independent synthetic tests cover original nonuniform bin geometry,
analytic uniform/narrow PDF mass, mass-range units, full-bin range and MT3
gates outside positive PDF support, incomplete PDF/MT3/range domains, isolated
one-bin fallback and immutable prepared inputs. Budget checks include failure
after one complete vector with zero calls for the next vector; no partial
spectrum is returned. Panel tests preserve source nodes, weights, mode, time
semantics, histories and inherited warnings. Zero shielding delegates exactly
to the existing identity path.

Final focused regression: **648 passed in 32.50 s**, including 26 new bin-depth
tests and one new runner-option test. Ruff and strict mypy pass on the changed
operator, helper, runner and test modules. The tree collects 7635 tests; the
full repository test suite was **not** rerun at this checkpoint.
JUnit `outputs/validation/proton_bin_depth_final_regression_20261202.xml`:
`08e19ed9bb7d2256c3827daed5992667264f2c666c68f4133c867d5406406ed7`.

## Completed full-source follow-up

The subsequent [full-source GEO control](secondary_full_source_bin_depth.md)
has now calculated all 1916 responses and replayed all six original sources.
All six shared-policy-to-bin-local integral/L1 comparisons are below 1%, with
independent cache, source-order and warning audits. This closes the missing
full-source crossing-effect comparison for that fixed case, not the remaining
refinement, physical-model or orbit/shield acceptance gates.

## Qualification boundary

A local five-energy match is not a full-source convergence result. The linked
full-source calculation is a separate subsequent result. Source/output/depth refinement
and the approved orbit/shield matrix remain separate checks. CM-to-LAB
transformation, angular path lengths, later generations and finite data support
remain unresolved physical/model limitations. No numerical agreement here
removes those warnings, permits normative export or completes Stage 4.
