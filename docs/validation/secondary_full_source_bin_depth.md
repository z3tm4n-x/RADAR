# Full-source secondary-proton bin-local depth control

## Scope and fixed controls

This continues [the bin-local depth pilot](secondary_bin_local_depth.md) with
the **complete incident-energy inventory**, not another five-energy sample.
It concerns the secondary-proton component of the saved GEO GCR case behind
0.1 g/cm2 of aluminium. Six spectra mean three original source-grid levels
(1, 2 and 4) times PEAK/CUMULATIVE, **not six radiation species or sources**.
Their 369/449/609 input nodes, source values, temporal conventions, histories
and warnings are retained exactly.

Controls are fixed before computation:

- original-source GL4 panels, subdivisions 1;
- 1916 distinct incident energies shared by all six spectra;
- the original 81 output bins and their full edge pairs;
- depth steps 48, survival integration setting 64;
- bin-local reachable crossings, 8192 unique knots and 32768 active records
  per bin, without whole-partition fallback in the authenticated inventory;
- exactly 155196 scalar-bin calls and 52277232 planned depth GL4 samples;
- comparison window [0.9336410139190201, 84417.00143573359] MeV;
- original source domain [1, 79432.82347242821] MeV, without cropping its
  unsupported part or treating its missing contribution as known zero.

The reference for the effect of adding crossings is the earlier six-source
**shared-policy depth-48** result, not a physical truth standard. Registered
comparisons are the relative integral change and normalized L1 bin-mass
difference on the same window, with the existing strict 1% criterion. Every
bin and every zero/positive transition is separately inspected. Source-grid
1-to-2 and 2-to-4 comparisons use the new secondary component alone, so a small
primary-plus-secondary total cannot hide a larger secondary discrepancy.

## Parallel execution without parallel source accumulation

Four spawned processes independently evaluate the unchanged pure response
K(E). Workers do not weight sources, multiply by mission duration or reduce
spectra. Each completed vector retains all 81 counts, both coverage hulls,
incompleteness flags and scalar-work counters, together with exact energy,
geometry, immutable-context and payload checksums.

The predeclared whole-job watchdog is 3600 s, including the final replay.
Each complete checkpoint is limited to 32768 bytes; the envelope for 1916
records is 62783488 bytes, below the 64-MiB cache cap. Partial checkpoints are
not spectra. An interrupted attempt remains incomplete and can be resumed
only against its identical frozen context; a missing response is never zero.

After all responses exist, the unchanged official runner prepares the original
panels again and reads the authenticated responses in its **original source
accumulation order**. Fresh plan hashes must match each checkpoint. The five
overlapping depth-48 responses must match the earlier bin-local pilot exactly.
Only after inventory and final pin checks can a staging report be published
as the completed numerical batch. Its status remains physically INCOMPLETE.

The official runner's elapsed time in this arrangement describes **replay**,
not the expensive response computation. The separate attempt record reports
whole-job/precompute wall time and the sum of worker response times; the latter
is not wall time either. These quantities must not be interchanged in speed
claims.

Frozen local wrapper `outputs/run_secondary_bin_depth_parallel_20261202.py`:
`ed834d7fa3af07f485149db22c2f7c7a28ceef4620f698d3fe7fb6fcf27d408f`.
Frozen context:
`10cc9fd38cedaa4520dfdc776e2fdc57c665d6ee1614171e02c56537816b6d4c`.
The public runner is unchanged at
`b967c7196800830a5f16ccc6a5da7ef3a7f7bcd49a3ea6c501181b65a9996c32`.

## Pre-run checks

All 191 historical physical-code/data pins match; the source-integrator
wrapper and bin-local helper match their reviewed versions. All 648 focused
proton tests passed in 33.75 s. An additional 35 local orchestration tests
passed on the frozen wrapper, including shuffled arrivals with exact official
source accumulation, complete-response round trips, corrupted/missing/duplicate
cache rejection, staging publication and failed process-start cleanup.
A four-process Windows smoke test loaded and checked the inputs but requested
no transport, completing with four zero exit codes in 2.777 s.

## Completed full-source result

The job completed without retries in **956.029 s (15 min 56 s)**, below the
3600-s limit. Precomputation took 845.697 s; the subsequent official-runner
replay took 97.496 s and made **zero additional transport calls**. Summed
worker response time is 3257.237 s and is not wall time. All 1916 completed
checkpoints occupy 6187965 bytes, below the 64-MiB cap. No vector remains in
flight or missing.

Two independent saved-data audits passed. They verify the complete original
energy/call/work roster, all 201 frozen context pins, payloads, per-bin work,
original replay order and the full exact responses at the five previously
checked energies. Every one of the six original source records, including
units, time conventions, histories and source-integral ledgers, is unchanged.
No transport is repeated by either verifier.

The table gives absolute relative differences from the earlier **shared-policy
depth-48** batch. All differences shown are percentages. Integrals are secondary
proton flux in cm^-2 s^-1 for PEAK and fluence in cm^-2 for CUMULATIVE, on the
fixed comparison window; they are not dose or single-event-effect results.

| Source level | Mode | New secondary integral | Integral difference, % | Normalized L1, % |
| --- | --- | ---: | ---: | ---: |
| 1 | PEAK | 1.7767233382615892 | 0.00000728275614 | 0.000965607553 |
| 1 | CUMULATIVE | 127879929.36134496 | 0.00000742896944 | 0.000966399245 |
| 2 | PEAK | 1.776950043734827 | 0.00000728256860 | 0.000965597215 |
| 2 | CUMULATIVE | 127893533.74220245 | 0.00000742863998 | 0.000966388652 |
| 4 | PEAK | 1.77711762221449 | 0.00000728276238 | 0.000965595810 |
| 4 | CUMULATIVE | 127903328.59245068 | 0.00000742874301 | 0.000966386933 |

All six integral and normalized-L1 comparisons satisfy the registered strict
1% criterion. Across all six spectra, the maximum positive-bin relative
difference is **0.0168536223%** (bin index 1). There are no zero-to-positive or
positive-to-zero transitions. This establishes that the previously omitted
crossing partition has a small observed effect for this complete fixed GEO
control, rather than only for the earlier five incident-energy samples.

With the new schedule, source-grid 2-to-4 integral changes are
**0.00943068041% PEAK** and **0.00765859693% CUMULATIVE**, both below 1%.
These are secondary-only denominators, not a smaller fraction of the much
larger original source or a primary-plus-secondary total.

No bin's crossing partition overflows and no prepared supported primary cell
has a missing PDF. Only the two warnings specifically about omitted crossing
partitions / exhausted crossing-knot budgets disappear. Ten common transport
and numerical reasons remain alongside four inherited source/orbit reasons:
**14 reasons per output spectrum**. The unchanged ledgers still record 100
response-resolution-limited panels and 380 omitted unsupported panels.
The calculation-complete flag is true, while physical/release qualification
and Stage-4-complete flags remain false; these statements are not contradictory.

## Reproducible local evidence

Raw spectra, checkpoints, staging files and local diagnostic scripts remain
under ignored `outputs/`; they are not published as normative oracle data.
The implementation used is the feature-branch commit `c39a7f9`, unchanged during
the entire run.

| Artifact under `outputs/validation/` | SHA256 |
| --- | --- |
| `proton_incident_panels_bin_local48_20261202.json` | `87b3c592f29ee4f5f50537e4b6cf8aad4b044f1516bc92ed19da0a085ede8c0e` |
| `proton_full_bin_depth_batch_verified_20261202.json` | `7c58162a3404e37c01c810b2f75094c6a11c967f927eb1df37c9bc4d561b7da4` |
| `proton_full_bin_depth_cache_verified_20261202.json` | `1f923ca5ebbfc331f00a34abc2c6785e70e806ec7642ea33c036384e457bc56c` |
| `proton_incident_panels_s1_depth48_20261201.json` (previous comparison) | `598e66ddac84837192b928161c4f977863bdb94433eeab98ab38ef0bce732052` |
| `proton_full_source_pre_run_tests_20261202.xml` | `aa85ee2dbeb7bf14c8721288262a8e0819240db2b7575740359c92bcbfb863d5` |

Successful attempt record:
`proton_full_bin_depth_job_20261202/attempt_e4eaee55c0ee424e898d0dc5212991cd.json`,
SHA256 `c7b9a6940e568e0a648f2b94cc70d33bb48fc88cb383213e002047384796f10a`.
The complete checkpoint set is in that job's `checkpoints/` directory, bound
to the context hash above. Original-order response requests have SHA256
`e3b065127094d6a0854b14b3ef6122c14864859d78fd4afcbf67f43156cad115`.

Independent local verifiers:

- `outputs/verify_full_bin_depth_batch_20261202.py`:
  `c307c0ec682ee8241256705a1df95da8189f8085b0fd30037207a24d7aab130d`;
- `outputs/verify_full_bin_depth_cache_20261202.py`:
  `43fb20ed234883c8c53968a5129c5c680c15abee3256ae6a9c7d1ac97a61896f`.

The cache verifier also passes 21 independent synthetic/saved-record tests,
including rejection of malformed records even after their payload checksum
has been recomputed. The public source, transport code and data files have not
been edited in this calculation-only follow-up.

## Interpretation boundary

This check measures the effect of the complete bin-local crossing partition
for one fixed full-source GEO case. It does not by itself prove a full-source
48-to-96 depth refinement, outer-panel refinement, output-bin refinement or
the whole orbit/shield matrix. Existing source-resolution and unsupported-domain
ledgers remain relevant. Physical reference-frame, angular-path, later-generation
and finite nuclear/stopping-data limitations remain separate; passing numerical
comparisons neither removes them nor authorizes normative export or completes
Stage 4.

The next matrix step can investigate reusing these same pure K(E) responses
for the saved LEO/HEO GCR sources at 0.1 g/cm2. This requires a **new** source
manifest and exact energy/plan matching, while retaining the original GEO
checkpoint provenance. Nested source grids alone do not ensure matching GL4
nodes: the same shared outer partition of all three levels must be preserved.
An 18-source batch retaining the six GEO controls and adding twelve LEO/HEO
records is a candidate; those additional records have not yet been validated
or computed in this follow-up. Other shields, output bins or quadrature
settings require their own response inventories and checks.
