# Independent proton source/output grid probe

Follow-up: [original-source secondary panels](secondary_original_source_panels.md)
investigate the boundary weighting identified below and introduce a separate
opt-in integral. The historical default-operator measurements on this page
remain unchanged; they are not results of that new operator.

## Scope and fixed inputs

This follows the [separate proton output-grid integration](stage4_proton_output_grids.md).
The probe uses actual saved OST GEO proton sources: 35786/35786 km, inclination
0 degrees, launch 2026, five years, mean solar-activity setting, Kp=3 and
Al 0.1 g/cm². PEAK and CUMULATIVE are evaluated separately. No formula,
coefficient, transport table, geometry, temporal factor or default is changed.

The source report is `outputs/validation/stage4_event_grid_final_20261201.json.gz`,
SHA256 `95a5bf73f5e80d440eac8b1cd1a67d05f61ddae11aa6e43aac22d953482f1173`.
Its source factors 1/2/4 were produced by evaluating the actual source model
and orbit operator, not interpolating existing ordinates. They contain
369/449/609 proton nodes: 81/161/321 base nodes plus the same 288 guard nodes.
The source point-domain remains [1, 79432.82347242821] MeV. All shared ordinates
and guard sets are exactly nested in both modes. The two factor-1 source
records exactly reproduce the previous ordinary-pipeline snapshots.

`proton_grid_sources.py` authenticates the compressed report before parsing,
limits compressed/decoded input size, restores every typed spectrum field
losslessly, and checks the GEO profile, modes, units, ordered levels, guards,
nesting, orbit trace and retained qualification restrictions. Missing records,
changed hashes, malformed/duplicate fields and mixed domains fail closed.
The source formulas are not re-evaluated by this loader.

## Separate grids and a genuinely common comparison window

The output family is log-uniform with 81/162/324 bins. It is a **new numerical
family**: the historical nonuniform 81-centre grid is not its coarse level.
The requested outer interval is inherited from that historical grid; no
source node or ordinate is removed or moved to create the output family.

For requested outer bounds a,b and N bins, centres are
`exp(log(a) + (j + 1/2) * (log(b) - log(a)) / N)`, j=0,...,N-1.
This is numerical mesh construction, not a new radiation model. The existing
production centre-to-edge operator derives each actual bin edge. Outer drift
must be at most 64 ULP; collapsed or invalid grids are rejected.

Binary64 derived outer edges need not be bitwise identical. The lower edges
are 0.9336410139190199, 0.93364101391902 and 0.9336410139190201 MeV; the upper
edge is 84417.00143573359 MeV for all three. Every comparison therefore uses
the **same intersection**, [0.9336410139190201, 84417.00143573359] MeV, fixed
before either mode or phase runs. No ordinate is extended into an uncovered
strip. Metrics separately retain actual-bin totals, the common-window integral,
represented contributions outside the window and uncovered widths. Even a
one-ULP uncovered strip makes the full-window result `None`, not zero.

Clipping a bin integrates its declared constant bin-average representation;
it is not knowledge of a physical sub-bin distribution or an unknown tail.
Source integrals use all original point-sample intervals, including guards.
No additional SAS/time or solid-angle multiplier is applied.

## Primary and survived-primary: completed 3 by 3 probe

Each mode evaluates all nine combinations of source factors 1/2/4 and output
bins 81/162/324. Comparisons change exactly one axis at a time. The following
values are maximum absolute relative changes in percent over the fixed values
of the other axis; the denominator is the preceding positive result.

| Refinement | PEAK primary | PEAK survived primary | CUMULATIVE primary | CUMULATIVE survived primary |
| --- | ---: | ---: | ---: | ---: |
| Source 1 to 2 | 0.144487969% | 0.144495166% | 0.153160968% | 0.153165787% |
| Source 2 to 4 | 0.047402435% | 0.047405067% | 0.048956332% | 0.048958010% |
| Output 81 to 162 | 1.39e-14% | 0.000013839% | 0% | 0.000010193% |
| Output 162 to 324 | 0% | 0.000010392% | 0% | 0.000006761% |

All 48 component comparisons meet the strict <1% integral criterion in this
bounded scenario. Primary output-total invariance is expected from conservative
bin integration; it does not prove that the coarse grid resolves spectral
shape, device-response thresholds, dose or SEE. Survival uses the existing
representative-path rule and its 64 integration steps; its separate numerical
and physical limitations are not qualified by this output-grid probe.

Independent review recomputed the source and histogram integrals using separate
expressions: all values matched bit-for-bit. Both report hashes and all 193
distinct code/data/input pins matched the current files. No fresh transport
calculation was used as the purported independent reference.

## Default-secondary probe and qualification boundary

The bounded secondary plan is (source factor, output bins) = (2,81), (4,81),
(4,162), independently in each mode. It checks one source pair and one output
pair; it is **not** a completed three-level secondary convergence ladder.
Primary, survived-primary, secondary and total are compared separately.

The secondary operator remains the existing point-value times logarithmic-cell
width rule with 24 depth steps. Required incident/depth-quadrature, reference-
frame, angular-transport and higher-generation warnings are explicitly checked;
an unexpected operator/default change aborts the probe. Small pairwise changes
cannot remove those warnings or establish adaptive-quadrature closure.

Both modes completed all three planned secondary cases. Their measured
secondary-only source-grid changes **fail** the <1% criterion:

| Component/refinement | PEAK | CUMULATIVE |
| --- | ---: | ---: |
| Secondary, source 2 to 4 at 81 output bins | **3.526412703%** | **3.597787304%** |
| Total, source 2 to 4 at 81 output bins | 0.047654338% | 0.049121436% |
| Secondary, output 81 to 162 at source factor 4 | 3.67e-14% | 3.42e-14% |

For PEAK the retained secondary integral changes from 1.8813925035040264 to
1.815046839267102 cm^-2 s^-1; for CUMULATIVE it changes from 135565905.17636397
to 130688532.25180966 cm^-2. These are incomplete diagnostic contributions,
not qualified predictions including the unavailable reaction-energy domain.
The total alone would hide the secondary failure. The near-invariant output
integral points to the incident-energy calculation as the next numerical
investigation; it does not prove a specific formula or table wrong.

Independent review exactly reproduced all 24 secondary-phase component
integrals and all 16 comparisons. The 12 primary/survived-primary component
records matched the corresponding primary-phase results, including metadata.
All component sums and all 193 input pins per report were checked independently.

The point-domain remains fixed, but this legacy incident-cell rule has changing
outer cell edges: source factors 2/4 give upper edges 81887.00002513439 and
80650.57729293211 MeV. The lower edge remains 0.999176907055857 MeV. These cell
domains, rectangular weights and endpoint weights outside the point-domain are
reported separately from the point-source integral. They are numerical weights,
not estimates or bounds on a physical missing source tail. The changed highest-
energy endpoint cells remain far above the retained TENDL support after this
shield; their physical secondary contribution is still unknown.

## Bounded localization of the PEAK secondary difference

A separate local attribution replay retained every original x coordinate and
the same input-cell weights, output grid, kernel and depth policy. Five masks
partitioned y by **entrance-cell centre**: [1,10), [10,30), [30,100), [100,200)
and [200,Emax], with the final endpoint included. These are groups of discrete
quadrature samples, not exact continuous-source energy-band integrals.
The masks sum exactly to the original source at every node. The fixed default
operator is linear in y; the regrouped output was checked against the unmasked
baseline in every bin with a predeclared 1e-10 relative / 1e-14 absolute tolerance.

| Entrance centres, MeV | Factor-2 retained count | Factor-4 retained count | Signed change |
| --- | ---: | ---: | ---: |
| 1 to 10 | 0.0000447937 | 0.0000440318 | -0.0000007620 |
| 10 to 30 | 0.0125731924 | 0.0125490225 | -0.0000241699 |
| 30 to 100 | 0.3116015590 | 0.3237314214 | +0.0121298625 |
| 100 to 200 | 1.5571729583 | 1.4787223635 | -0.0784505948 |
| 200 to Emax | 0 retained | 0 retained | 0 retained |

Units are cm^-2 s^-1. Zero retained above 200 MeV is not a bound or a proof
of absent physical production. Full unmasked warnings remain in the report.
The largest change is in 100-200 MeV, partly offset by 30-100 MeV. This
localizes the next investigation; it does not yet distinguish cell-weight,
incident-response threshold, endpoint-support or depth-quadrature errors.

All 10 masked calculations completed in 114.66 s (declared budget 180 s).
Summed integrals differ from the unmasked values by only 4.44e-16 and 6.66e-16;
all binwise superposition checks pass. No formula, table or ordinary source
was replaced. Local report: `outputs/validation/secondary_incident_bands_20261201.json`,
SHA256 `6e8344021cfa37172930df83d758d7b455d614b783c3f9c88caba5132b3859fa`.
Replay script: `outputs/localize_secondary_incident_bands_20261201.py`, SHA256
`041e9a477bb5e1d622089c254d8853c6023d0b40fb04b17e288b318155fbfef6`.

The next bounded task is to inspect the incident weights and energy-dependent
response in 30-200 MeV, especially the 100-200 MeV contribution and the TENDL
support boundary, then compare against integration of the original piecewise-
linear source. Any adaptive reference must account for unresolved work rather
than treating a budget-truncated result as an accurate reference. Increasing
only output-bin count does not address the observed whole-window discrepancy.

## Reproducibility and regression scope

Runner: `scripts/validate_proton_grid_convergence.py`. Required arguments are
`--source-report`, its explicit `--source-sha256`, `--mode peak|cumulative`,
`--phase primary|default-secondary`, and a new exclusive `--output` path.
The current profile and shield are deliberately fixed, not silently overridden.
`--max-seconds` is checked between and after cases; a hard wall-clock limit
must be enforced by the caller. A budget exit never publishes a complete report.
Every completed report retains full sources/components, metrics, comparisons,
timings and unchanged before/after input hashes.

| Report under `outputs/validation/` | SHA256 |
| --- | --- |
| `proton_grid_primary_peak_20261201.json` | `19f8cd72b26ad44084c763e529d98cd0140f68013c99439d23289ee41b96bd85` |
| `proton_grid_primary_cumulative_20261201.json` | `c451bce1cf4b2fdbfa966ac553a59815760a8fce93a0c64f574d5540f689a8dc` |
| `proton_grid_secondary_peak_20261201.json` | `cb9a7d457416a2a47b8f186b46b7af5f458290f08687698c0c3abe00924de977` |
| `proton_grid_secondary_cumulative_20261201.json` | `21bbff650aa759b90fa465c4facf72fcf09c27339566e5f9880a422e89c5622e` |

The focused regression passed **497 tests in 35.37 s**, including all 110 new
cases and related source-grid, output-grid, GCR pipeline and secondary-runner
tests. The final tree collects 7552 tests; this checkpoint did not repeat the
entire repository suite. Ruff and strict mypy passed on all six new versioned Python
files. Existing physical operators and normative data were not edited.

JUnit: `outputs/pytest_proton_grid_probe_regression_20261201.xml`, SHA256
`3528f22450c8f12fe1c34484d5eefccd1377b3bd9f730ab8ae92069c69601a15`.

The previous completed full-run temporary directory `outputs/p4pgrid` was
removed after checking its exact workspace path and absence of links:
400948387 bytes of regenerable test artifacts. Its JUnit, all source evidence,
calculation outputs and reference reports were retained.

## What this does not close

All reports remain `INCOMPLETE`; normative export, physical qualification and
Stage-4 completion remain false. This is one orbit and one shielding depth,
not the complete six-scenario/five-depth acceptance matrix. Missing HZE pairs,
source/orbit conventions, data/model qualification and finite source/TENDL
coverage are unaffected. Dose and SEE implementation is not part of this step.
