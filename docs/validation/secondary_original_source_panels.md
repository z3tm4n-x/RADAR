# Secondary protons: integrating the original point source

Follow-up: the [depth-integration check](secondary_depth_probe.md) keeps this
incident-energy rule fixed and tests the next independent numerical axis.

## Scope and reason for the change

This continues the [independent proton grid probe](stage4_proton_grid_probe.md).
The legacy secondary operator samples the incident response at each source
node and multiplies it by a logarithmic cell width. It does not integrate the
declared piecewise-linear point source. In the fixed GEO case, source refinement
2 to 4 changed the retained secondary integral by 3.5264% in PEAK and 3.5978%
in CUMULATIVE, although the total proton result changed by less than 0.05%.

The common source node at 198.79603651452553 MeV lies below the 200 MeV upper
limit of the retained TENDL reaction data. Its right cell boundary moves from
205.69052753807009 to 202.18981384801668 MeV on refinement. The legacy rule
assigns the whole cell the response at its centre, including the part above
the tabulated reaction limit. Thus a source-grid change also changes this
unresolved boundary weight.

An independent reaction-only diagnostic compares the original piecewise-linear
integral of `F(E) * sum_MT(sigma_MT(E)*Y_MT(E))` with the legacy centre-times-cell-
width sum, without depth transport, attenuation or exit-energy transport. That
one cell accounts for 99.5507% / 99.3906% of the change in the **legacy-cell**
proxy in PEAK/CUMULATIVE. The original-source integral proxy instead changes
by +0.0093421% / +0.0075385%. This supports the diagnosis but is **not** an exact
decomposition of the full secondary-transport discrepancy or a physical
accuracy estimate.

Clipping entrance energies at 200 MeV would be wrong. For the existing range
table and Al thickness 0.1 g/cm², `R(200)=33.1074 g/cm²` and
`R^-1(R(200)+0.1)=200.34141811427946 MeV`. An entrance proton in that strip
can slow into the tabulated reaction domain. The new operator retains it.
Above the reachable domain the missing physical production remains unknown,
not zero. No TENDL tail is extrapolated.

## New explicit numerical option

`radar.shielding.proton_incident_panels.calculate_secondary_panel_spectra`
is an opt-in batch operator. It does not replace the ordinary pipeline,
the legacy secondary function or the existing adaptive variants. No source
formula, coefficient, stopping table, MF3/MF6 table or physical model changed.

For source `F_s(E)` and output bin `j`, the retained contribution is
`N_s,j = integral F_s(E) * K_j(E) dE` over the original source point-domain.
`K_j(E)` is the existing single-incident-particle response, including the same
depth, production, survival and exit transport. Output ordinates are
`N_s,j / bin_width_j`. This is a numerical integral, not a new OST formula.
PEAK and CUMULATIVE keep their own amplitudes and units; there is no additional
mission-duration or solid-angle multiplier.

The common partition contains every node of every input source, the existing
reaction/PDF/yield/attenuation/range knots and their full-depth range images.
Each source is evaluated as its own original piecewise-linear function; no
source remapping, smoothing, guard deletion or endpoint extension occurs.
Different sources only share the source-independent response vectors at
identical incident energies for identical tables, shield, output bins and
depth policy. The cache exists for one invocation only.

Each panel uses four-point Gauss-Legendre quadrature, with optional binary
subdivision factors 1, 2 or 4. Source amplitudes use the local mathematical
coordinate `t=(1+g)/2`: `(1-t)*F(a)+t*F(b)`, not a fraction reconstructed from
the rounded response coordinate `E=a+t*(b-a)`. Both computations still use
floating-point arithmetic. This matters for adjacent-float guard
nodes: on `[100,nextafter(100,+inf)]` with endpoint amplitudes 0 and 1e16,
the source mass is 71.05427357601002, even when rounded response nodes collide
with endpoints. Re-evaluating the source at rounded response coordinates can
lose that mass. The new operator retains it and explicitly marks limited
response resolution; it does not claim that a narrow response was resolved.

Unsplittable panels are retained and counted. Unsupported intervals are only
omitted after a conservative range-domain/support check, not an inverse-cap
comparison alone. The report separately records the evaluated and unsupported
**source** integrals; these are not estimates or upper bounds on a missing
secondary output. The partition preserves the original source integral to
floating-point precision.

The complete set of response energies is budgeted before the first expensive
response evaluation. Budget exhaustion raises without returning a partial
zero-filled result. This bounds response work, not the memory cost of an
arbitrarily large caller-provided source. The validation loader separately
limits input size.

The inner depth policy is unchanged: 24 base depth steps, 64 survival steps
and the existing 128-knot depth-partition budget/fallback. On the fixed real
tables, the 172 inner incident knots exactly match the legacy operator.
Previously tested mapping-local birth-survival partition reuse is enabled;
it reuses the same integration partition, not a coarser approximation.

## Qualification boundary

All positive-shield results remain `INCOMPLETE`. Fixed-rule refinement can
measure pairwise agreement, but is not a rigorous full-result error bound.
Unresolved narrow response panels, incomplete depth/output crossings, depth
accuracy, MF6 reference-frame conversion, secondary angular transport, higher
generations and unsupported reaction/range domains remain explicit.

This numerical option does not establish normative compliance or complete
Stage 4. It does not change `1.68`, the pending helium coefficient `6.6e-2`,
the source/orbit conventions, missing HZE coverage, dose or SEE calculations.
Zero shield delegates to the existing exact zero-secondary identity with the
original source grid and metadata.

## First measured batch: source refinement

Subdivision 1 completed all six source/mode cases in 307.158 s, using 1916
vector responses. The comparison window is unchanged:
[0.9336410139190201, 84417.00143573359] MeV. The following are retained
secondary-only integrals, not complete physical predictions:

| Source factor | PEAK, cm^-2 s^-1 | CUMULATIVE, cm^-2 |
| --- | ---: | ---: |
| 1 | 1.7767224606421368 | 127879866.48285584 |
| 2 | 1.7769491661542272 | 127893470.86637971 |
| 4 | 1.7771167445280487 | 127903265.7109086 |

| Source refinement | PEAK change | CUMULATIVE change |
| --- | ---: | ---: |
| 1 to 2, original-source panels | 0.012759760% | 0.010638409% |
| 2 to 4, original-source panels | 0.009430679% | 0.007658596% |
| 2 to 4, historical legacy-cell rule | 3.526412703% | 3.597787304% |

These comparisons use the preceding positive result as denominator. The
factor-4 values differ from the legacy operator by -2.089758452% in PEAK and
-2.131224900% in CUMULATIVE. That is a difference between numerical operators,
not a measured improvement in physical accuracy. Source refinement alone
does not validate the fixed panel quadrature or its inner depth rule.

The batch retained all original source nodes in a 910-node base partition.
It counted 100 response-resolution-limited panels and 380 unsupported
intervals; no unknown physical contribution was declared zero. The existing
depth-partition budget was exceeded, so its established fallback and warnings
remain active. None of these conditions is cleared by the small source-grid
differences.

Independent verification authenticated all 196 live code/data/input pins,
matched all six sources exactly to the source matrix, checked output edges,
paired transformation chains and unit/mode metadata, and recomputed histogram,
source and partition integrals using Decimal arithmetic. It also recomputed
all source comparisons and legacy differences and checked warning/false-flag
preservation. No fresh transport calculation was used as the independent
reference.

## Second measured batch: panel refinement

Subdivision 2 completed in 578.116 s within its predeclared 900 s watchdog,
using 3628 vector responses and 1680 panels. All 196 input pins, six original
sources, output bins and depth/survival settings are identical to subdivision
1. The source 2-to-4 changes remain 0.009430680% PEAK and 0.007658597%
CUMULATIVE. Factor-4 integrals are 1.777116802274977 cm^-2 s^-1 and
127903269.92117426 cm^-2, respectively.

Panel refinement 1 to 2 was compared at **each fixed source level**, separately
in both modes. Maxima across source factors 1/2/4 are:

| Panel-refinement measure | PEAK | CUMULATIVE |
| --- | ---: | ---: |
| Absolute integral change / previous positive integral | 0.000003249473% | 0.000003291758% |
| Sum of absolute bin-count changes / previous positive integral | 0.000036685987% | 0.000036801576% |

The second measure uses `sum_j(abs(N2_j-N1_j))/sum_j(N1_j)` over the same
comparison window. It prevents cancellation between different output bins;
it is **not** the maximum pointwise relative error or a physical error bound.
All six fixed-source comparisons satisfy <1% for both measures. This is a
completed pairwise refinement check for the declared batch, not a proof of
uniform or full-model convergence. The 100 response-resolution-limited panels
remain; refinement also reports 138 panels that cannot be split in binary64.
Their weights are retained, not silently dropped or labelled refined.

For the next bounded depth-sensitivity control, subdivision 1 is adequate
under these measured integral/bin-mass criteria. The planned next comparison
is **one** six-source batch at depth 48 versus the saved depth 24, holding the
outer partition, output 81, Al 0.1, survival 64 and 128 crossing-knot budget
fixed. It is not a new orbit/shield matrix. Even a small depth 24-to-48 change
cannot remove the missing-crossing blocker: both runs can omit the same narrow
feature. A complete crossing-aware reference needs a separate cost preflight
of active depth intervals before any larger transport run, not an unbounded
increase of the global crossing budget.

## Reproducibility

`scripts/validate_proton_incident_panels.py` fixes the prior GEO case,
Al 0.1 g/cm², original source factors 1/2/4 in both modes and the same 81-bin
output grid/common comparison window as the preceding probe. It authenticates
the saved source matrix and both legacy reports, checks original source
identity, mode/unit semantics and inherited warnings, and pins code/data
before and after calculation. Output files are created exclusively.

The input matrix is `outputs/validation/stage4_event_grid_final_20261201.json.gz`,
SHA256 `95a5bf73f5e80d440eac8b1cd1a67d05f61ddae11aa6e43aac22d953482f1173`.
Its six source records are retained in each new report. Source refinement is
compared within a fixed panel subdivision; panel refinement must be compared
between reports with otherwise identical inputs. The CLI completion-time
check is not a hard watchdog; the caller must enforce a subprocess timeout.

For example, the first calculation uses:

```powershell
.venv/Scripts/python.exe -u -B scripts/validate_proton_incident_panels.py `
  --source-report outputs/validation/stage4_event_grid_final_20261201.json.gz `
  --source-sha256 95a5bf73f5e80d440eac8b1cd1a67d05f61ddae11aa6e43aac22d953482f1173 `
  --subdivisions 1 --max-responses 8192 --max-seconds 600 `
  --output outputs/validation/proton_incident_panels_s1_replay.json
```

The recorded invocation also used an external `subprocess.run(..., timeout=600,
check=True)` watchdog. For subdivision 2, the budget was declared as 900 s
before launch: its 3628 planned response evaluations versus 1916 at level 1
predict about 582 s from the measured 307.158 s first run, with extra margin.
No failed run was relabelled as a completed result or granted a longer timeout
after a budget failure.

The original six sources use a **common union partition** in each batch.
These source-refinement comparisons therefore change only the source
representation, not the response sampling. They do not by themselves qualify
a separate single-source call whose partition has fewer source knots.

| Completed report under `outputs/validation/` | SHA256 |
| --- | --- |
| `proton_incident_panels_s1_20261201.json` | `b0433f1acd0f6ea9d967586fa645a79b52bf7a07ae21c566956fdaa8480e56bd` |
| `proton_incident_panels_s2_20261201.json` | `c8a02443262d94b3365c982f921c8329f4c647543d0c3629c27007962daf0d62` |

Independent verification script:
`outputs/verify_proton_incident_panels_20261201.py`, SHA256
`5f8ff34c2f20f105d11228ea109634c26c223ae1e4afbb4f092b46a28fd49b65`.
The final paired verification passed in 2.74 s without recomputing transport:
`outputs/validation/proton_incident_panels_s1_s2_verified_20261201.json`, SHA256
`e88ffb074d3269575c03a0551282d38acb0357a32d0a1b450a30689adfc39921`.
It checked the source/refinement metrics and normalized bin-mass differences
as well as the unchanged pins, original sources, exact edges, paired chains,
Decimal balances, inherited warnings and false qualification flags in both
reports. Raw calculation/verification outputs stay local and are not added
to the public repository.

The reaction-only proxy is recorded locally in
`outputs/validation/secondary_cutoff_proxy_20261201.json`, SHA256
`0462da152f931ddf61e59b1bfb9e9cebedd99f5ad32606e689b598da7af4fb38`.
Its replay script is `outputs/secondary_cutoff_proxy_20261201.py`, SHA256
`a5ab5bdf4f4d73f8e9b5cbeccd2102cea825ba83f00da957e758baaaac9011b5`.

## Regression scope

The 43 new operator tests include independently integrated support triangles,
the nonzero entrance strip above 200 MeV, polynomial response integrals,
absence of logarithmic endpoint tails, collinear source refinements, adjacent-
float guard mass, both temporal modes, cache/budget semantics, unknown-domain
accounting, unchanged zero-shield identity and preserved physical warnings.
Six new runner tests check batch ordering, units/geometry, immutable sources,
false qualification flags, changed-input/malformed-output/budget failure and
exclusive report creation. These are portable analytic/contract tests, not
frozen real-spectrum values used as correctness oracles.

All **494 focused regression tests passed in 42.89 s**, including all 49 new
cases, existing secondary/depth/partition-reuse checks, original/output grid
operators, source/report loaders and GCR shielding. JUnit:
`outputs/validation/proton_incident_panels_regression_20261201.xml`, SHA256
`d8b20bfe9fff50a0d66692460110549daf82d142af99dd89ecdafd4e3c90e277`.
Ruff and strict mypy passed on the four new versioned Python files.
The tree collects 7601 tests; the full repository suite was not rerun at this
checkpoint. Existing tracked calculation code and normative data were not
edited; the numerical option lives in a separate new module.
