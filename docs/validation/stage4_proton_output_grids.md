# Separate proton output grids for guarded GCR sources

Follow-up: [independent proton source/output grid probe](stage4_proton_grid_probe.md)
checks the numerical grid sensitivity at fixed GEO/0.1 g/cm² without changing
the operators or promoting their qualification status.

## Scope

This continues the [event-aware source/orbit checkpoint](stage4_event_grid_integration.md).
The annual-lag source guards are genuine point samples of the declared model.
Two adjacent binary64 energies cannot both be centres of strictly separated
output bins. The former positive-shield proton path therefore rejected the
guarded source when it reused every source node as an output-bin centre.

The change separates **source sampling** from **output-bin representation**.
It does not change an OST coefficient, solar timeline, range/stopping table,
MF3/MF6 interpolation law, transport geometry or time/solid-angle convention.
It does not remove source nodes, smooth a jump, renormalize an integral, add
missing data, qualify the secondary-proton model or authorize normative export.

## Explicit interfaces and unchanged defaults

The primary, nonelastic-survival and secondary proton operators accept
`output_energy_centers_mev: tuple[float, ...] | None = None`.
GCR spectrum/product/shielding/pipeline orchestration accepts
`proton_output_energy_centers_mev` with the same type and default.

In `calculate_gcr_pipeline`, an explicit caller grid takes precedence. If it
is absent, **only** an `OstGcrModel(lag_boundary_grid=True)` supplies its declared
base energy grid as the proton output grid. There is no inference from model
labels, saved trace hashes or removal of guard nodes. Other models and the
default OST path retain their previous call route. The event-aware source
itself remains opt-in; its default is not changed here.

An explicit grid must be an immutable tuple of at least two finite positive
real non-boolean centres in strictly increasing order. Its existing logarithmic
edge construction must give finite, strictly ordered edges with each centre
strictly inside its bin. An unrepresentable grid is rejected; no epsilon
perturbation or spectrum-contract relaxation is performed. GCR orchestration
validates the grid before expensive source/orbit work.

At **zero shielding**, a valid explicit output grid does not rebin the source:
primary and survived-primary retain the source arrays and ordinate/bin contract,
secondary retains a zero spectrum on that same source grid, and the total
retains the source numerical identity. Zero-shield metadata is unchanged.
Invalid explicit grids are still rejected at zero shielding.

## Transport and bookkeeping

Primary CSDA output bins use the selected output edges. Each bin's supported
source-energy interval is mapped through the existing range table, integrated
over the **complete original piecewise-linear source**, and divided by the
original output-bin width. Domain intersections and their warnings are retained.
No source interpolation onto the smaller output grid is performed.
The requested output edges still define a finite reporting window. Correct
integration in those bins does not establish missing contributions outside
that window or the convergence of an arbitrary caller-selected output grid.

Nonelastic survival iterates the actual primary output grid. Its source-domain
clamps and source-coverage audit continue to use original source nodes/edges,
not output bins. A smaller output grid cannot hide an unsupported incident
source tail. The representative attenuation path, cross sections and integration
rules are unchanged. Zero MT3 remains an exact numerical primary identity.

Secondary transport separates the incident weights, source domain and source
partitions from the output edges, exit mappings and output array indices:

- The default point-sample operator still uses centre values times derived
  logarithmic source-cell widths. This pre-existing diagnostic quadrature is
  not silently replaced or declared converged by this change.
- Explicit bin-average input retains its original source-bin edges and weights.
- The three adaptive incident-quadrature strategies retain all original source
  nodes in their partitions and interpolation. The source interpolation index
  is bounded by the source length, not by the number of output bins.
- Screening, depth partitions and survival-reuse options keep the same physics,
  budgets and incomplete-result warnings, with output geometry passed separately.

Positive-shield explicit-grid traces record `output_grid_policy`,
`input_source_node_count`, `output_node_count` and `source_grid_remapped=false`.
All primary, survived-primary, secondary and total products share the same
output x/edges/basis/units. The strict component combiner is unchanged.
None/default traces and values are checked against the retained nine-case
pre-change baseline, not just against another call to the modified code.

## Verification scope

Analytic tests use a linear range law and a one-ULP source jump, checking each
mapped primary bin against an independent antiderivative. A deliberately
coarsened source produces a materially different answer. Both PEAK and
CUMULATIVE retain their own units and time metadata without an extra SAS factor.

Secondary tests use a nonzero synthetic kernel and an independently integrated
piecewise-linear source, including a changing upper-energy segment. Source
and output grids are tested in both size orders. This catches accidental
source truncation by output indexing. Tests also cover all adaptive strategies,
screening/reuse, original bin-average input edges, strict validation, zero
shielding, component alignment and unchanged default behaviour.

Neither passing analytic tests nor a successful ordinary pipeline proves
general secondary-spectrum convergence or physical/model qualification.

## Ordinary GEO pipeline: both assessment modes

The frozen implementation completed the formerly failing ordinary GCR pipeline
for GEO 35786/35786 km, inclination 0 degrees, launch 2026, five years, Kp=3,
Al 0.1 g/cm², all 92 source species and the explicit CATIMA-100 HZE bundle.
PEAK and CUMULATIVE were executed independently, not derived from one another
by multiplication/division by mission duration. Each run produces 552 source
and 552 on-orbit products; the user-facing assessment products retain only the
selected mode.

In each mode:

- All 92 external and all 92 on-orbit selected differential spectra reproduce
  the preceding event-grid matrix exactly in x/y, species, units, temporal
  basis, mission duration and point/bin contract.
- All 588 checked native HZE transport-ledger values (84 available ions,
  seven measures per ion) equal the previous matrix at the same shield.
- The seven missing HZE pairs Z=84-89 and 91 remain explicit missing cases,
  not zero-filled transport/LET products.
- The proton source retains 369 original nodes. All four positive-shield
  proton components share 81 base-grid output bins and matching units.
  The total is the exact sum of survived primary and secondary ordinates.
- A separate real-source zero-shield call retains all 369 source nodes and
  exact source ordinates, despite the requested 81-centre output grid.
- All products are finite and satisfy their typed calculation contract;
  normative release is still explicitly refused.

| Local report under `outputs/validation/` | SHA256 |
| --- | --- |
| `proton_output_pipeline_peak_20261201.json` | `c42617f43eeb7c9e941c0c0bae9804256b8a024b7fb100c67491af1b076e9b43` |
| `proton_output_pipeline_cumulative_20261201.json` | `a2d8f8cd076ce49714186c0812e3c0466af647129bd3e061e6e8c4c5e026b523` |

Both reports retain complete proton source/component records and frozen source
hashes. The comparison reference is `stage4_event_grid_final_20261201.json.gz`,
SHA256 `95a5bf73f5e80d440eac8b1cd1a67d05f61ddae11aa6e43aac22d953482f1173`.
The stopping bundle is unchanged, SHA256
`a4878a0e9f34b289c0673e75dd0b6e1e09e344393f0ffb7a91b039f1e361f283`.

The nine pre-change default proton results also reproduce exactly, including
all metadata, trace parameters, units and flags. Baseline:
`proton_grid_default_baseline_20261201.json`, SHA256
`11cca30d5ae97311ad536a279c268128bc73faf467f8559c020bcaf2a7d7efe5`.
This covers primary/survival/secondary at zero and positive shield and the
three adaptive-secondary strategies. No default parameter or table changed.

## Real GEO proton replay at all six shielding depths

Both authenticated on-orbit proton snapshots were also replayed through the
ordinary proton transport path at 0, 0.01, 0.1, 1, 3 and 10 g/cm². All 12
cases completed in 407.9 seconds. This is a fixed-grid consistency check,
not an output/source-grid convergence study or a full-orbit acceptance matrix.

- The 369-node source was restored with all typed metadata and verified by
  complete round-trip equality against each saved source record.
- Each positive-shield case produced all four components on the same 81-node
  output grid with strictly ordered bin edges, finite nonnegative ordinates,
  unchanged mode/time units and propagated incomplete-result reasons.
- Survived primary did not exceed primary in any bin; total equalled the
  exact ordinate sum of survived primary and secondary in every case.
- Both 0.1 g/cm² cases reproduced the complete previously saved component
  dictionaries exactly. Both zero-shield cases reproduced the default route
  exactly, including all metadata, and retained 369 source nodes.
- Code, data and reference hashes were unchanged before/after execution and
  were independently rechecked against the current files. No case authorized
  normative export; all remained `INCOMPLETE`.

Report: `outputs/validation/proton_six_shield_replay_20261201.json`, SHA256
`bdd217644349df32e8091510d811dcb41eab6b0fc84516d89367ac0a6bbc291b`.
The report includes the complete component records, checks, input pins and
explicitly false physical-accuracy, convergence and release claims.

## Independent change-scope review

Two cross-reviews checked the primary/survival/orchestration and secondary
changes independently of their implementation owners. They found no blocking
source/output-index, weighting, unit, zero-identity or routing defects.

A separate AST comparison against pre-change commit
`ec300557e7dff35852329dd2e985e05d380958fe` found 146 existing functions/methods
unchanged in the six modified implementation files. Every changed or added
function was restricted to the declared grid validation, grid routing, output
construction, provenance or original-source interpolation indexing. The
range/stopping, MF3/MF6, optical-depth, survival and reaction-response helpers
remain in the unchanged set. The data worktree exactly matched the baseline.
This is a bounded code-change audit, not independent physical qualification.

Record: `outputs/validation/proton_output_formula_scope_20261201.json`, SHA256
`194c404682246b5e8656ac30e7e2b92f83dd1e4ca72b66238ae4183340a99734`.

## Regression record, 2026-12-01

The full repository run collected 7440 cases and completed in 1319.74 seconds:
7436 passed and four failed. All four failures were in the diagnostic screening
benchmark: it called `_prepare_incident_output_partition` without the new
required `output_centers` argument. A workspace-wide caller search also found
two equivalent calls in the active-cell preflight script.

All three script calls now explicitly pass their previous output grid,
`source.x`. No production-source or numerical-operator change was needed.
The existing four benchmark regressions now assert source/output-grid forwarding;
two new preflight cases cover both screening options and forbid response
evaluation during a work forecast.

After those final script/test edits, the three affected runner modules and
the three new output-grid test modules passed together: **188 passed in
2.96 seconds**. The final tree collects 7442 cases. Independent JUnit case-ID
comparison confirms that all four initial failures passed in this final slice
and that the union contains 7442 distinct passing cases, including both new
tests. This is **combined regression evidence**, not a claim of a single final
7442-case green run. The six production-source files remained frozen throughout
the full run, final slice and real-source calculations.

| JUnit under `outputs/` | SHA256 |
| --- | --- |
| `pytest_proton_output_grid_full_20261201.xml` | `f8ba31527607708b420ac12aecdc07e9ef3a6fcba3dcb1533ae7412d22f96b19` |
| `pytest_proton_output_grid_final_targeted_20261201.xml` | `35dcad84a484154b8fe678c5ad78e64e7cf4fbd12512546191070e0a1e807483` |

Ruff passed on all 13 changed/new Python files. Strict mypy passed on the six
production files, two modified scripts and three new test modules (11 files).
A broader strict check of the existing runner-test modules still reports
typing issues in their helper/fixture structure; those files are not included
in the mypy-clean claim. No repository-wide mypy-clean claim is made.
`git -c core.whitespace=cr-at-eol diff --check` passed.

## Remaining Stage-4 work

This checkpoint removes the guarded-source/output-bin incompatibility. It does
not promote the event-aware source or the alternate HZE stopping runtime to a
default, close Stage 4, or establish that 81 output bins are sufficient.

The next numerical task is a bounded proton convergence check that varies the
incident/source and output grids independently, preserving the original source
guards, energy domain, physical inputs and the same outer output-bin edges
(reporting window). Merely retaining the endpoint centres while inserting
interior centres can move the derived outer edges and is not a fixed-domain
comparison. Primary, survived-primary and
secondary integrals must be assessed separately; agreement of a total dominated
by primary protons cannot qualify a poorly resolved secondary contribution.
Any response/depth budget limit remains an explicit incomplete result.

Actual current results still report finite source/range coverage, TENDL energy
support, secondary angle/frame and higher-generation-model limitations,
unqualified incident/depth quadrature, and orbit/shadow-history assumptions.
The seven missing HZE pairs and other profile/data qualification restrictions
are not solved by this change. Wider LEO/GEO/HEO acceptance and independent
model/source checks remain separate requirements; dose and SEE work has not
started as part of this checkpoint.
