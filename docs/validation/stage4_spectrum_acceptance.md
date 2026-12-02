# Stage 4 spectrum acceptance harness

Latest implementation/validation follow-up (2026-12-02):
[three-orbit GCR secondary proton control](secondary_three_orbit_replay.md)
covers LEO/GEO/HEO, both modes and source grid factors 1/2/4 at 0.1 g/cm²
Al. All six 2-to-4 source refinements pass the integral criterion for the
represented secondary component; the high-energy contribution outside nuclear
data support remains unknown.

Previous implementation/validation follow-up (2026-12-02):
[full-source bin-local depth control](secondary_full_source_bin_depth.md)
completes 1916 shared responses and all six saved GEO GCR spectra at 0.1 g/cm2.
All six crossing-effect integral/L1 comparisons and source-grid 2-to-4 integral
comparisons are below 1%; source records, units and model warnings are preserved.
This is numerical evidence for that fixed case, not full depth/output refinement,
the complete orbit/shield matrix or normative release.

Previous implementation/validation follow-up (2026-12-02):
[original-bin depth scheduling](secondary_bin_local_depth.md) retains each
bin's full reachable crossings without applying every other bin's events to it.
The authenticated five-energy pilot passes all 15 local comparisons, with
roughly 9.9 times less observed response time. This opt-in schedule does not
change source nodes or physical operators; full-source convergence and model
qualification remain separate open gates.

Previous implementation/validation follow-up (2026-12-02):
[secondary depth probe](secondary_depth_probe.md) compares 24/48 base depth
steps with identical six-source inputs and separately inventories crossing
geometry. Its five-energy crossing pilot completed across two bounded runs.
Small base-depth/local-response differences do not clear full-source,
omitted-crossing or physical-model restrictions.

Previous implementation/validation follow-up (2026-12-01):
[original-source secondary panels](secondary_original_source_panels.md) address
the incident-cell boundary weighting with an explicit piecewise-linear-source
integral. This is an opt-in numerical operator, not a production/default switch
or closure of depth, physical-model or normative-release restrictions.

Previous implementation/validation follow-up (2026-12-01):
[independent proton grid probe](stage4_proton_grid_probe.md) separates true
source refinement from output-bin refinement in a fixed GEO case. Numerical
pairwise agreement does not close secondary quadrature or physical qualification.

Previous implementation/validation follow-up (2026-12-01):
[separate proton output grids](stage4_proton_output_grids.md) preserve guarded
source samples while allowing ordinary positive-shield GCR pipeline runs.
Default settings and physical/release qualification gates are unchanged.

Previous implementation/validation follow-up (2026-12-01):
[event-aware GCR source grids](stage4_event_grid_integration.md) retain the
declared annual-lag source discontinuities in the real orbit calculation.
Default settings and physical/release qualification gates remain distinct.

Previous checkpoint (2026-12-01): the [native HZE matrix and true source-grid
protocol](stage4_native_matrix_source_grid.md) uses the explicit CATIMA runtime
and canonical Kp=3 inputs. It separates source-energy refinement from stopping
and orbit-grid refinement; historical acceptance records below are not silently
relabelled as results of this updated calculation.

The automated harness fixes the six required input cases: LEO, GEO and HEO,
each in `PEAK` and `CUMULATIVE` mode, with launch year 2026, five mission years,
SEP exceedance probability 0.1 and aluminium depths 0.01, 0.1, 1, 3 and
10 g/cm2.

The executable in-repository acceptance case is deliberately a contract case,
not a fabricated numerical gold baseline. It verifies product availability,
time and unit semantics, shielding metadata, explicit incomplete transport,
and source/transport grid convergence. Its ERB orbit sample count is reduced so
the normal test suite remains bounded.

Zero-shield identity remains a separate low-level invariant and is already
covered for SEP protons and HZE, GCR protons and HZE, and ERB protons and
electrons. Zero is not added to `ShieldingConfig`, whose public input contract
requires positive physical shield depths.

## Independent comparison and unresolved evidence

COSRAD is an independent implementation for cross-checking, not an
unquestioned numerical or physical truth standard (explicit user clarification,
2026-10-30). Agreement alone cannot authorize coefficient changes, remove
`INCOMPLETE`, establish data provenance or close a normative-release gate.
Disagreement alone does not prove a RADAR defect either. Match the physical
quantity, units, scenario, solar history, component and model assumptions first;
then resolve discrepancies against primary sources and independent checks.
Separate formula/data verification, numerical convergence and cross-code
comparison in every acceptance report. Any retained COSRAD arrays are labelled
comparison fixtures, not correctness oracles.

- COSRAD numerical results for the six cases have not yet been captured with a
  documented COSRAD version, settings and export precision.
- The helium NEK value `b_c` remains unresolved. A dedicated COSRAD comparison
  is one planned source of evidence, not sufficient authority to change it;
  primary-source review and a recorded resolution are also required.
- Missing or unverified HZE transport and LET rows remain explicit release
  blockers; the harness must not replace them with interpolation or invented
  expected values.
- ERB orbital-sampling convergence requires a dedicated long-running validation
  run. The OST energy nodes themselves are normative table nodes and are not
  synthetically doubled.

No LEO/GEO/HEO arrays or tolerances may be frozen as correctness gold values
merely because they were generated by COSRAD. Before recording a discrepancy,
declare the comparison scope, export precision and any unresolved differences
in physical models and solar/time conventions.

The separate long-running runner and its deterministic JSON schema are
documented in `docs/validation/stage4_reference_runner.md`. The runner uses the
same canonical scenario/configuration definitions as this bounded acceptance
harness, so the test matrix and manual validation command cannot silently
diverge.

The source-domain decisions and the independent endpoint/density/transport
checks are recorded in `docs/validation/sep_energy_domain.md` and
`docs/validation/gcr_energy_domain.md`.

The 2026-10-02 visual and independent mathematical audit of OST Appendix E is
recorded in `docs/validation/ost_appendix_e_formula_audit.md`. It documents the
E.3 full-duration denominator fix, the E.6/E.12 printed inconsistencies and
the explicit correction policy. It also keeps the current RAAN-ensemble versus
time-trajectory assumption as a separate release blocker; numerical density
agreement cannot close that methodological question by itself.

The same-day Appendix V audit is recorded in
`docs/validation/ost_appendix_v_formula_audit.md`. It maps V.1-V.14 to the
source implementation and explicitly keeps the AKL normalization, energy/time
conventions and nonpositive-gamma suppression unresolved. Those reasons attach
only to AKL contributors and their totals; the numerical spectra and the
pending NEK helium coefficient are unchanged.

## Verification record, 2026-10-02

The initial complete run took 3898.78 s: 1322 tests passed and six failed.
The failures were stale component-status/version/protocol-label expectations
and a mocked SEP loader test which did not isolate its cached records. The
expectations and cache setup/cleanup were corrected without weakening the
physical completeness or convergence requirements.

The repeat run passed 1336 tests in 746.67 s, excluding seven expensive
GCR/SEP domain and density checks. All seven passed in the complete run;
their numerical source and transport operators were not changed afterwards.
The late all-month GCR status/reference merge changed no numerical values and
was checked separately: 125 source/product/model/pipeline/loader tests and
35 Stage-4 release/peak-chain tests passed. The latest tree collects 1352
tests. This is combined regression evidence, not a claim of a single final
1352-test green run. Ruff, mypy (132 source files) and diff whitespace checks
also passed.

Both 40-comparison representative SEP/GCR protected-density matrices satisfy
the strict <1% integral criterion. This does not close isolated secondary
proton quadrature, the quarantined LET data, ion/table coverage, ERB trajectory
and sampling assumptions, AKL conventions, or the pending COSRAD comparisons.

The subsequent L/B-coordinate audit is recorded in
`ost_appendix_d_magnetic_coordinates_audit.md`. OST source version v3 adds the
missing L>5.5 shifted-dipole branch, corrects polar IGRF synthesis and requires
an actually located magnetic minimum. Region preclassification remains an
explicit implementation convention with a separate release blocker. Earlier
ERB grid-ladder numbers are historical, not validation of the changed model.

The same continuation added opt-in secondary-proton incident-energy quadrature.
Its independent review found a missed narrow response and an unresolved
depth/output-crossing integration error. The false-zero convergence claim was
removed, a bounded uncertainty path was added, and both default and opt-in
secondary operators retain the new depth-accuracy blocker. The narrow real
TENDL example is not a replacement for full GCR convergence. See the final
sections of `stage4_data_provenance.md` for evidence and regression results.

The subsequent bounded depth/coupled-incident partition correction is recorded
in `secondary_quadrature_crossings.md`. It resolves the analytic missed-window
case, while preserving explicit work-budget, depth-convergence and physical
model blockers for larger calculations. That checkpoint collected 1613 tests;
only the documented focused suites were rerun.

The subsequent opt-in per-output-bin quadrature preserves original bin
boundaries, uses a shared response budget and retains the global-union
reference. Independent analytic/nonlinear tests and a qualified thin-shield
full-TENDL comparison are recorded in `secondary_quadrature_crossings.md`.
Production pipelines and normative-release restrictions are unchanged.
That checkpoint collected 1677 tests: 190 secondary/magnetic-runner tests and
273 source-chain, release-gate and magnetic-coordinate regression tests passed
in the final scoped runs. This is not a complete-repository run or closure of
the required six-case orbital/thickness convergence matrix.

The next active-primary-cell partition strategy and its checks are documented
in `secondary_active_cells.md`. A narrow actual-TENDL source was evaluated at
0.01 g/cm2 and depth refinement 1 -> 2; it is not a full GCR spectrum. The real
GEO GCR proton preflight spans 81/161 source grids and all five thicknesses,
but intentionally performs no response integration: its complete-coarse work
forecast exceeds the default budget for every case. Neither result closes
the required full-source convergence gate or the existing physical blockers.
On final code, 253 scoped numerical/runner tests and 273 separate integration
tests passed; 1740 tests are collected, not all rerun in one full suite.

The 2026-10-29 continuation adds explicit opt-in pre-quadrature classification
to the active-cell diagnostic operator. Whole-interval zero proofs avoid
unnecessary work; wholly unsupported contributions are separately accounted
for as unknown. Partially supported paths remain evaluable. Tests also retain
warnings when no response is called and distinguish retained-domain numerical
errors from an unavailable full-result error. See `secondary_active_cells.md`
for the inequalities, independent tests and subsequent cost comparison.
This does not enable normative export, change production defaults or close
the required full-source/depth convergence gate.

On 2026-10-30, exact binary bracketing and optional mapping-local reuse of
birth-survival boundaries were verified against retained arithmetic and
quadrature. Real narrow-source comparisons are bitwise identical; a depth
2/4/8 ladder differs by at most one float step. Bounded actual full-GCR runs
retain unknown errors and unresolved intervals, so the full-source gate is
still open. After a documented historical AE8/AP8 fixture correction, a final
complete repository run passed all 1917 tests without skips. The evidence,
hashes and limitations are in `secondary_active_cells.md`; passing tests do
not authorize normative export or remove any physical/data blocker.

The 2026-10-31 HZE continuation adds a separate diagnostic conservative primary
transport/electronic-LET adapter on the full mass-parameter candidate. All 84
positive GCR and 24 positive SEP HZE entries were checked in both modes behind
six shields, including zero: 1296 cases on each of the 100/200-per-decade
stopping-table grids. The largest selected integral change is 0.4521201129%,
and all zero-shield energy identities pass. These are fixed external source
states, not the required orbital acceptance matrix, and only table output
density is refined. Detailed contracts, source settings, support ledgers,
independent witnesses and SHA256 reports are in the final candidate-transport
section of `stage4_data_provenance.md`. Production data/defaults and all release
blockers are unchanged; this result must not be used to mark Stage 4 complete.

The following independent He/Al,Si physical-data check is documented in the
ASTAR section of `stage4_data_provenance.md`. It compares 101 source-table
energies per material with exact native CATIMA evaluation as well as the
100/200-node candidate interpolation. Electronic-stopping interpolation differs
from native evaluation by less than 0.05%, but native-vs-ASTAR differences reach
-6.317593% in Al and +8.632568% in Si at low energy. This separates numerical
resolution from inter-model agreement; the existing 1% numerical criterion is
not a physical acceptance tolerance. Absolute range origins, all other ions,
energy-domain qualification and the complete orbital matrix remain open.
Neither source is treated as an error-free oracle, and no production defaults,
tables or release restrictions are changed.

The subsequent He spectral-impact check evaluates 144 fixed-source cases on
the common 0.01..250-MeV/n support, separating Al-range and Si-electronic-LET
changes at identical nodes. It preserves unsupported source contributions:
88.375% of the selected GCR He integral is above this support, versus less than
0.007% for the selected SEP cases. Small changes of a total integral do not
imply small changes of high-LET tails. The 101-node sparse-table witness also
does not establish a uniform 1% interpolation bound. Independent forward
quadrature and localized narrow-tail checks reproduce selected supported
integrals; all details, denominators and hashes are in the final helium-impact
section of `stage4_data_provenance.md`. No production table is replaced and
the six-case orbital acceptance matrix remains open.

The subsequent [experimental heavy-ion comparison](iaea_heavy_ion_stopping.md)
checks 2612 selected IAEA Al/Si records and seven measured RADEF Si checkpoints
without refitting or changing production tables. Exact-energy native controls
are separate from table interpolation, range and spectrum validation. Large
low-energy residuals and source correction notices remain unresolved, and
selected observations stop at 985 MeV/u in Al and 90.63 MeV/u in Si. This adds
physical-data evidence but does not qualify the complete HZE candidate or
remove any Stage-4 acceptance restriction.
