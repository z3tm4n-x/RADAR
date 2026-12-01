# U/Si threshold discrepancy: bounded model decision (2026-12-01)

Follow-up: the [bounded charge and original-ATIMA comparison](si_charge_atima_comparison.md)
is now recorded separately. It does not change this retained calculation.

## Decision

The large U/Si threshold contrast is **not explained by CATIMA table
interpolation** in the tested interval. Do not spend another full-roster source
grid campaign trying to remove this particular contrast. Keep it as a physical
model-choice question, separate from Al transport and the upper SRIM boundary.

Continue assessing the relativistic LS-based stopping model as the candidate
for this energy band. This is a direction for the remaining qualification,
**not** selection of a production table, approval of a mixed SRIM/CATIMA model,
or a statement that SRIM is erroneous. The LS-disabled counterfactual is not a
replacement model and must not be used to force agreement.

The normative OST profile remains `INCOMPLETE`; no production model, source
grid, material constant, release flag or bundled table is changed here.

## Fixed question and operator

The previous [paired experiment](paired_impact_results_20261109.md) identified
a descending electronic-LET threshold at 17.5 MeV cm2/mg for U, literal source
mass A=238, in elemental Si. On its common energy grid the SRIM crossing was
550.9931245225 MeV/A and the CATIMA crossing was 854.4902756351 MeV/A.
For the retained external cumulative GCR U spectrum (2026 start, five years),
the difference between those boundaries contributes 9.6488833239/cm2, out of
67.1115821400/cm2 incoming U. It is not a percentage of all GCR particles.

`scripts/probe_si_threshold_controls.py` authenticates the earlier paired
controls, including their raw SRIM provenance, and the unchanged original
81-point `POINT_SAMPLE` mission-fluence input. It evaluates the pinned native
CATIMA at the existing Si nodes around 400--1000 MeV/A, three interior points
per intersected cell, seven fixed energies, and both old descending roots.
It also samples the CATIMA crossing bracket at 33 positions and then bisects
that local native crossing. All stopping powers refer to the whole ion; the
conversion to electronic LET is division by 1000, with no extra A, solid-angle
or mission-time factor.

Native electronic stopping excludes the independently replayed nuclear term.
The radiative difference is required to be exactly zero throughout this probe.
All input files, implementation files, material/configuration metadata and
production hashes are checked before and after the calculation. Outputs are
exclusive, not overwritten. There is no new SRIM run or fit.

## Numerical result and scope

| Quantity | Result |
|---|---:|
| Retained SRIM linear descending crossing, MeV/A | 550.9931245225 |
| Retained CATIMA linear descending crossing, MeV/A | 854.4902756351 |
| Native CATIMA local descending crossing, MeV/A | 852.7651227681 |
| Change in the boundary contribution, particles/cm2 over five years | -0.0458996133 |
| Change as percentage points of incoming U fluence | -0.06839298 |
| Remaining SRIM-linear versus CATIMA-native boundary contribution, particles/cm2 | 9.6029837106 |
| Remaining contribution as percentage points of incoming U fluence | 14.3089813 |

Replacing this CATIMA interpolated boundary by native evaluation removes only
about 0.476% of the original inter-model contrast. The largest sampled
linear/native stopping difference is approximately 0.091%, not a uniform
interpolation-error bound. The original source has not been regridded here.

The bisection energy tolerance is 1e-8 MeV/A with at most 64 iterations.
Finite descending samples and a sign-preserving bracket do not prove global
monotonicity or the topology of every native LET preimage. Consequently this
report is a **local boundary-contribution audit**, not a new complete native
LET spectrum or its global physical-accuracy assessment. The unmeasured error
of interpolation within the SRIM table is not bounded by the CATIMA test.

## Which model term matters?

The pinned configuration explicitly uses Pierce--Blann effective charge
(`z_effective=1`) and all default corrections (`corrections=0`). It is not
silently relabelled as the improved-charge ATIMA 1.4 configuration.

In the pinned CATIMA `src/catima.cpp`, T>=30 MeV/u selects the relativistic
`bethek_dedx_e` branch. In `src/calculations.cpp` the LS term is additive in the
stopping number, multiplied by the same effective-charge-dependent prefactor
as the other terms. Setting only `no_lindhard=2` removes that term. All other
configuration and material inputs remain identical. Pair production and
bremsstrahlung enter only at T>50000 MeV/u, far outside this experiment.

The following values are electronic LET in MeV cm2/mg. SRIM is interpolated
on the retained grid; both CATIMA columns are native evaluations.

| Energy, MeV/A | SRIM | CATIMA, unchanged | CATIMA, LS disabled (counterfactual) |
|---|---:|---:|---:|
| 400 | 19.8420 | 21.8416 | 20.3901 |
| 600 | 17.0036 | 19.0876 | 17.3608 |
| 800 | 15.6668 | 17.7354 | 15.9169 |
| 1000 | 14.9340 | 17.0014 | 15.1446 |

Across the nine fixed probe energies, the removed LS contribution is about
73--90% of the difference between native CATIMA and interpolated SRIM. The
residual after removal is still about 1.41--2.76% of SRIM. This is a numerical
attribution within CATIMA, **not proof that SRModule2013 omits LS**, and not a
physical reason to disable it. The source of the remaining model difference
has not been assigned to a particular SRIM formula.

## Primary-source boundary

The [official GSI description](https://web-docs.gsi.de/~weick/atima/) states
that ATIMA uses the Lindhard--Sorensen theory above 30 MeV/u, with additional
corrections, and notes substantial differences from the Bethe formula for
high-Z ions. This supports investigating that model class in this band, not
unconditionally approving the pinned CATIMA implementation or its charge law.

The publisher's record for J. Lindhard and A. H. Sorensen,
["Relativistic theory of stopping for heavy ions", Physical Review A 53,
2443--2456 (1996)](https://doi.org/10.1103/PhysRevA.53.2443), identifies a theory
of electronic stopping beyond first-order perturbation. Metadata and abstract
were consulted; full-text access is not claimed.

The [SRIM high-energy page](https://srim.org/SRIM/SRIMPICS/HESTOPPING.htm)
describes corrections but identifies its linked 1999 derivation as applying
to H, He and Li. It is insufficient evidence about the exact implemented
U stopping formula in the user's SRModule2013 binary. No missing-SRIM-term
claim is inferred from that page or from similarity to the counterfactual.

The previously selected experimental IAEA comparison contains no U/Si rows.
Its 40 U/Al rows span 0.478--11.2 MeV/u. Its highest Si energy, for any ion,
is 90.63 MeV/u (O16), below this probe. These are limits of our retained
selection, not proof that no other experiments exist. The earlier comparison
is SHA256 `4ea2168385dde6c28034a37b2aea4cb8c84d3f1883a151319dfb2e8c36683dea`;
its selection and caveats are in [the IAEA audit](iaea_heavy_ion_stopping.md).

## Remaining bounded work

1. Assess the chosen relativistic candidate's effective-charge convention and
   agreement with the original ATIMA implementation in this specific band;
   distinguish shared theory from independent experimental evidence.
2. Decide the **Al** path-range model and the energy-domain policy separately.
   Do not infer either from this zero-shield **Si** result.
3. Then integrate the declared model/table policy into the diagnostic full ion
   roster and orbit matrix before changing the production resource passports.

Requiring an experiment for every ion, reopening every historical stopping
paper, or making SRIM and CATIMA coincide is not an added acceptance criterion.

## Reproducibility and verification

Final and separate repeat runs each contain 116 native sample energies and
nine fixed LS-disabled controls. Their bytes match:

| Local artifact | SHA256 |
|---|---|
| `outputs/si_threshold_controls_final_20261201.json` and `si_threshold_controls_final_repeat_20261201.json` | `ba49d197a79606c59bdf480129e2c5bcf98d72db7c8301d2f0afb35e78fce040` |
| `scripts/probe_si_threshold_controls.py` | `635ef41b2e77f763a3a4849399d2e710304cc6fbd6cb96d5128fc13bc327dbec` |
| `tests/test_si_threshold_controls.py` | `c05097767f8e7cf656fd8dbc1d8140ad970f001b826214bcd6544dc0a9fad8c8` |
| `outputs/pytest_si_threshold_20261201.xml` | `97852ec312094c6ffc104c0bf0ee25b219a89e0a3e61da283510dc0fce19fe9e` |

The earlier `si_threshold_controls_exploratory_20261201.json` predates the
final implementation snapshot and is not the final evidence artifact.

With the previously retained inputs and native package installed in the
documented isolated research runtime, run the new script with that CPython
3.12 executable and `-B`, passing `--output` with a **new** filename. It does
not download or install packages. The two prerequisite report hashes are
explicitly pinned in the script. Source archives, runtime and full diagnostic
outputs remain local, excluded from Git.

Independent review did not import the new probe. It reparsed all 147 common
U/Si SRIM rows from the pinned native ZIP, replayed 116 samples and nine
counterfactuals, and integrated the original source directly. Its separate
root 852.7651227656 lies inside the retained final bracket
[852.765122765065, 852.765122771179] MeV/A. The contribution across that bracket
is about 1.63e-10/cm2. The LS difference was also recovered from the pinned
LS table, mass correction and prefactor to relative agreement below 2.3e-15.
This verifies arithmetic, not physical accuracy.

The new test module contains **56 portable tests**. A final combined run of
it and the paired-control, paired-operator, paired-runner, source-refinement,
high-energy-anchor, GSI-parser, anchored-range and range-consistency-runner
modules passed **492 tests**, with no skips, failures or errors (4.44 s).
Ruff and strict mypy passed the two new Python files. This is a targeted
regression, not a new complete-repository test run.

The strict OST audit was rerun: **15 resources, five findings,
`release_ready=false`**, with the same four affected stopping resources.

## Review method

Primary-source identity and access scope were checked using the
`citation-management` procedural skill. Its software-method reference is
T. Kassis, V. Agarwal, Y. He, D. Patel and A. M. Brueckner (2026),
[Scientific Agent Skills: A Library of Procedural Knowledge for Research
Agents](https://doi.org/10.48550/arXiv.2609.00065). This is an attribution of the
review workflow, not evidence for the stopping physics. The current arXiv
record was checked on 2026-12-01.
