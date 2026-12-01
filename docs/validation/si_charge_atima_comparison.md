# U/Si charge choice and original ATIMA comparison (2026-12-01)

## Decision

The bounded charge/cross-implementation check at 400--1000 MeV/source A is
complete. Retain the current Pierce--Blann configuration as the **diagnostic
baseline**, not a newly qualified production model. Do not select a charge
law by fitting SRIM or GSI outputs. The next work item is the separate Al
path-range and energy-domain decision, not another attempt to eliminate this
U/Si discrepancy by changing charge or refining the same source grid.

The [previous threshold audit](si_threshold_model_decision.md) found that
native CATIMA interpolation accounts for only about 0.476% of the original
SRIM/CATIMA boundary-contribution contrast. Here, making U completely stripped
in CATIMA moves the descending LET threshold **away** from the SRIM crossing.
The existing CATIMA baseline also agrees closely with the original GSI ATIMA
implementation in this specific energy band. These findings do not establish
experimental accuracy, equality of physical operators, or full energy/ion
coverage. All normative and production-replacement gates remain false.

## An unavailable charge option must not be evaluated

The authenticated wheel's `include/catima/build_config.h` declares
`/* #undef GLOBAL */`. In the pinned `src/calculations.cpp`, the implementation
of `z_eff_atima14` is inside `#ifdef GLOBAL`; the alternative executes
`assert(false)`. If assertions are disabled, the initialized zero charge can
be returned. An enum named `atima14` in the Python interface is therefore not
evidence that the packaged implementation is usable.

The new probe checks this packaged build/source evidence **before any native
calculation** and never invokes enum 7. It records unavailable status and
zero native calls, not a zero-stopping ATIMA14 curve or a silent substitute.
The binary's literal info string `CATIMA version = 1.7` is preserved, alongside
the wheel/package/source identities; it does not expose a GLOBAL feature flag.
No package was installed, recompiled, replaced or relabelled.

This is a precaution for the alternative diagnostic configuration, **not an
identified defect in RADAR's currently used Pierce--Blann calculation or OST**.

## Fixed native experiment

`scripts/probe_si_charge_controls.py` consumes the authenticated prior U/Si
threshold report and its unchanged original cumulative GCR U source. The nine
fixed energies are 400, 500, 600, 700, 800, 900, 1000 MeV/A plus the two former
linear descending crossings. A=238, Z=92 and elemental Si are unchanged.

The two configurations differ only in effective charge:

- `pierce_blann`: `z_effective=1`, all normal correction bits zero;
- `bare`: `z_effective=0`, fixed projectile Q=92, otherwise identical.

Both use Si mass 28.0855 u, density 2.33 g/cm3 and the internal 173-eV
ionization potential without an override. Full, nonradiative, electronic,
nuclear and radiative components remain separate. Radiative stopping is
exactly zero in this band; nuclear stopping is unchanged by charge choice.
Electronic stopping is expressed for the whole ion, in MeV cm2/g; dividing
by 1000 yields MeV cm2/mg. There is no extra projectile-A or time multiplier.

Changing charge changes both the quadratic prefactor and the Barkas term in
the pinned electronic-stopping formula. The counterfactual is **not** computed
by simply scaling total stopping by a charge-squared ratio.

Across the seven regular anchors, bare electronic stopping is 0.74685--2.11848%
above the baseline. This is sensitivity to one declared prescription, not an
uncertainty interval, a proof of a physical upper bound or a recommended model.

| Descending electronic LET >=17.5 MeV cm2/mg | Crossing, MeV/A |
|---|---:|
| Retained SRIM linear baseline, from the previous audit | 550.9931245225 |
| Native CATIMA, Pierce--Blann | 852.7651227681 |
| Native CATIMA, bare Q=92 counterfactual | 889.8880595472 |

On the unchanged 81-point external U cumulative spectrum, the interval between
the two native crossings contributes 0.9686815614/cm2 over five years, or
1.443389547 percentage points of incoming **U** fluence. The result is a local
descending-boundary contribution, not a full native LET spectrum, all-GCR
effect or SEE prediction. Finite descending checks and bounded bisection do
not establish global monotonicity of either curve.

## Seven original-GSI queries

`scripts/gsi_si_charge_comparison.py` fixes exactly seven original-GSI requests
at 400--1000 MeV/u in 100-MeV/u steps, plus four official source/interface
pages. The plan is generated before retrieval. Requests use `zp=92`,
`massp=238`, `Zt=14`, natural target `at=0`, and 1 mg/cm2 thickness. Only these
public physics inputs are sent; no local spectra, source files or documents
are uploaded.

The original [GSI ATIMA interface](https://web-docs.gsi.de/~weick/atima/atima14.html)
is labelled **V1.41**, while each returned calculation says **Atima 1.4**.
Both labels are retained. The [GSI description](https://web-docs.gsi.de/~weick/atima/)
identifies this interface as interpolating original FORTRAN tables, distinct
from the extended CAtima route. GSI authors: Hans Geissel, Christoph
Scheidenberger, Peter Malzacher, Jorg Kunzendorf and Helmut Weick; CATIMA by
Andrej Prochazka. Shared LS theory remains relevant to interpreting agreement.

Every response echoes the requested projectile, energy and thickness. Returned
natural Si mass is 28.085501 u, ionization potential 173 eV, one component.
Printed generic stopping and entrance charge are retained without assigning
the stopping to an electronic, nuclear or radiative component.

| Energy, MeV/u | GSI generic stopping, MeV cm2/mg | CATIMA electronic / GSI - 1, % | CATIMA nonradiative total / GSI - 1, % |
|---|---:|---:|---:|
| 400 | 21.845726 | -0.018852 | +0.001705 |
| 500 | 20.189356 | +0.013510 | +0.031669 |
| 600 | 19.086775 | +0.004357 | +0.020626 |
| 700 | 18.313025 | -0.033679 | -0.018947 |
| 800 | 17.747826 | -0.070118 | -0.056662 |
| 900 | 17.335579 | -0.094035 | -0.081666 |
| 1000 | 17.021774 | -0.119744 | -0.108304 |

These are descriptive ratios, not accuracy tolerances. CATIMA's baseline
charge minus printed GSI entrance charge spans approximately -0.047150 to
+0.017351 charge units. No GSI charge exceeds Z in these seven responses.
Similar charges do not prove identical charge algorithms; a printed mean
charge is not silently treated as an independently measured effective charge.

The six-decimal generic stopping has half-print resolution 0.0000005 MeV
cm2/mg. Both ratio endpoints are retained. An independent units check uses
`(E_in-E_out)*A/thickness` and propagates the printed exit-energy resolution.
All seven mean/entrance-stopping intervals intersect the declared
[0.999,1.001] convention check. That 0.1% check is for units and a thin-foil
finite difference, not model accuracy or an assertion of derivative equality.

## What this closes and what it does not

Closed in this bounded check:

- no unsupported local `atima14` call was mistaken for a second valid model;
- baseline charge is reproduced and compared with original-GSI output;
- a fully stripped counterfactual does not explain the much lower SRIM
  descending crossing;
- original ATIMA gives a close independent-code-path result in the controlling
  U/Si energy band, not merely above the SRIM endpoint.

Still separate: physical qualification of the selected model and domain,
Al path-range treatment, low residual energy and high incident energy, the
other ions, orbit propagation and the complete Stage-4 acceptance matrix.
This check neither reconstructs original ATIMA's component decomposition nor
proves that one SRIM correction is missing. No production table is replaced.

## Evidence handling

Source pages and seven CGI responses are retained with URL, UTC time, raw
Base64 bytes, encoding and SHA256. Each CGI request was submitted once during
this retained acquisition. The PowerShell helper uses
Windows TLS with no certificate bypass or redirect and exclusive cache writes.
Its 128-KiB size check is **after** download, not a network transfer cap.
Offline Python validates the fixed plan, raw hashes, request/response identity,
finite-foil units, model labels and every comparison. Replaying a cache is not
a second independent remote calculation.

The native feature probe, raw acquisition and offline comparison retain code
and production-data snapshots. Local archives, the native runtime and outputs
are excluded from Git. The public code, tests and this protocol are published
only to the approved Stage-4 feature branch.

## Reproducibility and independent review

| Artifact in `outputs/` | SHA256 |
|---|---|
| `si_charge_controls_final_20261201.json` and `si_charge_controls_final_repeat_20261201.json` | `bbd54b734e57b142a52f6b4210446e69b3391a386f7b2731d5e47fdf6018dcc1` |
| `gsi_si_charge_plan_20261201.json` | `7e44344f403b4bb53e700026e87f96bbc8eef768acde5886ace5eb37ab08801f` |
| `gsi_si_charge_raw_final_20261201.json` | `e89a30452aa4737697cea23739ec6cc2bb3b2046688e0a55d7485afc121af4fe` |
| `gsi_si_charge_comparison_final_20261201.json` and `gsi_si_charge_comparison_repeat_20261201.json` | `e4b417cc4d59c245409a7107105878a741da633b3e434dad2c52767ad3f98309` |
| `pytest_si_charge_20261201.xml` | `cb21f61794737f1bf18153a63babd40fcb6f95ef4261dc434ea734f6448d48b1` |

The two native results are byte-identical; the two offline GSI comparisons
are also byte-identical. The original acquisition is not claimed to have
been repeated independently on the remote server. Earlier exploratory files
are retained but are not the release-evidence names above.

Implementation hashes:

- native probe: `775c62b4d8796f2cf39035cffcac2aa1fafa42800703cbb6ceba04ccb38481a9`;
- GSI collector/comparison: `2790155e7a937cf113d063c16fdb52130dadd0466bfda3e58eac7af709e57089`;
- PowerShell acquisition helper: `728ff0cc893ab6d7391d0df3c5af7bdf96cdbbee19bc28260ddcc83c0be89c6a`.

The new tests contain 39 portable native-probe checks and 61 offline
acquisition/comparison checks. The combined final targeted regression passed
**592 tests**, no skips, failures or errors, in 6.12 s. Ruff and strict mypy
passed all four new Python files. This is not a full repository regression.

An independent review, without importing the new numerical probe/comparison,
checked 142 native samples with six fields, the two local threshold brackets,
the original source integral, 11 raw GSI responses and seven unit checks. It
recomputed 42 component ratios, 84 printed-rounding endpoints and 14 charge
differences using high-precision decimal arithmetic; the largest ratio
discrepancy relative to the reported float percentages was below 1.64e-14
percentage points. It also checked 750 hash entries across the nested evidence
records (not 750 distinct files). No physics qualification is inferred from
this agreement.

Reproduction order: run the native probe with the pinned CPython 3.12 runtime
and `-B`; generate the GSI `--mode plan` with the ordinary project interpreter;
fetch the plan's immutable cache with the PowerShell helper; run `--mode collect`
against that cache; then `--mode compare` with both report paths and hashes.
All output filenames must be new. `read_verified` authenticates the native
report offline without loading the binary backend. Portable tests require no
network, downloaded runtime or research files.

Production hashes are unchanged. The strict OST audit still has 15 resources,
five blocking findings in the same four stopping tables and
`release_ready=false`; this bounded check does not remove them.
