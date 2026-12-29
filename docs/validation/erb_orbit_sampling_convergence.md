# OST ERB orbit-sampling convergence

## Bounded Appendix E.3 contributions, v4 (2026-12-12)

**Not a complete orbit estimate when coverage is missing.** The current
source is `ost_appendix_a_v4`. The v3 results below are historical.
The legacy `vector()` remains available for paired audits, not the source
calculation. No change to the Appendix A data, D.2.6 split or default
48×36 ensemble. The time-ordered E.1 alternative is now available in the
source model as an explicit, still diagnostic selection.

For both uniform and adaptive evaluation, use the local E.3 lookup described
[below](#holding-the-trajectory-fixed). Never insert a missing shell as a
zero inside the Lagrange polynomial. An unavailable state has no known
term in the E.5 sum. Keep the original weight of every available term and
the entire duration in the denominator of E.3. Peaks are per energy; the
default p MIN and e MAX do not require the other state. No peak is multiplied
by mission duration. Adaptive mean coverage counts final quadrature nodes,
not peak-only probes. The method-level table counters describe all probes;
the older `bb0_above_*` counters describe v3, not the coverage decision.

`appendix_e_support` on a product's source step is one of `covered`,
`partial_contribution`, `unavailable`. In the last case the required
numeric vector is an empty-sum placeholder, not a measured zero. The
support classification is separate from the mandatory INCOMPLETE release
status. In the sampling audit, a missing stencil prevents a positive
convergence verdict even for numerically identical partial spectra.
Pinned v3 secondary-proton inputs remain historical; rebuilding generates
v4 inputs without authorizing them against the old archive hash.

### Time-ordered source and validation (2026-12-12)

Use `OstErbModel(trajectory=ErbTimeTrack(initial_longitude_deg=0))` from
`radar.erb` in the ERB pipeline. This selects `ost_appendix_a_v4_track_v1`.
The angle is the initial eastward node offset in the OST orbit sampler,
not the longitude at the first returned midpoint. Start at perigee with
Greenwich phase zero. Retain Earth rotation and secular drift. A single
window at a given longitude is **not** a mission-wide longitude average.
Do not combine this option with ensemble grid settings or 2D refinement.

OST 134-1044-2007, Appendix E, pp. 116–117: for ten consecutive revolutions
take equal-duration midpoint samples. Then the time weights in (E.3) reduce
to 1/(10 N). For the E.1 recommendation use
`N = ceil(100 (R + h) / (R + 1000 km))`, R = 6371.2 km. The ceiling and
`h = (perigee altitude + apogee altitude) / 2` for HEO are implementation
choices. Override N via `steps_per_orbit`. Keep the same (E.5) solar weights
and apply mission seconds once, only to the mean to form the fluence.

Reproduce the two doublings with a new output path:

```text
python -m scripts.check_erb_sampling --track-longitude-deg 0 --workers 4 --output outputs/erb-time.json
```

Stage 4 cases: LEO 400/400 km, 51.6°; GEO 35786/35786 km, 0°; HEO
500/39700 km, 63.4°; argument of perigee 0°. Launch 2026, 5 years,
mean solar cycle, MAX weight 0.337188434696. The report keeps all four
source spectra per grid. It compares all ten nodes and two finite-band
integrals per spectrum (trapezoids and the interpolant below, no tail).
The finer result is the denominator. A joint zero is listed separately,
not a relative error measurement; zero transitions fail. A missing required
term on either grid leaves the verdict null. These are numerical checks,
not an authorization for normative export.

On the finest grid, count full / partial / missing time intervals for
**fluence**, matching MIN and MAX at the same instant. Partial means only
one required state is known. A known zero counts as data. For default peaks
only one state is required, so the count shown is full intervals only.

| Orbit | Intervals | p fluence | e fluence | p peak | e peak |
|---|---:|---:|---:|---:|---:|
| LEO | 3680 | 92 / 30 / 3558 | 221 / 113 / 3346 | 122 | 334 |
| GEO | 22880 | 22880 / 0 / 0 | 22880 / 0 / 0 | 22880 | 22880 |
| HEO | 14400 | 12904 / 10 / 1486 | 13208 / 146 / 1046 | 12913 | 13213 |

No failed field traces on these grids. For LEO proton MAX, 759 samples
fall below the first L shell and 2829 lack an enclosing local stencil.
HEO proton MAX has 110 below, 1087 above and 298 without a stencil.
These counts measure **time coverage**, not fractions of omitted flux.
Refining time alone cannot supply absent table data.

At 572 steps/revolution the v4 GEO checks at 0°, 90°, 180° and 270°
are all covered. The largest/smallest proton fluence ratio is **3.456**
for finite-band power interpolation (**3.705** for trapezoids). The
corresponding electron ratios are 1.254 and 1.225. These are four separate
initial conditions, not a phase average or an uncertainty interval.

### Paired diagnostics, before shielding

The N, 2N, 4N campaign above supplies six grid pairs. LEO 560→1120 is
an additional control from the earlier nine-track replay (51,200
positions), not part of that campaign. Same Stage 4 inputs.
Absolute change relative to the finer result, %, of the finite-band
integral of each output spectrum. Use piecewise powers between positive
values, linear when either endpoint is zero; 0.2–300 MeV for protons
and 0.16–6.5 MeV for electrons. An integral of maxima at different times
is **not** the maximum instantaneous integral.

| Orbit, steps/rev | p peak | p fluence | e peak | e fluence | E.3 |
|---|---:|---:|---:|---:|---|
| LEO 92→184 | 20.378 | 4.215 | 30.124 | 36.919 | partial |
| LEO 184→368 | 2.489 | 10.094 | 31.492 | 12.072 | partial |
| LEO 560→1120 | 1.758 | 4.596 | 5.964 | 0.794 | partial |
| GEO 572→1144 | 0.0000675 | <0.000001 | 0.0000124 | <0.000001 | covered |
| GEO 1144→2288 | 0.0000337 | <0.000001 | 0.0000062 | <0.000001 | covered |
| HEO 360→720 | 0.0844 | 0.00293 | 0.0977 | 0.00934 | partial |
| HEO 720→1440 | 0.4041 | 0.000188 | 0.01668 | 0.00269 | partial |

Two executions of the time-track model (4 and 5 workers)
gave identical spectra and coverage for all 71,680 positions across the
nine N, 2N, 4N runs. Separately summing the states on saved magnetic
coordinates (`check_erb_boundaries.audit_points`) reproduced all 360
ordinates within 1.5e-14 relative, including exact agreement of zeros.
This tests the reducer, not the physical validity of the shared field or
interpolation code. The GEO electron peak for 572→1144 was previously
transcribed incorrectly; the original band pair also gives 0.0000124%.

**HEO counterexample.** The 720→1440 proton fluence band changes by only
0.000188% (0.00132% by trapezoids), but the 300 MeV ordinate changes by
25.98%. For the 6.5 MeV electron peak, no supported midpoint is positive
at 720 steps/revolution; one is positive at 1440. At index 2848 (zero
based), L=2.757376324744, B/B0=8.53584656046, the three L shells
2.75, 3, 3.5 give 0, 0.86067953, 0. The central value comes from rows
(3.466, 67.1), (8.666, 0), (13.865, 0) using the stated linear-flux
zero policy. A second Lagrange pass gives 0.03771727 cm⁻² s⁻¹ MeV⁻¹.
Restricting to the same short unwrapped time interval [1423/720, 1426/720)
revolutions, 2880 steps/revolution miss this feature again, while 5760
and 11520 find it. This is a property of the tabular interpolant, not
evidence of a measured physical peak. Do not equate agreement of sampled
zeros or broad integrals with resolution of every energy channel.

Doubling the integration subdivisions per energy interval 64→128 changed
the band integrals by at most 0.03215% across these tracks and both orders
of operations. This tests quadrature, **not** resolution of the original
ten-point spectra or the physical choice of interpolant.

At 560 LEO samples per revolution, only 137 of 5,600 positions have both
proton tables. Positions lacking one or both contribute 49.29% of the AP8
and 56.94% of the AP9 Mean fluence on the same geographic track. For HEO
at 720 steps the corresponding figures are 0.00595% and 0.0328%. These
are **other models' fractions**, not estimates of an omitted OST term.
No blending or rescaling. GEO has full spatial coverage on the tested track.

The experimental `ae8_ap8_radbelt_asc_v3` corrects TRARA2 fall-through
after DO 27 exhaustion, compared to [IRBEM](https://github.com/PRBEM/IRBEM/blob/b33449232fffdf550a423e94878604bb0b0415b1/source/AE8_AP8.f#L765-L790).
This changed the AE8 split at 1.5 MeV but not the full-band integrals
on the four tracks compared with archived IRENE Mean. The regression uses
the input coordinates directly; no Fortran or IRENE runtime is required.

### Can another E.3 triple recover the missing intervals? (2026-12-12)

**No, on the tested tracks.** At each missing position count *all* L
shells that can supply this B/B0, not just adjacent shells. For a shell
to qualify, its ratio grid must bracket the ratio with three nodes or
include it exactly. At least three qualifying shells, with at least one
strictly below and one strictly above L, are necessary and sufficient
for an enclosing triple. This test does not assume a nearest-neighbor
rule. It found **zero** additional positions in each of the four tables
on all 88,480 midpoint visits (10 turns, node 0°; LEO 92/184/368/560/1120,
GEO 572/1144/2288 and HEO 360/720/1440 steps/turn). No failed traces.

Concrete reproduction for a methodology query: LEO, N=1120, midpoint
index 10883 (zero based), proton MIN, L=2.995294513160401,
B/B0=23.79385361417298. In A.2.1 (printed pp. 55–56) the last ratios
at L=2.8 and 3.0 are 21.901 and 27.816. No shell below the query L
reaches the required ratio. A straight chord between these endpoints
would reach 27.677, but this does not establish a lower shell for E.3.
The last row at L=2.8 still has 15000 cm⁻² s⁻¹ MeV⁻¹ at 0.2 MeV.
What rule gives the flux at this point, and what is its check value?

Section 5.1 and Appendix A, printed p. 93, distinguish the parent AE8/AP8
integral maps from the OST **differential omnidirectional** data. The
proton tables A.2.1 and A.2.2 include refinements at L ≤ 1.5. The first
shells are L=1.14 for protons and 1.2 for electrons (pp. 15, 30, 45, 69).
The [Kuznetsov & Nikolayeva model](https://doi.org/10.1134/S0010952512010054)
matches the description of the pitch-angle study, but p. 93 does not
identify a version or give a reconstruction procedure. The authors'
abstract concerns **directional** equatorial proton spectra for quiet
near-minimum conditions, 0.03–140 MeV and L=1.14–1.4. This does not
authorize a MAX table, 300 MeV values, values below L=1.14, or a zero
boundary. No formula from that publication enters the OST calculation.

For a sensitivity test only, evaluate the bundled integral maps at the
**same OST magnetic coordinates**, not the historical-field profile.
For each particle and state separately, put D = I(>Elo) − I(>Ehi).
Report 100 × sum(D on positions without OST support) / sum(D on all
in-range positions), with equal time weights. No solar mixing, duration
factor, differentiation or replacement flux. Reject a band if its total
is zero or an individual difference is negative. Count magnetic failures
and out-of-map samples separately. The straight line between the two
last B/B0 rows is used only to label gaps inside vs beyond a local strip;
neither the numerator nor denominator depends on this geometric split.

| Orbit | Map | Steps/turn | Full band MIN / MAX, % | Upper band MIN / MAX, % |
|---|---|---:|---:|---:|
| LEO | AP8 | 1120 | 47.59 / 49.47 | 64.86 / 82.00 |
| LEO | AE8 | 1120 | 40.64 / 29.45 | 23.24 / 11.54 |
| HEO | AP8 | 1440 | 0.0120 / 0.0094 | 40.62 / 52.01 |
| HEO | AE8 | 1440 | 0.0073 / 0.0216 | 0 / 0 |

Full and upper bands: 0.2–300 and 125–300 MeV for protons; 0.16–6.5
and 5.5–6.5 MeV for electrons. Each entry gives two solar states, not
the quotient of MIN by MAX. On GEO (2288 steps/turn) no OST positions
are missing and the upper-band map denominators vanish (undefined %).
These percentages are **neither an error estimate nor a correction to
OST**. Unlike the preceding geographic comparison, there is no second
magnetic solver here, and each map is compared to its own table mask.

Outside the map input limits: LEO 125 proton / 3110 electron samples,
HEO 713 / 765, GEO 0 / 0. Passing the input limits does not prove
contour support. In each AP8 state, positions beyond the last populated
L row (13516/2048) supply 0% of the full band on LEO, about 9.33% on
HEO and 100% on GEO. They supply 0% of the upper band on LEO and HEO.
These are raw map outputs; do not use them as a GEO accuracy reference.

On LEO, for AP8 MIN / MAX, gaps *inside* the local strip at L > 1.5
account for 46.27 / 47.86% of the full band (257 / 253 positions).
In contrast, all gaps at L ≤ 1.5 account for 55.57 / 68.69% of the
upper band and only 1.07 / 1.23% of the full band. Replacing the
whole missing region with zero or using raw AP8 to fill the corrected
low shells would have no basis in the cited OST procedure.

Repeat with new output names. For other step counts change the integer
after `--map-gaps`. All files remain local; no API or IRENE is needed.

```text
python -m scripts.check_erb_boundaries --orbit LEO --map-gaps 1120 --workers 3 --output outputs/leo-gaps.json
python -m scripts.check_erb_boundaries --orbit HEO --map-gaps 1440 --workers 2 --output outputs/heo-gaps.json
python -m scripts.check_erb_boundaries --orbit GEO --map-gaps 2288 --output outputs/geo-gaps.json
```

### Boundary interpolation challenge (2026-12-12)

**Decision: keep v4 partial.** OST 134-1044-2007, Appendix E, pp. 116–117,
recommends three-point interpolation and describes bracketing the same B/B0
on three L shells. The cited procedure does not specify a flux when this
is impossible. The last row is not a universal zero: of the last-row energy
cells across all shells, 243/580 proton and 23/460 electron cells are positive.
The 2025 COSRAD archive is a different check: the COSRAD article, p. 73,
describes tables in geocentric coordinates derived from AE8/AP8. Reproducing
a COSRAD spectrum does not validate an Appendix A edge rule.

Reproduce the independent, offline **table-only** test with a new output path:

```text
python -m scripts.check_erb_edge_interpolation --output outputs/erb-edge.json
```

Withhold each interior L shell including its endpoint in turn. Use only its
rows for which reduced v4 lacks support, not all held-out rows. Triangulate
only the strip between the two remaining neighbors. Compare raw (L, B/B0)
and a transformed (L, phi) strip. In the latter, let b = B/B0, approximate
the upper ratio at the query by L³ times the linear interpolation of
b_last(i)/L_i³, and take phi = asin((b−1)/(b_top−1)). This borrows a coordinate
from [ESA-TRARA](https://github.com/PRBEM/IRBEM/blob/b33449232fffdf550a423e94878604bb0b0415b1/source/esa_trara.f#L215-L252),
not its energy-specific boundary data or its flux operator. A last printed
row is only a proxy. The angular domain is not a subset of the raw domain.
Neither method extrapolates in its own coordinates.

Both meshes use local Delaunay triangles. The table shows barycentric
interpolation of log flux when all contributing vertices are positive,
otherwise linear flux. The report also includes linear-only controls.
Compare on the intersection only: 369 of 435 unsupported rows among
1,342 withheld. Of the 66 excluded rows, 43 contain positive flux.
Per energy compute 100 × sum |estimate − printed| / sum printed across
paired rows; retain false positives, omit undefined ratios from the median.

| Table | Gaps | Paired | Defined energies | Median raw, % | Median angular, % |
|---|---:|---:|---:|---:|---:|
| Proton MIN | 124 | 105 | 10 | 79.45 | 38.97 |
| Proton MAX | 128 | 108 | 10 | 89.37 | 46.33 |
| Electron MIN | 78 | 65 | 9 | 134.12 | 64.74 |
| Electron MAX | 105 | 91 | 8 | 147.56 | 141.66 |

Removing a whole shell widens the gap. This stress test is **not** an
orbital or experimental accuracy estimate. For electron MAX at 0.6 MeV,
L=10 accounts for 88.48% of the angular method's absolute discrepancy;
the remaining right neighbor L=11 has only two rows. The report names
the largest contributor per energy to expose such concentration. Do not
substitute either estimator for a missing contribution, assign zero, or
renormalize by the supported duration.

### Can TRARA2 fill the gaps? (2026-12-12)

**No change to the OST lookup.** The original [AE8/AP8 maps](https://spenvis4.oma.be/help/background/traprad/traprad.html)
store integral omnidirectional flux. The [TRARA2 routine](https://github.com/PRBEM/IRBEM/blob/b33449232fffdf550a423e94878604bb0b0415b1/source/AE8_AP8.f#L718-L866)
works on scaled log contours. Appendix A gives differential values at
different knots. A transfer of the geometry is a hypothesis, not a way
to recover the parent maps, a rule from E.3 or evidence of COSRAD's code.

In (x = B/B0 − 1, y = transformed flux), intersect the two neighboring
profiles with common rays y = kx through their knots. Interpolate the
intersections in L and join them piecewise linearly. Stop at the last
common ray; extend a shared zero only up to the chord of printed endpoints.
A zero side contracts to the origin. Reject ambiguous intersections.
No filling from AE8/AP8 or extrapolation of a positive last row.

**Native control.** On each energy submap, take adjacent records of at
least six integers with a representable interior L. Keep strictly advancing
positive prefixes, use the integer L midpoint and up to eight integer B
samples in common support. On 15,730 points the largest absolute difference
from RADAR's TRARA2 in log10 flux was 7.22 × 10⁻¹⁵. This checks the geometry,
not missing tails, interpolation in energy or the boundary prescription.

**Blind Appendix A test.** Repeat the whole-shell holdout above. For
differential flux use y = ln(1 + flux/q) with q = 1 or 0.01 in
cm⁻² s⁻¹ MeV⁻¹, preserving positive sub-unit values and actual zeros.
Of 1,342 test rows, 435 lack E.3 support after removal. At q=1 the
method returns 3,693/4,350 gap cells but only 315/435 complete spectra.
Of those 3,693 predictions, 301 are positive where the printed value
is zero and 55 are zero where it is positive.

Median per-energy L1 discrepancy (%) on **common cells** of both ray
variants and both triangular estimators above. Their intersection is
smaller than the two-method test. Include E.3 in the comparison only
for the other 907 rows where it is defined (last column).

| Table | Gap cells paired | Raw | Angular | q=1 | q=0.01 | Interior: E.3 / q=1 |
|---|---:|---:|---:|---:|---:|---:|
| Proton MIN | 836 | 82.02 | 38.12 | 53.29 | 65.58 | 16.00 / 19.17 |
| Proton MAX | 916 | 91.88 | 46.46 | 59.22 | 72.15 | 15.86 / 19.26 |
| Electron MIN | 635 | 134.12 | 64.74 | 83.81 | 90.59 | 17.99 / 26.53 |
| Electron MAX | 899 | 147.56 | 141.66 | 78.87 | 88.86 | 15.14 / 22.81 |

**Order of operations.** Integrate from each of nine thresholds to the
last tabulated energy without a tail. Compare interpolation of those
integrals (log with values ≤1 cm⁻² s⁻¹ mapped to zero, or log1p) against
integration of a complete q=1 estimate. Each rule uses its own identically
integrated held-out reference. Below: first threshold only, common rows,
L1 discrepancy (%) in 0.2–300 MeV for protons and 0.16–6.5 MeV for electrons.
The two integral transforms agree to 0.01 percentage point here.

| Table | Rows | Integrate after ray | Integrate first | Integrate first, all linear |
|---|---:|---:|---:|---:|
| Proton MIN | 71 | 67.3 | 66.3 | 69.8 |
| Proton MAX | 82 | 74.1 | 73.7 | 76.0 |
| Electron MIN | 65 | 84.5 | 82.6 | 82.9 |
| Electron MAX | 97 | 82.3 | 80.2 | 80.6 |

The usual finite-band operator uses a local power law between positive
values but a trapezoid at zero. At L=3 in both proton tables the integral
from 5 MeV increases from 196.88 to 397.50 cm⁻² s⁻¹ between ratios 17.331
and 19.064 even though no differential value increases. At 5 and 12.5 MeV
the pair changes from (159, 1.35) to (106, 0), so the latter interval alone
contributes 106 × 7.5 / 2. This creates a multiple ray crossing; omit the
affected threshold when this shell is a neighbor. Using trapezoids
everywhere removes this ambiguity but not the large discrepancies.
Neither convention reconstructs an integral to infinity.

**Coverage alone.** On the same midpoint grids as the 88,480-visit audit,
count all ten q=1 predictions at a missing position, not partial vectors.
Densest grids below: complete estimates / positions lacking E.3 support.
A visit count is not a flux fraction. No gaps on GEO (2,288 steps/turn).

| Orbit | Steps/turn | Proton MIN | Proton MAX | Electron MIN | Electron MAX |
|---|---:|---:|---:|---:|---:|
| LEO | 1,120 | 261/10,835 | 263/10,916 | 1,169/10,539 | 1,637/10,193 |
| HEO | 1,440 | 52/1,487 | 46/1,495 | 64/1,051 | 192/1,187 |

A full vector at LEO index 10883 is possible, but neither a check value
nor a rule for the other gaps follows. Retain INCOMPLETE; the holdout
discrepancies do not estimate the error of a spacecraft prediction.
Reproduce offline (omit the last two options for table checks only):

```text
python -m scripts.check_erb_trara_transfer --output outputs/trara-leo.json --orbit LEO --steps 1120
```

## RADBELT trace coverage, v4

Only the experimental source changed. In `ae8_ap8_radbelt_asc_v4`, for
N equally weighted mean-anomaly/RAAN samples and valid traces V:

- mean contribution = sum of the cycle-weighted flux on V divided by N,
  **not** by |V| as in v3. Fluence multiplies it by mission seconds once;
- each peak is the maximum over V in its requested solar state convention,
  without any multiplication by duration or coverage fraction;
- `radbelt_trace_support` records `covered`, `partial_contribution`, or
  `unavailable`. With V empty the arrays are placeholders, not zero
  estimates. A grid with N=0 is invalid. All products remain INCOMPLETE.

Checks on four circular cases (50 × 36, argument 0°, mean cycle beginning
in the launch year, `solar_mode=ost`, worst peaks, IGRF-1985):

| km / inclination / years | Successful / N | Successful at L≥15.6 | Failed past cap | v4/v3 nonzero mean and fluence |
|---|---:|---:|---:|---:|
| 370 / 97° / 8 | 1749/1800 | 159 | 51 | 1749/1800 |
| 500 / 98° / 10 | 1744/1800 | 138 | 56 | 1744/1800 |
| 36000 / 0° / 10 | 1800/1800 | 0 | 0 | 1 |
| 42000 / 51.7° / 3 | 1800/1800 | 413 | 0 | 1 |

Paired replay: all 248 peak ordinates unchanged. The 107 lost paths
exhausted both 1500 × 0.06 and 3000 × 0.03 Earth radii. Independent
DOP853 integration of the same internal-field equations reached
B = 31165.3 / 15.6³ nT after 18.05–18.46 Earth radii on each path.
This is a numerical diagnostic, not a physical field model at that distance.
The final field at exhaustion is only used to count paths already beyond
the TRARA1 input cap under the decreasing-field proxy. It never substitutes
for an equatorial field, L or measured flux. The cap is **not** the edge
of each map. Trace coverage alone says nothing about map support.

The current minimum-B proxy with a shared IGRF epoch differs from
[IRBEM's McIlwain L input convention](https://prbem.github.io/IRBEM/api/radiation_models.html)
and the fields specified by [ECSS-E-ST-10-04C, Table 9-1](https://www.spenvis.oma.be/ecss/e_st_10_04c/ecss_09_04_00.htm):
Jensen–Cain 1960 for AE8 MIN/MAX and AP8 MIN; GSFC 12/66 extrapolated
to 1970 for AP8 MAX. Changing the denominator does not resolve that issue.
Do not use these results to fill OST gaps.

## McIlwain L and historical fields (diagnostic only)

Run `python -m scripts.check_radbelt_mcilwain --case leo370 --include-native --output outputs/lm.json`
in an isolated **offline** validation environment with SpacePy 0.8.0
(IRBEM b334492). The normal RADAR environment does not require SpacePy.
Use leo500, geo36000 or high42000 for the remaining cases. Scale 2 or 4
refines both axes. Omit --include-native to test the field change alone.

Three variants at the same GEO positions:

1. Native v4 minimum-B proxy, IGRF-1985.
2. McIlwain Lm from IRBEM, still IGRF-1985. No external field. In this
   IRBEM revision, year 1984 + day 366 / 366 selects 1985.0. Local B
   agreed with RADAR within 1.1e-10 nT on shared traces.
3. Same Lm procedure, Jensen–Cain 1960 for both electron states and proton
   MIN, GSFC 12/66 updated to 1970 for proton MAX (Table 9-1 above).

Follow [IRBEM fly-in](https://github.com/PRBEM/IRBEM/blob/b33449232fffdf550a423e94878604bb0b0415b1/source/AE8_AP8.f#L112-L171):
reject missing Lm before abs; count negative finite Lm separately;
B/B0 = B_local[nT] × |Lm|³ / 31165.3, not B_local/Bmin.
The experiment uses the nominal constant in double precision. For a bitwise
Fortran check the single-precision literal becomes 31165.30078125.
Keep the same RADAR ASC maps, ratio floor, bin edges and zero convention.
This is not a switch to IRBEM's domain masks or differential operator.

Relative change in the sum of differential fluence times **actual bin
width**, on the v4 grid. The second percentage is relative to variant 2,
not variant 1. Do not add the percentages. Full-duration denominator also
on common traces. No new authorization of the edge bins or of the AP8
interpolation beyond the last populated L row.

| km / deg | Traces common to all / 1800 | p 1→2 | p 2→3 | e 1→2 | e 2→3 |
|---|---:|---:|---:|---:|---:|
| 370 / 97 | 1746 | −3.46% | −84.29% | −2.13% | −53.76% |
| 500 / 98 | 1742 | −1.57% | −75.55% | −2.50% | −46.96% |
| 36000 / 0 | 1800 | +33.11% | −5.05% | +3.44% | −1.05% |
| 42000 / 51.7 | 1800 | +37.53% | −1.98% | +5.37% | −0.31% |

On these four grids taking the intersection did not change any reported
bin. Keeping only complete bins below 300 MeV for p and 7 MeV for e
changed neither conclusion. With 200 × 144 samples instead of 50 × 36,
the 2→3 change in full-grid fluence was −84.58% / −53.95% (p/e) at
370 km and −75.60% / −47.38% at 500 km. This is a sensitivity test;
individual peaks are **not** demonstrated converged. These are differences
between models, not errors against a physical standard. Keep v4 unchanged;
a new coordinate backend would need separate versioning, map support
masks, independent validation and an offline distribution decision.

### Independent integral replay (2026-12-12, diagnostic only)

The question here is whether the **same** AE8/AP8 magnetic input gives
the same integral flux, before any construction of differential bins.
The additional check is optional. In a separate offline environment
with SpacePy 0.8.0, [aep8 1.1.2](https://github.com/m4opt/aep8),
Astropy 8.0.3 and NumPy 2.5.5 (tested with Python 3.13 on Windows):

```text
python -m scripts.check_radbelt_mcilwain --case leo370 --check-integrals --output outputs/leo370-gt.json
```

Repeat for leo500, geo36000 and high42000 with new output paths. The
`integral_replay` section compares the RADAR ASC evaluator to aep8 using
the same historical Lm and B/B0, **not two independent field models**.
Apply the [IRBEM wrapper L bounds](https://github.com/PRBEM/IRBEM/blob/b33449232fffdf550a423e94878604bb0b0415b1/source/AE8_AP8.f#L221-L227)
before both calls (p 1–11, e 1.2–12, Fortran literal precision). This
does not guarantee populated contours. Do not feed extremely large
polar ratios to the unguarded Fortran integer conversion.

On 4 × 1800 positions and 13 p / 12 e thresholds there were 273,146
in-range comparisons across MIN/MAX, **no** positive/zero mismatch,
maximum relative difference 3.46e−15 for two positive values. One
AP8 MIN pair increased with energy (500 km, zero-based position 676,
0.2 to 0.5 MeV); it also occurs in the independent Rust implementation.
Keep signed [I(>a) − I(>b)]/(b−a), even at a zero upper integral.
These 23 channel averages are not point differentials or v4 production
bins. All orbital means decreased or remained constant with threshold.
The sum of signed channels times widths recovers I(first) − I(last).

In a separate experiment the public aep8 geographic conversion used
Astropy earthRad = 6378.1 km. For the same GEO positions expressed
numerically in [IRBEM units of 6371.2 km](https://github.com/PRBEM/IRBEM/blob/b33449232fffdf550a423e94878604bb0b0415b1/source/init_nouveau.f#L1606)
the resulting in-range coordinates matched the separate SpacePy run
within 4.5e−14 in L and 2.8e−11 in B/B0. Passing physical metres via
EarthLocation without accounting for the difference gave −10.22% and
−6.52% in the available p >10 MeV contributions at 370 and 500 km
respectively. This is an interface sensitivity, **not** an explanation
for the existing native RADAR results.

### Same-position cross-check before shielding

The comparison below is a separate offline experiment, **not** an
IRENE or Rust dependency of the replay script. [iwafune](https://github.com/akira-nkjm/iwafune/tree/cef66dcae6414ff7649e459148156050ced2eb52)
uses the same four ASC files by SHA-256. With the same magnetic input
its Rust evaluator had seven AP8 positive/zero disagreements and none
in AE8. With its own historical fields it also returned open-line errors
at 769 JC60 and 768 GSFC positions. Do not equate failed traces to zero.

Omnidirectional cm⁻² s⁻¹, 50 anomalies × 36 nodes, equal weights.
**Contributions**, not conditional means: denominator 1800 even after
intersection. Require both states in the wrapper L range for native v4
coordinates, historical IRBEM and Rust, plus finite IRENE Lm. Mix the
two states at the frozen fractions in `CASES`. IRENE 1.58.001 Mean
uses GEO km at MJD 61041, no MIN/MAX weights. No chronology, peak
or mission fluence implied. The v4 column uses those coordinates in
the same integral operator, not v4's native differential convention.

| km / deg | threshold MeV | common | v4 coords | historical Lm | Rust | IRENE |
|---|---|---:|---:|---:|---:|---:|
| 370 / 97 | p >10 | 1342 | 14.362 | 4.369 | 4.475 | 5.410 |
| 500 / 98 | p >10 | 1391 | 42.173 | 19.092 | 19.465 | 25.003 |
| 36000 / 0 | p >10 | 1800 | 0 | 0 | 0 | 0 |
| 42000 / 51.7 | p >10 | 842 | 0 | 0 | 0 | 0 |
| 370 / 97 | e >1 | 952 | 1531.6 | 1100.3 | 1104.2 | 1660.4 |
| 500 / 98 | e >1 | 1020 | 2275.7 | 1737.2 | 1742.8 | 2072.3 |
| 36000 / 0 | e >1 | 1800 | 336535 | 361656 | 354385 | 280677 |
| 42000 / 51.7 | e >1 | 884 | 10658 | 12625 | 12171 | 17469 |

At 370 km the common p 0.2–300 MeV contributions were 102.678 for
historical AP8 and 102.582 for AP9 (−0.094%). Yet the sum of absolute
differences of the **unit-normalized bin integrals** was 0.622.
Comparing just the totals hides changes of shape. At both high orbits
all positive historical AP8 values at 0.2 MeV are beyond the last
populated L = 6.599609375 contour. Do not validate this interpolation
by matching zeros at 10 MeV, or form ratios with zero denominators.

Additional grid check for **historical AE8/AP8 vs AE9/AP9 only**: require both
legacy states in range and finite IRENE Lm. Denominator remains the original
grid size. At 370 km the AP9 vs AP8 band difference was −0.094%, −0.930%
and −0.080% at 50×36, 100×72 and 200×144 respectively. At 200×144
the 0.2–0.5 MeV contributions were 67.965 vs 35.244 (AP8 vs AP9)
but 2–5 MeV gave 3.762 vs 16.410. The >10 MeV contributions were
4.295 vs 5.543 at 370 km and 19.121 vs 24.972 at 500 km. Cancellation
in the broad band does not constrain a threshold-dependent effect.

On all four orbits the 100×72 to 200×144 changes in the 16 paired
finite-band contributions were below 1% (max 0.744%, relative to the
finer value). Four of 149 positive channel pairs still failed: AP8
0.2–0.5 MeV at 370 km (1.031%), AE8 5–6 and 6–6.5 MeV at 370 km
(1.00028%, 2.693%) and 6–6.5 MeV at 500 km (3.168%). No change
of support, 35 zero/zero pairs excluded. Do not infer convergence
of every energy, a temporal trajectory or OST from a band integral.

Separate OST v4 check, same GEO positions, **own** Appendix D mapping.
Count positions supporting both E.3 states, then measure what fraction
of IRENE's finite-band sum falls on the complement, not how much OST
flux is missing. Use 0.2–300 MeV p, 0.16–6.5 MeV e; no tail.

| km / deg | p supported / 1800 | e supported / 1800 | AP9 outside | AE9 outside |
|---|---:|---:|---:|---:|
| 370 / 97 | 42 | 138 | 71.73% | 41.45% |
| 500 / 98 | 88 | 211 | 43.54% | 33.72% |
| 36000 / 0 | 1800 | 1800 | 0% | 0% |
| 42000 / 51.7 | 625 | 790 | 2.46% | 1.60% |

**Decision:** keep RADAR's integral maps. Prioritize a separately
versioned historical Lm provider with explicit GEO units and field by
state for experimental AE8/AP8. Keep independent replay outside the
runtime. This does not resolve OST E.3 support, validate peaks, prove
accuracy against measurements or authorize normative export.

## Experimental McIlwain profile v5

Select `radar init ... --erb-model AE8/AP8` or
`MethodologyProfile.OST_WITH_AE8_AP8_MCILWAIN` (project value
`ost_with_ae8_ap8_mcilwain`). This is **not** a migration of v4 projects.
Only the ERB model changes. The OST SEP/GCR pair uses CATIMA by default
in this profile, as in AE9/AP9; no SRIM substitution. OST release checks
are unchanged. Do not mix the following results with the Appendix A/E
checks or the common-mask IRENE comparisons above.

The optional extra is `.[mcilwain]`. For an already installed RADAR,
prepare the wheels on a connected machine with matching Python/platform,
transfer the directory, then run the second command on the offline machine:

```text
python -m pip download --only-binary=:all: --dest WHEELS spacepy==0.8.0
python -m pip install --no-index --find-links WHEELS spacepy==0.8.0
```

SpacePy/IRBEM is loaded only for this profile. Missing IRBEM or a different
SpacePy version is an error, never a request to substitute IGRF. No IRENE,
web API or second map implementation is required at runtime.

* RADAR GEO samples in 6371.2 km radii; no external field. IRBEM Lm at 90°,
  internal field 2 (JC60) for AE8 MIN/MAX and AP8 MIN; 3 (GSFC 12/66
  extrapolated to 1970) for AP8 MAX per [ECSS Table 9-1](https://www.spenvis.oma.be/ecss/e_st_10_04c/ecss_09_04_00.htm).
  Fixed 1984-12-31 is the replay timestamp for these fixed fields, **not**
  the launch date. Use the sign and B/B0 convention above and the
  [wrapper limits](https://github.com/PRBEM/IRBEM/blob/b33449232fffdf550a423e94878604bb0b0415b1/source/AE8_AP8.f#L221-L227).
* Evaluate RADAR ASC integral maps separately. For means divide each
  state's known sum by the full grid size, blend with OST solar weights,
  then difference adjacent thresholds. No redistribution of missing time.
  Peak = largest sampled channel density in AP8 MIN or AE8 MAX, not a
  difference of separate maxima. Only the mean is multiplied by duration
  to obtain fluence. The peak envelope need not occur at a single position.
* Record local rising pairs, missing traces, state-specific counts and
  AP8 positives beyond the last populated L row. Do not take absolute
  differences. A missing spectrum or negative final channel is flagged;
  placeholder zeros are not measurements. All outputs are `INCOMPLETE`
  even on fully traced grids: model support and convergence remain open.
* A channel carries (I(>a) − I(>b))/(b − a) with **explicit** edges and a
  geometric centre. Include b when I(>b) = 0. No extrapolation above
  300 MeV for protons or 7 MeV for electrons. For Al primary CSDA, integrate
  the piecewise constant source over the intersection of each mapped
  interval and the native bins. Divide by the full output width. The
  source edges, including the shortened last bin, are also the default
  output edges. This is a reconstruction assumption, not sub-bin data.
  The point-sample path is unchanged. No new validation of nuclear
  interactions or secondary-particle physics is implied.

### v5 controls, 2026-12-12

Run `python -m pytest -q tests/test_ae8_ap8_mcilwain.py`. The real-field
check requires the extra above; without it only this case is skipped.
It uses a clean child process with Python network calls forbidden, and
checks the four controls below. All orbits are circular, launch 2020,
mean OST cycle. Grid 50×36, no shielding; each state's contribution is
divided by 1800, not by the number in the retained columns. No IRENE mask.
The first three counts are AP8 MIN / MAX / AE8 (both states). Flux units
are cm⁻² s⁻¹. The last two columns integrate **only** the specified bands.

| km / deg / years | retained | AP8 I(>10 MeV) | p 0.1–300 MeV | e 0.05–7 MeV |
|---|---:|---:|---:|---:|
| 370 / 97 / 8 | 1506 / 1498 / 1124 | 4.380187 | 174.276746 | 44780.647707 |
| 500 / 98 / 10 | 1528 / 1522 / 1164 | 19.091564 | 773.164990 | 90634.333700 |
| 36000 / 0 / 10 | 1800 / 1800 / 1800 | 0 | 3557837.297165 | 38644072.234200 |
| 42000 / 51.7 / 3 | 933 / 935 / 1052 | 0 | 9118.377661 | 7293093.013618 |

These are map outputs, **not** evidence that the high-orbit proton
environment is zero above 10 MeV or that the large low-energy flux is
valid beyond the last contour. The separate offline check used the same
historical coordinates and `aep8==1.1.2` integral maps. Across 4 ×
[(36 + 3 × 35) + (23 + 3 × 22)] = 920 values (mean integral thresholds,
mean density, peak density and fluence), positive/zero classifications
matched and the maximum relative difference on positives was 2.66e−14
or less. This checks map evaluation and reduction, **not** an independent
field or measurement. Changing only the bin difference rule on these
fixed positions, fields, masks and clipped grids changed the integrated
mean by at most 0.061%; it is not the v4-to-v5 change.

For the **actual profile change**, run both registered models on the
same four inputs with `anomaly_samples=50`, `node_samples=36` and the
same OST solar calendar (do not use the v4 constructor's COSRAD default).
Integrate corresponding densities only across identical full channels:
34 from 0.1 to 251.188643 MeV for protons, 21 from 0.05 to 6.294627 MeV
for electrons. Use the first 35/22 v4 lower thresholds as the common
edges; the final clipped v5 channels have no exact v4 counterpart.
Compare known contributions over the full orbit with each model's own
coordinate support. These are 100 × (v5/v4 − 1), **not** accuracy gains.

| km / deg | p fluence | e fluence | p peak envelope | e peak envelope |
|---|---:|---:|---:|---:|
| 370 / 97 | −84.831% | −54.748% | −80.157% | −57.709% |
| 500 / 98 | −75.951% | −48.305% | −72.005% | −42.038% |
| 36000 / 0 | +26.394% | +2.351% | +26.638% | +2.641% |
| 42000 / 51.7 | +34.826% | +5.040% | +27.802% | +3.238% |

Separate end-to-end CLI check: 370 km / 97°, launch 2020, 8 years,
48×36, Al 0.1 and 1 g/cm², CATIMA. Both saved projects reloaded with
the selected mode, model version, bundle digest, channel edges and
coverage. All eight ERB tables per mode were incomplete. Required
coordinates covered 1432/1728 proton positions for peak, 1425/1728
for cumulative and 1087/1728 for electrons in both modes.

### V5 Stage 4 sampling

15 December 2026. **INCOMPLETE.** This section concerns only the original
RADBELT maps in the McIlwain v5 profile. It does not interpret differences
from COSRAD or Appendix A as accuracy estimates.

All four bundled ASC files matched the members under `radbelt/extern/aep8/`
of `radbelt-0.1.8-cp312-cp312-win_amd64.whl`, replacing CRLF with LF only.
The [PyPI release record](https://pypi.org/pypi/radbelt/0.1.8/json) and the
local 465,888-byte archive agree on SHA256
`1206e248606cc68b53a5052d9d2c1609d7d0d4736b2a1a38bfa681f571259ccb`.
To replay offline, pass the local archive to
`python -m scripts.verify_radbelt_maps PATH_TO_WHEEL`. This does not install
or execute the wheel. The derived copies have reproducible provenance;
all four release permissions remain false.

Use the [Stage 4 inputs](stage4_reference_runner.md), including 2026,
five years and Kp=3. Refine both **mean anomaly and RAAN**. The quantity
below is 100 × |coarse − fine| / fine for the energy integral over native
bins, **not** a model error. Positive depths use the proton total (surviving
primary + secondary) or electron primary. The last column gives the largest
relative change over the five positive depths and four outputs. The count
is the number ≥ 1% / number with nonzero denominator. A joint zero is not a pass.

| Orbit and grids | p peak % | p fluence % | e peak % | e fluence % | Behind Al: max %; count |
|---|---:|---:|---:|---:|---:|
| LEO 48×36 → 96×72 | 23.075 | 6.573 | 10.654 | 0.486 | 11.894; 13/18 |
| GEO 48×36 → 96×72 | 0.078 | 0.006 | 0.022 | 0.001 | 0.421; 0/10 |
| HEO 48×36 → 96×72 | 1.220 | 0.376 | 2.037 | 0.206 | 99.942; 13/18 |
| LEO 192×144 → 384×288 | 2.387 | 0.057 | 0.827 | 0.051 | 2.055; 7/18 |
| HEO 192×144 → 384×288 | 0.311 | 0.034 | 0.054 | 0.006 | 6.586; 7/18 |
| LEO 384×288 → 768×576 | 1.766 | 0.023 | 2.042 | 0.030 | 1.702; 5/18 |
| HEO 384×288 → 768×576 | 0.549 | 0.002 | 1.726 | 0.002 | 2.180; 1/18 |

Across the last two rows, all 18 nonzero behind-Al **fluence** pairs changed
by less than 1% (maximum 0.430%). Six of 18 nonzero **peak** pairs still
failed. This is not permission to promote any of these uniform grids:
individual channels can be less stable than the integral. The next check
should resolve local maxima separately from the time weights for fluence.
Neither refinement fixes map support. In particular, GEO AP8 includes
nonzero responses outside the last populated L row.

**Why HEO changes so much.** On the 500/39700 km, 63.4° orbit, hold both
historical fields fixed and vary just one axis. Count AP8MIN positions with
positive F(>125.89254 MeV) − F(>300 MeV). There are zero at 48×36 and 48×72,
20 at 96×36 and 40 at 96×72. All positive samples on the 96-point anomaly
grid occur at indices 1 and 95 (±3.75° mean anomaly), altitude 1086.07 km.
The coarse grid omits those near-perigee phases. This explains the missing
four highest bins; extra RAAN samples alone cannot recover them.

At 10 g/cm² a separate direct call to `calculate_erb_proton_shielding_spectrum`
confirmed the AP8 peak-envelope integral of 2.222805 → 3815.786224 cm⁻² s⁻¹
(surviving primary: 2.191450 → 3737.760774; secondary: 0.031355 → 78.025451).
The fluence changed from 645959.512 to 823967811.547 cm⁻². These figures
describe sampling sensitivity, not prediction bounds. Missing traces remain
unknown; contour limits and nuclear-data coverage are separate limitations.

**Reproduce.** The first command checks all three orbits. Repeat the second
for LEO and HEO, using a distinct output name per pair. For the 384×288 →
768×576 pair use scale 8. The third command accepts multiple JSON inputs.

```text
python -m scripts.check_erb_sampling --erb-model AE8/AP8 --map-scale 1 --output outputs/base.json
python -m scripts.check_erb_sampling --erb-model AE8/AP8 --map-scale 4 --orbit HEO --output outputs/heo4.json
python -m scripts.check_ae8_transport --output outputs/al.json outputs/base.json outputs/heo4.json
```

The transport check evaluates the primary reconstruction separately for
each spectrum. Only the linear secondary term on the same native AP8 bins
is reused: one unit response per bin per depth. Each positive depth also
requires agreement with a direct proton peak calculation in **every secondary
bin** (relative tolerance 1e−10, zero absolute tolerance). At zero depth
arrays and temporal units must be unchanged. The output keys contain
the orbit and SHA256 of the corresponding input report. This is diagnostic
code, not a change to the operational transport path.

<a id="kepler-grid"></a>

### AE8/AP8: time cells and peak probes, 15 December 2026

The preceding uniform-grid measurements are historical controls. The configured
RADBELT profile now uses 192 phases × 144 node longitudes (48 × 36 on a circular
equatorial ring). The v5 fields, ASC maps, energy channels, solar weights and
transport operators are unchanged. Read the grid and sampling policy from
the spectrum, not just the source version. No change to OST or IRENE.

For eccentric orbits sample uniformly in true anomaly. Each phase gets the
elapsed time between its angular half-step boundaries divided by the period.
Convert each boundary to eccentric anomaly in the correct quadrant, then
use the positive wrapped difference of M = E − e sin E divided by 2π
([JPL, §7, equations 7-49 to 7-51](https://spsweb.fltops.jpl.nasa.gov/portaldataops/mpg/MPG_Docs/MPG%20Book/Release/Chapter7-OrbitalMechanics.pdf#page=19)).
Node longitudes are still equally weighted. A missing trace removes its
contribution, not its time from the denominator. The joint time fraction is
for the fields required by the mean. This ensemble is not a propagated
mission. Circular orbits retain the equal-time calculation exactly.

Peak-only refinement starts at up to four periodic local maxima per
positive channel. Search a 5 × 5 neighbourhood with half the previous step
on both axes, nine times. Visit each new angular pair once, trace JC60 only
and evaluate AP8 MIN and AE8 MAX together. Keep the highest signed density
in each channel over **all** usable samples. A missing trace cannot clear
an inverted channel; a negative density cannot seed the search. Extra
points have no quadrature weight. The two grids use independent searches.

Control: double both axes, same settings and inputs as above. Values are
absolute relative changes in percent, with the finer grid as denominator.
For each depth the peak is the transported on-orbit channel envelope, not
the largest simultaneous integral behind the shield.

| Orbit | p peak | p fluence | e peak | e fluence | Maximum integral change behind Al | Nonzero pairs behind Al |
|---|---:|---:|---:|---:|---:|---:|
| LEO | 0.0023 | 0.0572 | 0.0004 | 0.0513 | 0.0520 | 18 |
| GEO | 0 | 0.0061 | 0 | 0.0010 | 0.0036 | 10 |
| HEO | 0.0015 | 0.0164 | 0.0015 | 0.0035 | 0.2099 | 18 |

Across 3 orbits × 2 modes × 2 species × 6 depths (including zero),
58 nonzero integrals changed by less than 1%, 14 joint zeros were not
scored, and no integral switched between zero and a positive value.
The zero-depth arrays were identical to the incident arrays. On HEO at
10 g/cm² the proton fluence changed from 568303535 to 567601653 cm⁻²
(0.124%, compared with 6.586% on equal-time 192×144 → 384×288). The
proton peak integral was 3928.978 cm⁻² s⁻¹ on both grids. The weighted
joint coordinate coverage of the HEO mean was only 95.83% for protons
and 95.57% for electrons on the working grid.

**Historical channel check (resolved [below](#erb-20261226)).** One AP8 MIN peak bin on LEO (15.84893–19.95262 MeV)
changed by 1.124% incident and 1.086% at 0.01 g/cm². The denser grid found
a *lower* local maximum: 12.763107 versus 12.906588 cm⁻² s⁻¹ MeV⁻¹.
NASA RADBELT 0.1.8 core.aep8, model 3, at both channel edges independently
gives 12.763182 and 12.906590 at TRARA integer coordinate pairs (2820,1668)
and (2821,1672) respectively. Use L = i/2048 and B/B0 = 1 + j/2048.
A separate 17 × 17 search with ten halvings on this channel found 12.9066
on both grids. That diagnostic is not substituted into the reported spectra.
No other channel exceeded 1% in this matrix. Numerical stability of integrals
is not full coverage, physical accuracy, or a release decision. **INCOMPLETE.**

**Low L control.** The offline regression also evaluates the original maps
at 1600 km, geographic latitude 0°, every 6° of longitude. AP8 MIN and MAX
each have positive 5–30 MeV flux at every point despite L < 1.5. The corresponding
NASA RADBELT averages are 3884.044 and 3639.004 cm⁻² s⁻¹ for the historical
fields. No cutoff at 1.5 and no replacement by COSRAD data is justified.

**Repeat offline** with the same CATIMA bundle. Without grid options the
first command takes the configured project grid and doubles each axis,
keeping the local search policy fixed. To repeat the old comparison specify
`--map-scale 1`. Explicit controls also accept `--true-anomaly --peak-rounds 9`.

```text
python -m scripts.check_erb_sampling --erb-model AE8/AP8 --output outputs/ae8-current.json
python -m scripts.check_ae8_transport --output outputs/ae8-al.json outputs/ae8-current.json
```

<a id="erb-20261226"></a>

### AE8/AP8: peak search and contour audit, 26 December 2026

The current search follows the previous 5 × 5 path and a second path
starting with three 17 × 17 searches, then 5 × 5. Both halve the step nine
times. They choose directions independently but evaluate each angular pair
only once. The wider search alone could miss a previously found maximum.
No channel-specific parameters, map corrections or extra time weights.
Use the two repeat commands above; the peak rule in the spectrum metadata
is `periodic_local_maxima_5x5_plus_wide_v2`. A mixed pair of peak rules
is not an orbital resolution test.

On both grids for all three orbits, **all fluence arrays were identical**
to the 15 December run; no incident peak fell. The LEO AP8 MIN bin centred
on 17.782794 MeV now gives 12.90658777 cm⁻² s⁻¹ MeV⁻¹ on both grids.
The integral of a peak envelope is still not a simultaneous peak.

| Orbit | Max integral change at zero Al, % | Max integral change behind Al, % | Max single channel change at any depth, % | Nonzero integrals / 24 |
|---|---:|---:|---:|---:|
| LEO | 0.05718 | 0.05197 | 0.32257 | 22 |
| GEO | 0.00614 | 0.00356 | 0.00638 | 14 |
| HEO | 0.01637 | 0.12366 | 0.47737 | 22 |

Across 0, 0.01, 0.1, 1, 3 and 10 g/cm², 58 nonzero integral pairs
and 1502 nonzero channel pairs changed by less than 1%. No zero switches;
14 joint-zero integrals and 550 joint-zero channels were not scored. On LEO
the AP8 peak spectrum at 0.01 g/cm² is identical on the two grids.
The transport script takes the largest incident proton peak integral
in the input set (HEO, finer grid here) rather than a one-point template:
33 nonzero secondary bins at each positive depth, same response as
direct transport at 1e−10 relative tolerance. **Numerical sensitivity only**:
all cases have some map limitations, so `below_one_percent` is null
as a qualification verdict. Status remains **INCOMPLETE**.

**What a zero means.** Check [TRARA1 and TRARA2](https://github.com/PRBEM/IRBEM/blob/b33449232fffdf550a423e94878604bb0b0415b1/source/AE8_AP8.f#L626-L851)
at each energy threshold, not just the wrapper's L interval.
The 76 layers of the four original maps do not have a common contour.
For example, the last populated AP8 0.1 MeV row is L = 13516/2048.
Immediately above it a one-sided interpolation can still be positive.
Empty rows can also occur inside a map. The last encoded AE8 threshold
is 44799/6400 MeV: keep the original nominal 7 MeV edge but flag it.

- `radbelt_trace_support` describes coordinates. `radbelt_map_support`
  checks the paths at **both** edges of each native energy bin.
  `limited` records at least one special path; `unavailable` means no
  simultaneous coordinate coverage of the required states.
- `radbelt_pairs_*` counts position/bin pairs. Empty rows, one-sided
  intervals, contour exhaustion, log clipping, special energy handling,
  out-of-range energies, degenerate interpolation and missing traces can
  overlap. These are **not** fractions of missing flux. The audit never
  zeroes, fills or renormalizes a numerical contribution.
- `radbelt_regular_time_fractions` gives the time fraction per incident
  bin with ordinary interpolation in all required maps at the same point.
  For instance, on the finer GEO grid the AP8 joint coordinate fraction
  is 100%, but the first bin's regular fraction is 9.375%.
  `radbelt_edge_peak_bins_zero_based` lists positive channel maxima with
  no equal ordinary witness. The same source diagnostics accompany
  shielded products; indices do not refer to outgoing energies or LET.

**Independent low-L replay.** For each height below take 60 equatorial
geographic longitudes, spaced by 6°. Use JC60 (MIN) or GSFC70 (MAX),
keep coordinates within the AP8 wrapper limits and compare RADAR with
NASA RADBELT 0.1.8 `core.aep8` models 3/4 at the same integer TRARA
coordinates (floor L and max(1, B/B0) on the 1/2048 lattice).
Count positive differences Φ(>5) − Φ(>30) MeV, not positive individual
thresholds. The sign agreed at all 1542 retained positions; 18 positions
outside the L limits at 300 km were excluded, not counted as zeros.

| Height, km | 300 | 400 | 500 | 700 | 800 | 1000 | 1200 | 1400 | 1600 | 1800 | 2000 | 2400 | 2800 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AP8 MIN positive | 0/52 | 0 | 0 | 10 | 14 | 37 | 45 | 57 | 60 | 60 | 60 | 60 | 60 |
| AP8 MAX positive | 0/50 | 0 | 0 | 9 | 14 | 30 | 43 | 52 | 60 | 60 | 60 | 60 | 60 |

Through 2000 km all these positions have L < 1.5. There is no universal
L = 1.5 cutoff. This comparison checks map evaluation, not the historical
field or the radiation environment. A geographic ring is not an inclined orbit.

For comparison, repeat on the configured **400 km, 51.6°** ensemble of
192 × 144 points. RADAR and NASA agreed on the positive/zero classification
at all 27,161 + 27,092 admissible map positions. Among positions with
L < 1.5, 876/13,066 (MIN) and 730/12,937 (MAX) were positive. Over all L,
the known 5–30 MeV contributions divided by the **full** 27,648 positions
were 12.635923 and 2.594434 cm⁻² s⁻¹ in RADAR, versus 12.635922 and
2.594433 in NASA. These are separate map means, not mission fluxes.

<a id="kn2012"></a>

## AP8 + Kuznetsov and Nikolayeva: paired orbital calculation

29 December 2026. **Experimental, protons before Al.** Run the two
[comparison commands](../usage.md) on the same saved project. Unlike the
older table experiment below, the calculation uses the [authors' equations
(2), (5)–(8)](https://doi.org/10.1134/S0010952512010054), no OST proton
tables. The abstract (p. 13) specifies quiet conditions near solar minimum,
1.14 ≤ L ≤ 1.40, 0.03–140 MeV. The exponent branch on p. 19 extends to
L < 1.5; this does not extend the data coverage in the abstract. Use
`b_k = 0.023 / (L - 0.814)` as explicitly typeset in
[MPEI dissertation 368, p. 21, (1.18)](https://mpei.ru/diss/Lists/FilesDissertations/368-%D0%94%D0%B8%D1%81%D1%81%D0%B5%D1%80%D1%82%D0%B0%D1%86%D0%B8%D1%8F.pdf#page=21).
At L = 1.16 and E = 105 MeV the index is 2.44, not −19.64 as obtained
with a subtraction outside the fraction (nonintegrable at the loss cone).
Figure 4 is a visual check of the curves, not a numerical reference table.

The trial field uses IRBEM Lm, internal IGRF without an external field,
15 April 2005 UTC (midpoint convention for the observation month, **not**
an epoch prescribed by the authors). Use r = B_local / (30000 nT / L³).
Do not fold negative trial Lm or floor r. In each bin average the local
omnidirectional differential flux over energy. With μ the cosine of local
pitch, sin²(α₀) = (1−μ²)/r. Assuming axial symmetry and equal populations
in both directions, integrate the directional spectrum against 4π dμ from
0 to √max(0, 1−r sin²(α_c)). Independent adaptive quadrature in angle
and energy checks this calculation, including a 0.1° grazing interval.

**Engineering experiment, not part of the paper.** Only replace AP8MIN
at common valid points with r ≥ 1 and in whole AP8 channels from 0.1
through 125.892541 MeV. Preserve all other cells, including the bin crossing
140 MeV. Keep missing AP8 points unavailable; use the full orbit time
denominator. Use unchanged AP8MAX for the solar mixture; AE8 does not
enter this test. Peak = envelope of MIN channels, not a simultaneous
maximum. Nine rounds of shared periodic probes have no time weight.
The paired diagnostic does not use the production contour search or
equatorial ring shortcut. Its baseline is for within-pair comparison.

Circular LEO (400 km, 51.6°) and IN550 (550 km, 53°), argument 0°,
launch 2026, 5 years, mean cycle, AP8MAX weight 0.337188435. Dense grid
768 × 576. Δ = 100 (trial/AP8 − 1), **not** a measure of model accuracy.

| Orbit | Quantity | AP8, 0.1–300 MeV | Trial, 0.1–300 MeV | Δ | Δ, 10–100 MeV |
|---|---|---:|---:|---:|---:|
| LEO | Integral of peak envelope, cm⁻² s⁻¹ | 83264.73 | 83545.88 | +0.338% | +31.79% |
| LEO | Mission fluence, cm⁻² | 5.96900e10 | 6.38630e10 | +6.991% | +33.73% |
| IN550 | Integral of peak envelope, cm⁻² s⁻¹ | 226506.36 | 228048.80 | +0.681% | +67.98% |
| IN550 | Mission fluence, cm⁻² | 2.69276e11 | 2.91807e11 | +8.367% | +48.05% |

Across all 280 comparisons (two orbits × two variants × two modes × 35
channels) 384 × 288 versus dense, maximum change relative to dense
was 0.04944% or less. No zero transitions. The 19.95–25.12 MeV channel
alone gained 92.24% / 132.12% in fluence. The substituted time fractions
were 16.413% / 19.330%. AP8 out-of-domain or untraced time (MIN/MAX):
1.745% / 2.007% on LEO and 0% / 0.192% on IN550. These are partial
contributions, not proof of zero radiation on missing segments.

**Transition check.** On the 384 × 288 base grid only, select the replaced
positions with 1.395 ≤ trial L ≤ 1.400. Sum each local MIN density times
its bin width over 10–100 MeV, then average the same positions, including
numerical zeros. AP8 vs trial: 31.32 vs 48.09 cm⁻² s⁻¹ on LEO (243 points),
105.95 vs 212.63 on IN550 (232). These are band means near the edge,
not pointwise jump estimates. No validated rule joins the two fields and
spectra at the support boundaries. Do not silently taper, extrapolate
through L = 1.5 or advertise the paired result as a qualified third profile.

<a id="low-l-substitution"></a>

## Can a low-L proton substitution define a third model?

26 December 2026. **No production substitution.** This is a sensitivity
experiment with OST A.2.1 / A.2.2, not a reconstruction of the directional
Kuznetsov & Nikolayeva model described above. No change to either engineering
profile. Reproduce with the local RADBELT dependencies and fresh output paths:

```powershell
python -m scripts.check_ap8_low_l --refine-peaks --al --output outputs/low-l.json
python -m scripts.check_ap8_low_l --refine-peaks --al --double --output outputs/low-l-double.json
```

**Same numeric coordinates.** Take every OST proton row through L = 1.5
(67 MIN, 65 MAX). Compare the integral of the piecewise-linear differential
data against AP8 threshold differences at the ten OST energies, 0.2–300 MeV.
Of 1,188 bands, 970 are positive in both, 216 have numerical AP8 zeros
and positive OST values, and two have inverted AP8 thresholds (MAX).
Retain signed differences and both edge flags. At B/B0 = 1, MIN, 5–30 MeV,
OST gives 196,162.5 cm⁻² s⁻¹ at L = 1.5. AP8 at that L gives 332,364.2,
and 333,617.3 at the next map coordinate (3073/2048). A hard switch
would produce a **70.1%** jump, not evidence of a physical boundary.

**Same trajectory.** Circular 400 km, 51.6°, 2026, 5 years, historical
AP8 fields, not OST magnetic coordinates. Only substitute at 1.14 ≤ L ≤ 1.5
when the OST interpolation has local support without extrapolation, and only
for whole AP8 bins inside the tabulated range (first lower edge 0.25119 MeV).
Else retain AP8. Do not redistribute time weights. On 192 × 144 points,
the mask covers 298/7,317 MIN and 187/7,259 MAX positions in that L interval.
On 384 × 288 it covers 1,175/29,267 and 783/29,096. Position counts are
not flux fractions: the matched subset represents 29.23% and 9.96% of the
known AP8 contributions at L ≤ 1.5 for 5–30 MeV on the first grid.

Nine rounds of periodic peak search share the union of probes for all
four proton hypotheses (17,802 / 21,054 extra positions). Only AP8MIN
contributes to the peak, not necessarily at the same time in all channels.
The fluence is unchanged by probes and combines both solar states.
The following changes are relative to unmodified AP8 on the finer grid.
The linear case includes all supported replacements; the power-law case
changes only interpolation in energy. At each nonzero Al depth the secondary
response was checked against direct transport on the AP8 peak (33 positive
bins, relative tolerance 10⁻¹⁰).

| Al, g/cm² | Peak envelope integral, linear | Fluence, linear | Peak, power | Fluence, power |
|---:|---:|---:|---:|---:|
| 0 | +0.53% | +2.36% | +0.46% | +1.50% |
| 0.01 | +7.91% | +2.96% | +6.83% | +1.61% |
| 0.1 | +26.22% | +4.65% | +22.64% | +2.17% |
| 1 | +20.74% | −0.44% | +15.47% | −4.37% |
| 3 | 0.00% | −7.94% | 0.00% | −11.49% |
| 10 | 0.00% | −14.06% | 0.00% | −15.91% |

For AP8 and the linear substitution, doubling both grid axes changes
these absolute integrals by at most 0.274% relative to the finer grid.
Before Al the 25.12–31.62 MeV bin changes by factors of 3.217 (peak)
and 1.365 (fluence). Magnitude, sign and sensitivity to interpolation
matter; **neither agreement nor improved accuracy follows**. A third
model would need identified omnidirectional MIN/MAX data, a justified
domain and transition rule, and independent control values. Neither a
universal multiplier nor extending sparse coverage with zeros suffices.

## Three-model track comparison

12 December 2026. **Diagnostic, INCOMPLETE.** OST Appendix A v4 with its
own D.2.6 split, McIlwain v5 with historical fields, and local IRENE
1.58.001 [Mean](https://www.vdl.afrl.af.mil/programs/ae9ap9/modes.php).
Same geographic track, not identical magnetic fields or solar physics.
Ten consecutive revolutions, equal-time midpoints from 2026-01-01 UTC,
initial node longitude and argument of perigee 0°. LEO 400 km / 51.6°,
GEO 35786 km / 0°, HEO 500–39700 km / 63.4°. The five-year mean-cycle
mission sets the OST and v5 MAX weight (0.337188434696); IRENE has
no such weight. No duration or 4π factor. This is neither a five-year
ephemeris, a peak, nor a change to the default 48×36 ensemble.

Pre-shielding omnidirectional **contributions**, cm⁻² s⁻¹, in 0.2–300 MeV
for p and 0.16–6.5 MeV for e. Only positions supporting both OST states,
both v5 states within their L limits, and positive non-sentinel IRENE Lm.
Divide by the **original** position count throughout. The final column is
the share of IRENE's own valid band outside the OST two-state support,
not the percentage missing from OST. No gap filling.

| Orbit | Particle | Common / total | OST | AE8/AP8 v5 | AE9/AP9 | Outside OST pair |
|---|---|---:|---:|---:|---:|---:|
| LEO | p | 283 / 11200 | 277.95 | 65.25 | 35.05 | 56.845% |
| LEO | e | 552 / 11200 | 8950.04 | 5576.60 | 29306.62 | 25.040% |
| GEO | p | 22880 / 22880 | 1133934 | 1198819 | 849774 | 0% |
| GEO | e | 22880 / 22880 | 17147294 | 19239971 | 14583389 | 0% |
| HEO | p | 12904 / 14400 | 809831 | 857917 | 699442 | 0.034% |
| HEO | e | 13185 / 14400 | 9575802 | 10294678 | 9285629 | 0.040% |

Integrate the OST mean differential spectrum between its ten native nodes
(local power law, linear at a zero endpoint). For v5, evaluate RADAR's
integral maps **directly at those thresholds**, not an interpolation of
its regular bin centres. For IRENE use Integral output. Difference adjacent
thresholds after averaging. No extrapolation above the last edge. Mean
spectra with rising cumulative pairs are rejected, local v5 rises counted.
Zero bands do not have a normalized shape. All GEO AP8 positions are
beyond the last populated L row even though they pass the wrapper limits.
Agreement of masks or totals does not establish physical accuracy.

### Resolution and replay

Double steps per revolution: LEO 560→1120, GEO 1144→2288, HEO 720→1440.
For each model's **own available** contribution, relative to the finer
value, the OST band / largest positive channel change (%) was:

| Orbit | Protons | Electrons |
|---|---:|---:|
| LEO | 4.596 / 6.316 | 0.794 / 1.482 |
| GEO | <0.001 / <0.001 | <0.001 / <0.001 |
| HEO | 0.00019 / 17.742 | 0.00269 / 0.736 |

On HEO, OST 125–300 MeV changed from 0.43171 to 0.36666 cm⁻² s⁻¹.
Restricting to the three-way intersection increased that change to
20.82%. Outside the OST pair lies 22.13% of AP9's 12.5–300 MeV band
on the fine HEO track (14.74% on the coarse track, not converged),
despite only 0.034% for 0.2–300 MeV on the fine track. On LEO those shares are 63.94% and
56.84%. The time-support issue is energy dependent. Do not equate this
test to convergence of individual maxima or shielded spectra.

Use the optional v5 dependency above. Example for one grid:

```text
python -m scripts.check_erb_models --orbit LEO --steps 1120 --positions --output points.csv
python -m scripts.check_erb_models --orbit LEO --steps 1120 --irene EXPORTS --output audit.json
```

Between commands run local IRENE for AP9 and AE9 on the exported MJD,
GEO Cartesian km CSV, comma delimiter in and out. Use FluxType Integral,
FluxOut Mean, AdiabatOut true (90°) and output basenames AP9_out.txt and
AE9_out.txt. Energy thresholds in MeV: p 0.2,0.6,1.25,3,5,12.5,30,50,125,300;
e 0.16,0.35,0.6,0.9,1.5,2.5,3.5,4.5,5.5,6.5. Keep the four generated
`*_out_mean_flux.txt` and `*_out_adiabat.txt` files together. The script
only reads these exports. It checks row count, time, coordinates, units,
version, species, thresholds and monotonicity and records file hashes.
The JSON distinguishes `available`, `common89` (without OST restriction)
and `common` (all three). Each `bins` value is a channel integral. Index i
in `fraction9_outside_ost_pair_to_last_edge` runs from threshold i to
the last threshold, not just to i+1. A zero denominator yields null.

## Recheck of OST v3, 2026-12-12

**Decision: the 48×36 production grid is not converged; the adaptive
alternative remains diagnostic.** No default was switched. This is a
numerical check on the M × RAAN ensemble, not validation of the Appendix E.1
trajectory or approval of the [D.2.6 boundary convention](ost_appendix_d_magnetic_coordinates_audit.md).

Fixed inputs: 2026, 5 years, mean solar activity, Kp 3, q 0.1. Orbits:
400/400 km at 51.6°, 35786/35786 km at 0°, 500/39700 km at 63.4°.
One source evaluation provides both modes. Unshielded differential
spectra only; no energy interpolation, shielding or extrapolation added.
Strictly below 1% relative to the second result; both-zero pairs are
counted separately, changes in support fail. The four columns are absolute
percentage changes of conserved integrals, not individual flux values.

| Orbit | M × RAAN comparison | p peak | p fluence | e peak | e fluence | Failed nodes / 40 | Both zero |
|---|---|---:|---:|---:|---:|---:|---:|
| LEO | 48×36 → 96×72 | 0.212101 | 7.625639 | 7.572128 | 0.272373 | 26 | 2 |
| LEO | 96×72 → 192×144 | 1.130298 | 3.360264 | 0.694954 | 0.544025 | 18 | 2 |
| LEO | 192×144 → 384×288 | 1.331061 | 1.003473 | 1.062549 | 0.570900 | 15 | 2 |
| GEO | 48×36 → 96×72 | 0.025406 | 0.000039 | 0.003407 | <0.000001 | 0 | 18 |
| GEO | 96×72 → 192×144 | 0.000151 | 0.000050 | 0.001078 | <0.000001 | 0 | 18 |
| GEO | 192×144 → 384×288 | 0.000532 | 0.000093 | 0.000154 | <0.000001 | 0 | 18 |
| HEO | 48×36 → 96×72 | 0.665645 | 0.687442 | 10.108426 | 0.269820 | 19 | 1 |
| HEO | 96×72 → 192×144 | 3.444429 | 0.149087 | 0.025482 | 0.026729 | 13 | 1 |
| HEO | 192×144 → 384×288 | 0.404211 | 0.005862 | 0.004006 | 0.006209 | 10 | 0 |

This run reused even-index field and Appendix A samples across nested
uniform grids. All four spectra on both coarser grids agreed with the
independently saved v3 audit ordinates for each orbit (relative tolerance
1e-14). All 331,776 unique traces were valid. That does not imply full
table support. At 384×288 the shifted-dipole classifier selected inner/outer
points as follows: LEO 109970/622, GEO 0/110592, HEO 13435/97157.

### Optional bounded refinement

`OstErbModel(refinement=ErbRefinement())` uses version
`ost_appendix_a_v3_adaptive_v1`. Its 192×144 discovery grid, field samples
and subsequent evaluations are independent of the uniform reference run.
The mean uses a periodic area-weighted composite trapezoid on disjoint
cells. Each round splits up to 320 cells ranked by their maximum normalized
contribution across the 20 mean channels (absolute coarse/fine difference
plus 1% of local range, both area-weighted). Peak search follows up to four
initial local maxima per energy and new leaders, checking periodic 3×3
neighborhoods at halved spacing. Peak-only probes have no time weight.
Independent angular pairs are cached by integer lattice address.

Two successive rounds must change every node and both particle integrals
by less than 1% in both modes. The sum of absolute local mean differences
relative to each nonzero mean must also be below 0.25%. This indicator is
not a rigorous error bound. Missing traces or positive mean support observed
only by peak probes prevent a stability claim. Limits: 8 local rounds and
80,000 distinct points. Even a stable search is not proof of global coverage:
this bounded strategy does not enumerate every stencil transition or all
local maxima as proposed below. All products remain `INCOMPLETE`.

| Orbit | Compared to 384×288 | p peak | p fluence | e peak | e fluence | Failed nodes / 40 | Stop |
|---|---|---:|---:|---:|---:|---:|---|
| GEO | original 48×36 | 0.026089 | 0.000104 | 0.004639 | <0.000001 | 0 | fixed |
| GEO | 36597 points | 0.000320 | 0.004182 | 0.000019 | 0.000405 | 0 | two stable rounds |
| HEO | original 48×36 | 4.474836 | 0.531437 | 10.134932 | 0.236969 | 23 | fixed |
| HEO | 64156 points | 0.465333 | 0.038853 | 0.950100 | 0.006637 | 10 | round limit |
| LEO | original 48×36 | 2.653226 | 12.358430 | 9.189726 | 1.381164 | 32 | fixed |
| LEO | 64930 points | 0.145487 | 0.365209 | 0.392805 | 0.213348 | 5 | round limit |

Relative to the same 384×288 comparator, failed integrals decreased from
6/12 to 0/12 and failed energy nodes from 55/120 to 15/120. Of the 120
pairs, 20 were zero on both sides. A higher adaptive maximum is not in itself
an error of the adaptive method: the dense grid can still miss a peak.
Conversely, an apparently stable peak can depend on missing table support.

All 50 nonzero peak locations (LEO 19, GEO 11, HEO 20) were independently
re-evaluated with the scalar v3 field and table path. All reproduced exactly.
Eight surrounding probes at offsets 0 or ±360/(192×512)° in M and
0 or ±360/(144×512)° in RAAN increased the local maximum by at most
0.026% on LEO and 0.207% across all orbits. This is a local check only.
All ten LEO proton peaks exceed B/B0 coverage in one selected shell.
In particular, at 12.5–300 MeV the selected point has B/B0 ≈ 1.567019
versus a limit of 1.567 at L=1.3. All five failing LEO nodes are in this
group. The LEO maximum mean-error indicator remained 10.22%. Resolving
partial-stencil behavior and the mean residual is necessary before changing
the default. Do not silently extend the table or normalize by supported points.

For HEO the 125 MeV proton peak was zero at 48×36, 49.8159 at 96×72
and 384×288, and 50.1133 with refinement (cm⁻² s⁻¹ MeV⁻¹). Its adaptive
mission fluence is 5.21651e6 cm⁻² MeV⁻¹. The missed 96×72 point is
M=356.25°, RAAN=325°, L=1.40165, B/B0=1.43055, not near L=5.5.
At 6.5 MeV the HEO electron maximum is zero at 192×144, 0.135620 at
384×288 and 0.170157 at M=351.628418°, RAAN=350.830078°. Only one of
nine selected table entries is positive. The two-pass interpolation with
that entry (67.1) is tested independently; this does not establish the
normative validity of the [zero-node policy](ost_appendix_e_formula_audit.md).
The HEO maximum mean-error indicator remained 10.67% at 5.5 MeV electrons.

The numerical run preceded the additional check that a positive mean
seen only at a peak probe cannot justify a stable zero quadrature. This
check only vetoes an early stop; it does not change any sample or weight.
LEO and HEO exhausted the round limit. GEO's zero channels have no signal
in the sampled outer region. The report's `peak_support` records table
support separately from numerical agreement.

Reproduce with a new output path (expensive; uniform grids evaluated
individually, worker count applies to adaptive traces):

```text
python scripts/check_erb_sampling.py --workers 4 --output outputs/erb-check.json
```

## Paired Appendix A support and E.1 track checks (2026-12-12)

**Decision: the v3 ensemble and the time track are not interchangeable.
Neither zero filling nor dropping missing values is a verified boundary
condition. No default, input table or magnetic formula changed.** Same
inputs and unshielded energy nodes as above. Source: OST 134-1044-2007,
Appendix A and printed pp. 116–117, §§ E.1–E.5. Reproduce from the repo root:

```text
python -m scripts.check_erb_boundaries --grid 48 --workers 4 --output outputs/erb-48.json
python -m scripts.check_erb_boundaries --grid 384 --workers 4 --output outputs/erb-384.json
```

### Holding the trajectory fixed

v3 inserts a zero vector for a selected shell above its B/B0 limit.
This can also change the second interpolation from log to linear flux.
It is **not** equivalent to a printed zero: for example, the last A.2.1
row at L=1.3, B/B0=1.567 has a positive flux at all ten energies.

The diagnostic uses formula (E.2) with the bracketing conditions of § E.3.
An exact coordinate uses its own value. Otherwise require three nodes,
first along B/B0 on each shell, then in L. Keep the v3 triple when
possible, else try the other adjacent enclosing triple. No extrapolation,
rounding into the table or two-point replacement (notably A.1.2, L=11).
Exact lookup and preference among admissible triples are implementation
choices. The [printed-zero policy](ost_appendix_e_formula_audit.md) is unchanged.
All 1,394 table rows were recovered exactly. Independently counting **any**
three enclosing shells, including nonadjacent ones, gave no additional
usable positions on this matrix.

The partial statistic retains available terms of (E.5) separately for each
solar state (maximum weight 0.337188434696). The denominator in (E.3) is
the whole sampled time. Multiply only the mean by the five-year duration.
Compute each peak from available positions of its own table (p minimum,
e maximum). No contributing sample gives null, not an observed zero.
The values below are signed changes of trapezoidal integrals over the ten
energy nodes, 100 × (partial / v3 − 1), **not physical errors or bounds**.

| Orbit and geometry | p peak % | p fluence % | e peak % | e fluence % |
|---|---:|---:|---:|---:|
| LEO 48×36 | −79.561 | −78.829 | −5.917 | −49.352 |
| LEO 384×288 | −73.712 | −72.175 | 0 | −49.829 |
| LEO 10×184 | −75.758 | −75.671 | −26.079 | −58.966 |
| GEO all three | 0 | 0 | 0 | 0 |
| HEO 48×36 | −0.000006 | −0.00050 | 0 | +0.00158 |
| HEO 384×288 | 0 | −0.01242 | 0 | −0.00793 |
| HEO 10×720 | −0.00291 | −0.00252 | 0 | −0.01419 |

On the dense grid of 110,592 positions per orbit, the four usable counts
(p min/max, e min/max) were 5,623/4,899/9,044/11,890 on LEO, all positions
on GEO, and 99,542/99,485/103,676/102,439 on HEO. Only HEO benefited from
alternate triples (209/209/0/2,157). For p min on LEO, 23,416 positions
were below the L grid and 81,553 more lacked a local stencil. Thus a small
displacement near one LEO peak does not explain the entire sensitivity.

### Holding v3 interpolation fixed

Ten consecutive turns start at perigee, zero Earth-rotation phase and
ascending-node offset 0°. Use the geographic OST trace, including Earth
rotation and secular drift; take odd points of a double-resolution trace
to obtain time midpoints. The D.2.6 solver is unchanged. Round (E.1) upward;
for HEO use the semi-major axis for H + R, a study choice. The four results
are absolute percentages relative to the finer time track. The last column
counts changed support or ≥1% change at energy nodes.

| Orbit, steps per turn | p peak | p fluence | e peak | e fluence | Failed / 40 |
|---|---:|---:|---:|---:|---:|
| LEO 92 → 184 | 27.001 | 6.410 | 11.293 | 0.456 | 33 |
| GEO 572 → 1144 | 0.00007 | <0.00001 | 0.00001 | <0.00001 | 0 |
| HEO 360 → 720 | 0.227 | 0.011 | 0.080 | 0.011 | 16 |

Changing the initial node offset separately to 0°, 90°, 180° and 270°
at the base resolution is a **sensitivity test**, not a phase average.
On equatorial GEO the four proton fluence integrals span a factor of 3.71
despite the tiny step-size effect and full table coverage. The 384×288
ensemble differs from the fine zero-offset GEO track by 72.865% for the
proton peak and 10.145% for proton fluence. A single initial offset is not
a validated mission assumption. LEO and HEO additionally require time
resolution checks; small changes in HEO integrals can mask node failures.

The dense run reused saved magnetic coordinates and evaluated both table
rules anew. All 240 v3 ordinates on the two grids matched previous runs
at relative tolerance 2e−13. All 15 time tracks were independently rerun
from orbit inputs with identical spectra and coverage counts. The 398,400
sample visits include nested grids, not independent observations. Neither
this replay nor a small difference between partial statistics establishes
physical accuracy, validates the magnetic-region selector or permits release.

## Historical baseline and algorithm proposal

**Historical results:** the numerical tables below predate the 2026-10-02
`ost_appendix_a_v3` magnetic-coordinate correction. They used IGRF/D.32 for
all L and the earlier tracer. They are not acceptance evidence for v3, which
uses the required outer shifted-dipole branch. See
`ost_appendix_d_magnetic_coordinates_audit.md`; regenerate the ladders once
the magnetic-region selection and orbit-trajectory conventions are resolved.

This note records the Stage-4 diagnostic comparison of successive nested OST
ERB orbit grids and the localization of the observed failures.  It is a
convergence measurement, not a COSRAD gold baseline and not evidence that the
OST Appendix A source tables are valid outside their tabulated domain.

## Fixed calculation contract

- source model: `OstErbModel`, strict Appendix A interpolation;
- scenarios: the Stage-4 LEO, GEO and HEO definitions;
- mission: launch in 2026, five years, SEP probability 0.1 (the SEP input does
  not affect the ERB model);
- measured orbit-grid ladder: 48x36, 96x72 and 192x144, with every coarser
  grid exactly embedded in the next grid;
- products: proton and electron `MISSION_FLUENCE` and `MAXIMUM_FLUX` on-orbit
  differential spectra;
- integral comparison: `Spectrum1D.integral_conserved()`.  The ERB products are
  point-sample spectra, so this is trapezoidal integration over the unchanged
  normative Appendix A energy nodes;
- node comparison: the maximum relative change over all ten unchanged
  Appendix A energy nodes, reported together with the controlling energy and
  both ordinate values;
- relative change: `abs(refined - production) / abs(refined)`;
- Stage-4 acceptance threshold: strictly less than 1% for every required
  scalar result.

One cumulative-mode configuration was sufficient for each orbit because one
OST ERB model result contains mean, maximum and mission-total products.  No
second calculation was made merely to relabel the same source result as peak.

## First ladder result: 48x36 to 96x72 (2026-08-23)

| Orbit | Particle | Product | 48x36 | 96x72 | Relative change |
|---|---|---:|---:|---:|---:|
| LEO | proton | maximum flux, cm^-2 s^-1 | 7.996496682e5 | 8.011433461e5 | 0.186443% |
| LEO | proton | mission fluence, cm^-2 | 4.891673518e11 | 4.539859483e11 | **7.749448%** |
| LEO | electron | maximum flux, cm^-2 s^-1 | 4.179745341e6 | 4.525724707e6 | **7.644729%** |
| LEO | electron | mission fluence, cm^-2 | 9.977119373e12 | 1.004725737e13 | 0.698081% |
| GEO | proton | maximum flux, cm^-2 s^-1 | 4.687245210e6 | 4.687534634e6 | 0.006174% |
| GEO | proton | mission fluence, cm^-2 | 3.696620276e14 | 3.696723020e14 | 0.002779% |
| GEO | electron | maximum flux, cm^-2 s^-1 | 2.332148690e7 | 2.332287583e7 | 0.005955% |
| GEO | electron | mission fluence, cm^-2 | 3.185690121e15 | 3.185696839e15 | 0.000211% |
| HEO | proton | maximum flux, cm^-2 s^-1 | 1.354450369e7 | 1.375735394e7 | **1.547174%** |
| HEO | proton | mission fluence, cm^-2 | 3.039846362e14 | 3.022446769e14 | 0.575679% |
| HEO | electron | maximum flux, cm^-2 s^-1 | 3.572926319e7 | 4.009126895e7 | **10.880189%** |
| HEO | electron | mission fluence, cm^-2 | 1.906704542e15 | 1.912458392e15 | 0.300861% |

The production 48x36 grid therefore does **not** satisfy the Stage-4 1%
criterion.  The worst result is the HEO electron maximum-flux integral at
10.880189%.  GEO alone satisfies the criterion for all four required
products.

## Dimension-isolation diagnostic

Two mixed grids were also evaluated for the failed orbits.  These runs are
diagnostic only; the acceptance comparison remains 48x36 versus 96x72.

| Orbit/product | 48x36 | 96x36 | 48x72 | 96x72 |
|---|---:|---:|---:|---:|
| LEO proton mission fluence | 4.891673518e11 | 4.796652083e11 | 4.634360724e11 | 4.539859483e11 |
| LEO electron maximum flux | 4.179745341e6 | 4.221023203e6 | 4.503775819e6 | 4.525724707e6 |
| HEO proton maximum flux | 1.354450369e7 | 1.372492405e7 | 1.354477518e7 | 1.375735394e7 |
| HEO electron maximum flux | 3.572926319e7 | 3.584941204e7 | 3.574663276e7 | 4.009126895e7 |

For LEO proton fluence, both dimensions contribute materially.  The LEO
electron maximum is primarily sensitive to RAAN sampling.  The HEO proton
maximum is primarily sensitive to mean anomaly.  Most importantly, the HEO
electron maximum is found only when both dimensions are refined: neither
96x36 nor 48x72 exposes the 96x72 value.  Since the grids are nested, this
means a new odd-anomaly/odd-RAAN sample locates a stronger peak.

## Discontinuous-sampling risks

The strict OST table evaluator returns zero outside its L range and, for each
selected shell, above that shell's tabulated B/B0 range.  Uniform-grid means
can therefore change abruptly as samples cross a table boundary.  The
following diagnostic coverage fractions changed when the grid was doubled:

- LEO proton: L below table 20.6597% -> 21.1661%; B/B0 above the nearest shell
  69.0394% -> 68.9381%;
- LEO electron: L below table 28.2986% -> 28.0816%; B/B0 above the nearest
  shell 53.7037% -> 53.8918%;
- HEO proton: L below/above table 1.7940%/6.8866% -> 0.8970%/7.1904%, and
  B/B0 above the nearest shell 0.8102% -> 1.9965%;
- HEO electron: L below/above table 2.0833%/3.6458% -> 1.0272%/4.0075%, and
  B/B0 above the nearest shell 0% -> 1.1863%.

`MAXIMUM_FLUX` adds another non-smooth operation: it is the elementwise maximum
over sampled orbit points.  A nested refinement can only retain or increase
that spectrum, but it can reveal a previously missed narrow maximum.  The HEO
electron result demonstrates that risk directly.  Consequently, convergence
of each dimension in isolation is not sufficient.

## Required second ladder: 96x72 to 192x144

The second ladder was run sequentially for LEO and HEO, without competing
heavy processes.  Relative change is always
`abs(value_192x144 - value_96x72) / abs(value_192x144)`.  A value equal to 1%
would fail because the acceptance threshold is strictly less than 1%.

### Conserved integrals

| Orbit | Particle | Product | 96x72 | 192x144 | Relative change | Result |
|---|---|---|---:|---:|---:|---|
| LEO | proton | maximum flux, cm^-2 s^-1 | 8.011433461e5 | 8.095020111e5 | **1.032569%** | FAIL |
| LEO | proton | mission fluence, cm^-2 | 4.539859483e11 | 4.432816637e11 | **2.414782%** | FAIL |
| LEO | electron | maximum flux, cm^-2 s^-1 | 4.525724707e6 | 4.560787988e6 | 0.768799% | PASS |
| LEO | electron | mission fluence, cm^-2 | 1.004725737e13 | 1.010363335e13 | 0.557977% | PASS |
| HEO | proton | maximum flux, cm^-2 s^-1 | 1.375735394e7 | 1.427748646e7 | **3.643026%** | FAIL |
| HEO | proton | mission fluence, cm^-2 | 3.022446769e14 | 3.027356387e14 | 0.162175% | PASS |
| HEO | electron | maximum flux, cm^-2 s^-1 | 4.009126895e7 | 4.010120395e7 | 0.024775% | PASS |
| HEO | electron | mission fluence, cm^-2 | 1.912458392e15 | 1.911976419e15 | 0.025208% | PASS |

The integral criterion alone would pass six of eight spectra.  It is not a
sufficient ERB convergence criterion.

### Maximum change at an energy node

The ordinate units are cm^-2 s^-1 MeV^-1 for maximum flux and cm^-2 MeV^-1
for mission fluence.

| Orbit | Particle | Product | Energy, MeV | 96x72 ordinate | 192x144 ordinate | Maximum node change | Result |
|---|---|---|---:|---:|---:|---:|---|
| LEO | proton | maximum flux | 300 | 7.503306243e-1 | 8.414133080e-1 | **10.824964%** | FAIL |
| LEO | proton | mission fluence | 0.2 | 1.507007172e12 | 1.458406662e12 | **3.332439%** | FAIL |
| LEO | electron | maximum flux | 4.5 | 5.005737801e2 | 5.117973767e2 | **2.192977%** | FAIL |
| LEO | electron | mission fluence | 1.5 | 1.179416281e11 | 1.199276077e11 | **1.655982%** | FAIL |
| HEO | proton | maximum flux | 5 | 5.697855801e3 | 9.214623445e3 | **38.165072%** | FAIL |
| HEO | proton | mission fluence | 300 | 1.162009007e6 | 6.434191718e5 | **80.599065%** | FAIL |
| HEO | electron | maximum flux | 5.5 | 1.421181330e2 | 1.896391874e2 | **25.058668%** | FAIL |
| HEO | electron | mission fluence | 6.5 | 1.219262223e4 | 1.675711913e5 | **92.723915%** | FAIL |

All eight required spectra fail when every energy node is checked.  The large
HEO relative changes occur in the high-energy tail for the mission spectra,
but they are not numerical division by exact zero: both compared ordinates are
finite and positive.  The strict all-node criterion must therefore not be
replaced by the integral criterion.

## Failure localization on the 192x144 grid

For a nested grid, the 96x72 samples are precisely the even-anomaly,
even-RAAN (`EE`) subset of the 192x144 samples.  `EO`, `OE` and `OO` denote
the three inserted midpoint classes.  Reconstructing the model from the four
classes reproduced both preceding calculations.

### Mission-mean branch

The table below uses the energy node with the largest nodewise change.  Each
parity class contains 6912 valid magnetic-field samples.  `Nonzero EE/EO/OE/OO`
counts samples for which the strict OST table evaluation is nonzero.  Support
edges count periodic neighbouring pairs that change between zero and nonzero.

| Orbit | Particle | Energy, MeV | Mean node change | Nonzero EE/EO/OE/OO | Support edges M/RAAN |
|---|---|---:|---:|---:|---:|
| LEO | proton | 0.2 | 3.332439% | 608 / 614 / 621 / 614 | 990 / 730 |
| LEO | electron | 1.5 | 1.655982% | 1326 / 1305 / 1332 / 1301 | 1220 / 628 |
| HEO | proton | 300 | 80.599065% | 26 / 27 / 35 / 35 | 118 / 16 |
| HEO | electron | 6.5 | 92.723915% | 1 / 2 / 10 / 10 | 46 / 4 |

The HEO proton parity means at 300 MeV are respectively
7.364368691e-3, 7.361630042e-3, 8.192249280e-4 and 7.657549125e-4
cm^-2 s^-1 MeV^-1.  The HEO electron parity means at 6.5 MeV are
7.727217675e-5, 8.925424202e-5, 2.038999175e-3 and 2.042482908e-3
cm^-2 s^-1 MeV^-1.  These class-to-class differences show aliasing at narrow
table-support regions; simply averaging more unweighted points is not a
reliable error estimator.

### Maximum branch

| Orbit | Particle | Energy, MeV | 192x144 peak M/RAAN, deg | New-point class | Samples >=90% of peak | Locally refined peak | Change from 192x144 |
|---|---|---:|---:|---:|---:|---:|---:|
| LEO | proton | 300 | 320.625 / 347.5 | OO | 5 | 8.868796401e-1 | **5.126550%** |
| LEO | electron | 4.5 | 266.25 / 137.5 | EO | 14 | 5.196511634e2 | **1.511357%** |
| HEO | proton | 5 | 354.375 / 355.0 | OE | 4 | 1.004186673e4 | **8.237943%** |
| HEO | electron | 5.5 | 350.625 / 20.0 | OE | 6 | 1.955420260e2 | **3.018706%** |

The local check evaluated a 33x33 patch around each 192x144 maximum.  Its
virtual spacing was 0.234375 degrees in mean anomaly and 0.3125 degrees in
RAAN (one eighth of the 192x144 spacing), with half-widths 3.75 and 5 degrees.
The reported local change uses `abs(local - value_192x144) / abs(local)`.
The locally refined peak coordinates were 317.8125/345.3125 degrees (LEO
proton), 268.59375/132.8125 degrees (LEO electron),
354.140625/351.25 degrees (HEO proton), and 350.390625/16.5625 degrees (HEO
electron).  These patches are lower-bound failure diagnostics, not claims that
the local maxima themselves are converged.  Thus 192x144 is not a justified
production replacement: all four locally inspected maximum nodes still
increase by more than 1%.

## Recommended adaptive orbit algorithm

Mean spectra and maximum spectra require different numerical operators.  They
must no longer be produced by one undifferentiated flat-sample reduction.

### Mission mean: periodic adaptive cell quadrature

1. Treat mean anomaly and RAAN as two periodic integration axes on
   `[0, 2*pi) x [0, 2*pi)`.  Mean anomaly remains the time-uniform coordinate;
   every leaf-cell weight is its angular area divided by `4*pi^2`, and all leaf
   weights must sum to one.
2. Seed a 96x72 periodic rectangular cell mesh whose vertices are the current
   uniform samples, and cache each unique orbit point, magnetic trace,
   table-support signature and flux vector.  Use the tensor trapezoidal cell
   estimate `cell_area * sum(four_corner_vectors) / 4`.  Evaluate the nested
   mid-edge and centre points needed to split a parent into four children; the
   four-child estimate is the sum of the same area-weighted rule on them.
3. Refine a cell when any particle/energy node changes support status, changes
   the selected OST interpolation stencil, or when the vector difference
   between the parent estimate and the sum of its four child estimates exceeds
   its allocated error budget.  Strict zero outside table support is retained;
   no interpolation or extrapolation is performed across that boundary.
4. Sum absolute cell error estimates per particle and energy node.  Continue
   until the estimated relative error is below 0.25% at every nonzero node and
   a complete successive adaptive level changes every spectral node and
   `integral_conserved()` by strictly less than 1%.  Require two consecutive
   passing levels to guard against the parity cancellation observed here.
5. If the maximum depth or point budget is reached first, return an explicit
   `INCOMPLETE` result.  Exact zero on both levels is a pass; zero on only one
   level is a failure and must not be hidden by an absolute tolerance.

### Maximum flux: periodic adaptive extremum search

`MAXIMUM_FLUX` is not an integral and must not use the mean-spectrum
quadrature weights.

1. Use the global nested 96x72 to 192x144 evaluation as the discovery level.
   For every particle and every Appendix A energy node, retain all periodic
   cells containing a local maximum, a support/stencil transition, or a large
   centre/edge-to-corner rise.  Include neighbouring cells so a peak on a cell
   boundary cannot be discarded.
2. Recursively quarter those candidate cells, reusing the same magnetic-trace
   cache.  Track the componentwise maximum and its mean anomaly, RAAN, L shell,
   B/B0 and refinement depth separately for every energy node.
3. Stop only after the maximum at every node changes by strictly less than 1%
   for two consecutive refinement levels and the conserved integral of the
   resulting maximum spectrum also changes by strictly less than 1%.
4. Before normative release, validate candidate selection against at least one
   global 384x288 reference run for LEO, GEO and HEO.  Until that guard shows
   that no off-candidate peak is missed, adaptive maximum results remain
   diagnostic or `INCOMPLETE`.

This split algorithm is safer and usually cheaper than selecting a fixed
global 384x288 production grid.  The present data do not authorize a new fixed
sampling constant.

## Required implementation metadata and tests

Each result must record, at minimum:

- algorithm/version separately for mean quadrature and maximum search;
- seed grid, periodic-axis policy, coordinate weighting and strict OST
  interpolation mode;
- unique traced points, accepted leaf cells, refinement levels, maximum depth
  and minimum angular cell sizes;
- counts of support-boundary, interpolation-stencil and peak-candidate cells;
- per-particle/per-energy error estimates and successive-level changes;
- for every maximum node, peak M, RAAN, L, B/B0 and search depth;
- convergence threshold, the fact that it is strict, final convergence status,
  point/depth budget and any `INCOMPLETE` reason.

Focused tests must cover periodic wrapping, leaf-weight conservation, trace
cache identity, exact strict-support zeros, a synthetic discontinuous mean
integrand, a synthetic narrow off-grid maximum, and all-node plus conserved-
integral convergence.  The Stage-4 LEO/GEO/HEO matrix remains a mandatory
numerical validation, not an ordinary fast unit test.

## Runtime and disposition

The earlier 48x36 plus 96x72 pair took about 49 seconds for GEO and 66 seconds
for LEO.  Its HEO process ran under CPU contention and reported approximately
160 seconds, so those older numbers are retained only as historical context.

The sequential 96x72 plus 192x144 measurements used for the present decision
took:

- LEO: 48.783964 s plus 193.596556 s = 242.380519 s;
- HEO: 122.998920 s plus 494.400209 s = 617.399129 s;
- required pair total: 859.779649 s (14 min 19.780 s).

The separate 192x144 localization took 198.930643 s for LEO and 483.903016 s
for HEO.  The four local 33x33 peak patches took another 23.704446 s and
26.670217 s.  All runs were sequential; the total diagnostic wall time was
1592.987971 s (26 min 32.988 s).

No production sampling constant or ERB physics code is changed by this
measurement.  The 96x72 seed fails, 192x144 is still locally unconverged for
maximum flux, and no passing regression is added for the violated criterion.
The next production change should implement and validate the two adaptive
operators above; until then the ERB Stage-4 spectral convergence gate remains
open.

<a id="ae8-stage43"></a>

### Step 4.3 — reusing the AE8/AP8 grid pair at `896e3ca`

The [26 December v2 comparison](#erb-20261226) still applies to the
engineering model `ae8_ap8_radbelt_mcilwain_v5`. The McIlwain solver, orbit
weights, peak search, RADBELT interpolation and four maps are unchanged
since `0e31610`. The current transport reader matched the three local
`ae8_audit_1226_v2_{LEO,GEO,HEO}.json` files to the reference missions
(2026, 5 years), native bin edges, units and model. All three SHA-256
digests match the keys in `ae8_al_audit_1226_v2.json` (SHA-256
`3d622ec780bc27d878d41bfbcd8942a23beccd373b0a0b0c64c42aae423f6d3e`);
the CATIMA proton table identity also matches. This is a replay of saved
spectra, not a second run of all orbital traces.

All four RADBELT 0.1.8 map digests match the
[resource manifest](../../src/radar/data/normative/integrity_manifest.json).
The local SpacePy 0.8.0 library loaded by IRBEM (`libirbem.dll.a`, SHA-256
`2b453e2fe1aeec21e53dc5686d9b8f21ca827007ec53f980b93784edf18dd417`)
matches its installed `RECORD`. The saved runs identify the version only,
so historical binary identity is not proven. AE8 MIN/MAX and AP8 MIN use
Jensen–Cain 1960; AP8 MAX uses GSFC 12/66 extrapolated to 1970. No external
field or OST L = 5.5 switch is used.

Both axes double from 192 × 144 (LEO/HEO) or 48 × 36 (GEO). Circular
orbits have equal time weights; HEO uses elapsed Kepler time between true
anomaly cell boundaries (positive weights summing to 1 on each grid).
The mean keeps the full denominator, including unsupported samples.
The nine-round peak search probes AP8 MIN and AE8 MAX independently of
time integration. Compared with 15 December, all 12 fluence arrays are
identical and no incident peak decreased. The finer LEO proton bin at
17.782794 MeV rose from 12.76310746 to 12.90658777, matching the coarse
grid: the former 1.124% excursion was a missed peak, not a time-weight error.

Maximum absolute changes relative to the finer grid over all six depths:

| Orbit | Scored integrals per mode | Peak integral, % | Fluence integral, % | Peak bin, % | Fluence bin, % |
|---|---:|---:|---:|---:|---:|
| LEO | 11/12 | 0.02487 | 0.05718 | 0.04646 | 0.32257 |
| GEO | 7/12 | 0 | 0.00614 | 0 | 0.00638 |
| HEO | 11/12 | 0.00539 | 0.12366 | 0.03153 | 0.47737 |

Replaying the electron transport at every depth traces the largest LEO
and HEO differences to the **incident** 6.295–7 MeV bin. At 3 g/cm² the
1.774 MeV LEO and 2.233 MeV HEO bins sample only that last bin within
support; the same relative differences are present before shielding.
The nominal 7 MeV edge is already flagged by the map audit. Direct proton
transport also reproduced the largest integral change (HEO fluence at
10 g/cm²: 568303535.07 versus 567601653.16 cm⁻²).

**Numerical criterion met, coverage INCOMPLETE.** Each mode has 29 scored
integrals and 751 scored bins, all below 1%, with no zero transitions.
The 7 joint-zero integrals per mode are electrons at 10 g/cm² on all
orbits (7 MeV range 4.242 g/cm²) and GEO protons at 0.1, 1, 3 and 10
g/cm² (last positive bin ends at 1.995 MeV, range 0.0113 g/cm²).
These and 275 joint-zero bins per mode are unscored. They describe the
available spectra only, not evidence that missing map contributions are
physically zero. No qualification verdict or normative export follows.
