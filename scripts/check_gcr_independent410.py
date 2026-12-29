"""Recompute the 2026–2035 external OST GCR source, without transport or archives.

python -B -m scripts.check_gcr_independent410
M1 supplies the separate Appendix V transcription and scalar rigidity-density
calculation. Here the comparison is to the *actual* month-by-charge histories
handed to orbital access, including the 25 -> 26 cycle transition. The final
Fe/Ni check integrates V.10 analytically under the Q=Z engineering assumption.
"""

from math import exp, fsum, isclose, sqrt

from radar.core.project import MissionConfig
from radar.core.types import AngularBasis, SolarActivityLevel, SpectrumQuantity
from radar.core.units import Unit
from radar.gcr.charge import TimeResolvedGcrProduct
from radar.gcr.model import GcrModelInput, OstGcrModel
from radar.solar_activity.model import build_mission_solar_activity
from radar.solar_activity.ost import ost_wolf_number_cycle_table
from scripts.check_ost_gcr_m1 import AKL, CYCLES, IONS, Stats, check_tables, reference

LEVEL = SolarActivityLevel.MEAN
GRID = (
    1.0,
    2.0,
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
    250.0,
    500.0,
    1000.0,
    2500.0,
    10_000.0,
    50_000.0,
    100_000.0,
)


def report_nek(z: int, peak: tuple[float, ...], nek_at_peak: list[float]) -> None:
    # For 6 <= Z <= 28 and E >= 1, d ln(NEK) / d W = bc + bg ln(E) > 0.
    # Hence max W gives the pointwise NEK peak, not necessarily the total peak.
    w = max(CYCLES[LEVEL])
    c = 2.3e-4 * exp(0.0164 * exp(0.05 * z) * w - 0.18 * z)
    gamma = 2.47 + 0.17 * sqrt(z) - (0.016 - 0.03 / sqrt(z)) * w
    integral = c * (1 - 100_000 ** (1 - gamma)) / (gamma - 1)
    lower = c * (1 - 10 ** (1 - gamma)) / (gamma - 1)
    print(
        f"Z={z} W={w} NEK={c:.10g} E^(-{gamma:.10g}), integral 1..1e5={integral:.10g},"
        f" share 1..10={lower / integral:.6%}"
    )
    for e, value, simultaneous in zip(GRID, peak, nek_at_peak, strict=True):
        bound = c * e ** (-gamma)
        if value < bound and not isclose(value, bound, rel_tol=3e-13):
            raise ValueError(f"Z={z} E={e}: peak below its NEK lower bound")
        if e in (1.0, 10.0, 100.0, 1000.0, 100_000.0):
            print(
                f"  E={e:g} total peak={value:.10g} NEK peak / total peak={bound / value:.6%}"
                f" NEK at first total peak / total peak={simultaneous / value:.6%}"
            )


def main() -> None:
    check_tables()
    mission = MissionConfig(launch_year=2026, lifetime_years=10, solar_activity_level=LEVEL)
    solar = build_mission_solar_activity(
        mission, ost_wolf_number_cycle_table(LEVEL), 2020, reference_cycle_number=25
    )
    if solar.cycle_table_wolf_numbers != CYCLES[LEVEL]:
        raise ValueError("G.1 calendar does not match the printed mean cycle")
    result = OstGcrModel(energy_grid_mev_per_nucleon=GRID).calculate(GcrModelInput(mission, solar))
    stats = {k: Stats() for k in ("main+nek", "akl", "peak", "fluence")}
    peaks = (
        x
        for x in result.products
        if x.spectrum.quantity is SpectrumQuantity.MAXIMUM_DIFFERENTIAL_FLUX
    )
    fluences = (
        x for x in result.products if x.spectrum.quantity is SpectrumQuantity.DIFFERENTIAL_FLUENCE
    )
    for ion, peak, fluence in zip(IONS, peaks, fluences, strict=True):
        x_unit = Unit.MEV if ion.z == 1 else Unit.MEV_PER_NUCLEON
        rate = Unit.DIFFERENTIAL_FLUX if ion.z == 1 else Unit.DIFFERENTIAL_FLUX_PER_NUCLEON_ENERGY
        count = (
            Unit.DIFFERENTIAL_FLUENCE
            if ion.z == 1
            else Unit.DIFFERENTIAL_FLUENCE_PER_NUCLEON_ENERGY
        )
        for product, unit in ((peak, rate), (fluence, count)):
            if not isinstance(product, TimeResolvedGcrProduct) or product.symbol != ion.symbol:
                raise ValueError(f"{ion.symbol}: wrong or missing charge history")
            s = product.spectrum
            if (
                product.grid != GRID
                or len(product.bins) != 120
                or product.bin_seconds != 2_629_800
                or s.angular_basis is not AngularBasis.OMNIDIRECTIONAL_4PI
                or s.x_unit is not x_unit
                or s.y_unit is not unit
            ):
                raise ValueError(f"{ion.symbol}: wrong calendar, units or grid")
        if peak.bins != fluence.bins:
            raise ValueError(f"{ion.symbol}: different histories for peak and fluence")
        nek_at_peak = []
        for j, e in enumerate(GRID):
            samples = []
            for month, row in enumerate(peak.bins):
                cycle, m = divmod(72 + month, 132)  # Jan 2026 = month 72 of cycle 25
                ref = reference(ion, e, m, 25 + cycle, LEVEL)
                samples.append(ref)
                case = (ion.symbol, e, month)
                if bool(row.akl) != (ion.z in AKL):
                    raise ValueError(f"Wrong AKL roster: {case}")
                stats["main+nek"].add(row.main_and_nek[j], ref.main + ref.nek, case)
                if row.akl:
                    stats["akl"].add(row.akl[j], ref.akl, case)
            maximum = max(samples, key=lambda x: x.total)
            nek_at_peak.append(maximum.nek)
            expected = fsum(x.total for x in samples) * 2_629_800
            stats["peak"].add(peak.spectrum.y[j], maximum.total, (ion.symbol, e, "peak"))
            stats["fluence"].add(fluence.spectrum.y[j], expected, (ion.symbol, e, "fluence"))
        if ion.z in (26, 28):
            report_nek(ion.z, peak.spectrum.y, nek_at_peak)
    for key, summary in stats.items():
        print(key, summary)


if __name__ == "__main__":
    main()
