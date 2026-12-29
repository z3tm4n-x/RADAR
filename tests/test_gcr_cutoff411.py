"""No archived spectra, orbital runs or external runtimes required."""

import numpy as np
import pytest

from scripts import check_gcr_cutoff411 as audit


@pytest.mark.parametrize("spacing", ["log", "cosine"])
def test_nested_subdivision_preserves_endpoints_and_linear_area(spacing):
    lo = np.array([3., 10.])
    hi = np.array([5., 20.])
    grid = audit.nodes_for_bands(lo, hi, spacing)
    assert np.array_equal(grid[:, 0], lo)
    assert np.array_equal(grid[:, -1], hi)
    result = audit.integrate(grid, 1 + grid)
    expected = (hi - lo) * (1 + (lo + hi) / 2)
    assert np.allclose(result, expected[:, None], rtol=2e-15, atol=0)


def test_late_opening_in_a_band_needs_interior_samples():
    grid = audit.nodes_for_bands(np.array([1.]), np.array([2.]), "cosine")
    rates = np.maximum(0., grid - 1.99)
    areas = audit.integrate(grid, rates)[0]
    exact = 0.01**2 / 2
    assert areas[0] == pytest.approx(100 * exact)
    assert areas[-1] == pytest.approx(exact, rel=0.001)
    assert areas[audit.LEVELS.index(512)] == pytest.approx(exact, rel=0.01)


def test_stop_rule_never_reads_reference_or_calls_a_limit_convergence():
    areas = np.arange(1., len(audit.LEVELS) + 1)
    areas[-2:] = areas[-3]
    assert audit.choose(areas) == (audit.LEVELS.index(512), False)
    areas[2:4] = areas[1]
    assert audit.choose(areas) == (3, True)
    areas[1] = 100
    assert audit.choose(areas)[1] is False


@pytest.mark.parametrize("invalid", ["nan", "negative", "duplicate", "zero"])
def test_bad_inputs_do_not_pass_as_small_relative_errors(invalid):
    x = audit.nodes_for_bands(np.array([1.]), np.array([2.]), "log")
    y = np.ones_like(x)
    if invalid == "duplicate":
        x[0, 5] = x[0, 4]
    elif invalid == "zero":
        y.fill(0.)
    else:
        y[0, 2] = np.nan if invalid == "nan" else -1e-32
    with pytest.raises(ValueError):
        audit.integrate(x, y)


def test_flags_keep_both_modes_but_reject_duplicates(tmp_path):
    p = tmp_path / "bands.csv"
    header = "run;mode;z;lo;hi\n"
    row = "EQ1600;peak;7;3000;3200\n"
    p.write_text(header + row + row.replace("peak", "fluence"), encoding="utf-8-sig")
    assert len(audit.read_flags(p)["EQ1600"][7, 3000, 3200]) == 2
    p.write_text(header + row * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        audit.read_flags(p)


def test_second_reference_is_only_for_uncertain_windows(monkeypatch):
    def samples(run, groups, saved, spacing, levels=audit.LEVELS):
        for z, lo, hi in groups:
            if levels == audit.DEEP_LEVELS:
                assert spacing == "log" and z == 7
                yield dict(z=z, mode="peak", lo=lo, hi=hi, n32768=9., n16384=8.)
            else:
                yield dict(z=z, mode="peak", lo=lo, hi=hi, n1=30., n512=10., n1024=10.,
                           n2048=10., selected=10., stable=z != 7)

    monkeypatch.setattr(audit, "scan", samples)
    rows = list(audit.compare("EQ1600", {(7, 1, 2): [], (8, 1, 2): []}, {}))
    assert rows[0]["reference_grid"] == "log32768"
    assert rows[0]["selected_error"] == pytest.approx(1/9)
    assert rows[0]["reference_change"] == pytest.approx(1/9)
    assert rows[1]["reference_grid"] == "cosine2048"
    assert rows[1]["selected_error"] == 0.


def test_time_check_keeps_closed_band_and_does_not_invent_full_time_weight(monkeypatch):
    ion = next(i for i in audit.source.IONS if i.z == 7)

    def samples(run, groups, saved, spacing, panels, steps, hours):
        x = audit.nodes_for_bands(np.array([1.]), np.array([3.]), spacing, panels)
        yield ion, "peak", None, x, np.full_like(x, 0. if hours == 24 else 2.)
        yield ion, "fluence", None, x, np.ones_like(x)

    monkeypatch.setattr(audit, "reconstruct", samples)
    row, = audit.time_check("EQ1600", {(7, 1, 3): [{"mode": "peak"}]}, {})
    assert row["s120_h24"] == row["s240_h24"] == 0
    assert row["s120_h48"] == row["s240_h48"] == row["s240_h96"] == 4


def test_reconstruction_uses_both_charges_before_peak_and_time_sum(monkeypatch):
    ion = next(i for i in audit.source.IONS if i.z == 7)
    x = np.array([1., 1.1])
    groups = {(ion.z, *x): [{"mode": "peak"}, {"mode": "fluence"}]}
    saved = {(ion.z, "peak"): (x, np.ones_like(x))}

    def trajectory(orbit, nodes, steps, hours, *, months, uniform_only):
        assert steps == 120 and hours == 24 and months == 12 and uniform_only
        access = np.zeros((months, len(nodes)))
        access[0] = 0.5
        access[1, nodes > 0.25] = 1.
        return {"uniform": access}

    def history(ion, grid, year, years):
        rates = np.ones((12, len(grid)))
        return rates, 2 * rates, 5 * rates

    monkeypatch.setattr(audit.source, "trajectory", trajectory)
    monkeypatch.setattr(audit.source, "history", history)
    peak, fluence = audit.reconstruct("EQ1600", groups, saved, "cosine", 8)
    # Month 1: 0.5*(1+2+5)=4; month 2: only singly charged nitrogen, 5.
    assert np.all(peak[-1] == 5.)
    assert np.all(fluence[-1] == 9 * audit.source.MONTH)
