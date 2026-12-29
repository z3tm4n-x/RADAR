"""Independent area, closure and rejected-evidence examples for the ion audit."""

import pytest

from radar.output_tables import OutputTableColumn, OutputTableKind, output_table_from_rows
from scripts.check_ion_balances import Curve, balance, check_sum, integrate, number


@pytest.mark.parametrize("incident", [True, False])
def test_unequal_widths_and_endpoints(incident):
    meta = {"ordinate_basis": "point_sample"} if incident else {
        "ordinate_basis": "bin_average", "bin_edges": "[0,1,5,8]",
    }
    table = output_table_from_rows(
        table_id="ion", title="test", kind=OutputTableKind.SPECTRUM,
        columns=(OutputTableColumn("x", "E", "MeV/nucleon"),
                 OutputTableColumn("value", "F", "cm^-2 (MeV/nucleon)^-1")),
        rows=({"x": 0.5, "value": 4.}, {"x": 3., "value": 1.}, {"x": 6.5, "value": 3.}),
        metadata=meta,
    )
    curve = integrate(table, incident=incident, let=False, peak=False)
    assert curve.counts == ((6.25, 7.) if incident else (4., 4., 9.))
    with pytest.raises(ValueError):
        integrate(table, incident=incident, let=False, peak=True)


def test_energy_and_let_have_distinct_out_of_window_counts():
    row = {
        "source_integral": 10., "represented_integral": 5., "mapped_let_integral": 4.,
        "supported_exit_integral": 7., "outside_al_domain_integral": 1.,
        "unresolved_low_residual_integral": 2., "below_output_window_integral": 1.,
        "above_output_window_integral": 1., "below_let_window_integral": 1.,
        "above_let_window_integral": 0., "outside_si_domain_integral": 2.,
    }
    curves = [Curve((0., 1.), (n,)) for n in (10., 5., 4.)]
    assert balance(row, *curves, "Z=6") == 0.
    for key in row:
        with pytest.raises(ValueError, match="Z=6"):
            balance({**row, key: row[key] + 1.}, *curves, "Z=6")


def test_sum_rejects_missing_ion_shifted_bin_and_same_area_wrong_shape():
    total = Curve((0., 1., 2.), (3., 0.))
    first = Curve(total.edges, (1., 0.))
    assert check_sum(total, [first, Curve(total.edges, (2., 0.))], "sum") == (0., 2, 1)
    for parts in ([first], [first, Curve((0., 1., 3.), (2., 0.))], [first, Curve(total.edges, (1., 1.))]):
        with pytest.raises(ValueError):
            check_sum(total, parts, "sum")


@pytest.mark.parametrize("value", [None, False, "0", -1, float("inf"), float("nan")])
def test_missing_count_is_not_a_zero(value):
    with pytest.raises(ValueError):
        number(value)
