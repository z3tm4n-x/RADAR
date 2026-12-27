"""Independent of the private COSRAD files."""

import numpy as np
import pytest

from scripts.check_sep_cosrad46 import (
    ENERGY,
    Q,
    _effective_log_n,
    _expected,
    _external,
    _slopes,
    _source,
)


@pytest.mark.parametrize(("start", "count"), [(1, 96.1146), (7, 81.0162)])
@pytest.mark.parametrize("q", [0.01, 0.1])
def test_external_protons_in_10_year_cases(start: int, count: float, q: float) -> None:
    assert _expected(start) == pytest.approx(count, rel=1e-14)
    fn, fx = _source(start, q, count, "HEO")
    # B.1 at exactly 10 MeV, below all knees in these scenarios. Peak includes 4 pi.
    expected = {
        (1, 0.01): (1.990807011346e10, 294070.3017041),
        (1, 0.1): (1.128171292693e10, 100732.2642657),
        (7, 0.01): (1.831876598948e10, 271821.3463500),
        (7, 0.1): (9.751119385976e9, 91957.42570164),
    }
    np.testing.assert_allclose([fn[10], fx[10]], expected[start, q], rtol=1e-12)


def test_peak_inverse_ignores_normalization_and_missing_abundances() -> None:
    tables = np.zeros((2, 4, 10, len(Q)))
    tables[:, 1, :, :] = 18
    tables[:, 2, :, :] = 1.5
    tables[1, 3, :, Q.index(0.1)] = 3.25 - np.arange(10) * 0.08
    _, h = _external(tables, 0.1, 5.76)
    peaks = np.column_stack((0.73 * h, 0.017 * h, 0 * h))
    peaks[ENERGY < 25] *= 7
    g = _slopes(peaks)
    assert len(g) == 2
    for slope in g:
        assert _effective_log_n(tables, slope) == pytest.approx(5.76, abs=1e-12)
    with pytest.raises(ValueError, match="out-of-range"):
        _effective_log_n(tables, 5.0)
    peaks[-1, 1] = 0
    with pytest.raises(ValueError, match="missing"):
        _slopes(peaks)
