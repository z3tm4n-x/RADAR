"""Independent union of the rigidity inputs to the two orbit diagnostics."""

from collections.abc import Sequence
from math import sqrt

from radar.core.constants import LEGACY_SEP_PROTON_GRID_MEV
from radar.core.products import SpectrumProduct


def assert_diagnostic_rigidities(values: Sequence[float], sources: tuple[SpectrumProduct, ...]) -> None:
    # Model mass (MeV/nucleon), not the modern physical proton rest energy.
    # Include the diagnostic sweep as well as both charge states of GCR helium.
    expected = {10.0 ** (-4.0 + 6.0 * i / 400) for i in range(401)}
    ratios = {
        ("sep", 1): (1.,), ("sep", 2): (2.,), ("sep", 26): (4.12,),
        ("gcr", 1): (1.,), ("gcr", 2): (2., 4.), ("gcr", 26): (55.8 / 26.,),
    }
    found = set()
    for product in sources:
        spectrum = product.spectrum
        assert spectrum.species is not None
        key = spectrum.source.value, spectrum.species.atomic_number
        found.add(key)
        if key == ("sep", 1):
            assert (spectrum.x[0], spectrum.x[-1]) == (1., 100_000.)
            assert set(LEGACY_SEP_PROTON_GRID_MEV).issubset(spectrum.x)
        for aq in ratios[key]:
            expected.update(aq * sqrt(e**2 + 2. * e * 938.) / 1000. for e in spectrum.x)
    assert found == set(ratios)
    assert tuple(values) == tuple(sorted(expected))
