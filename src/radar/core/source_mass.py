"""Read the literal mass from a source spectrum, independent of transport."""

from math import isfinite

from radar.core.spectra import Spectrum1D


def source_mass(source: Spectrum1D) -> float:
    values = []
    for step in source.transformation_chain:
        for key, text in step.parameters:
            if key == "source_tabulated_mass_parameter":
                value = float(text)
                if not isfinite(value) or value <= 0:
                    raise ValueError("Source mass trace must be positive and finite.")
                values.append(value)
    if not values or len(set(values)) != 1:
        raise ValueError("A consistent explicit source_tabulated_mass_parameter is required.")
    # The trace uses .17g float formatting. Species.mass_number is only the
    # old integer label and must not silently replace the literal source A.
    return values[0]
