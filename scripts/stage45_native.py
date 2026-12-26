"""Private validation accelerator, never imported from the RADAR application."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from math import isfinite
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from radar.shielding import proton_al_secondary as inner
from radar.shielding import proton_al_survival as constants
from radar.shielding.resources import (
    load_normative_proton_al_range_table,
    load_normative_secondary_proton_kernel,
)

Array = NDArray[np.float64]
LIB = Path(__file__).resolve().parents[1] / "outputs/validation/stage45_response.dll"


def _pack() -> Array:
    s = load_normative_proton_al_range_table()
    k = load_normative_secondary_proton_kernel()
    xs = k.nonelastic_cross_section
    assert xs and xs.incident_energy_support and k.incident_energy_support
    q = inner._build_nonelastic_optical_depth_table(stopping_table=s, cross_section_table=xs)
    knots = inner._secondary_incident_energy_knots(kernel=k, stopping_table=s)
    if not (
        len(k.products) == 10
        and 2 <= len(q.energy_mev) <= 512
        and k.incident_energy_support.minimum_mev == xs.incident_energy_support.minimum_mev == 0
        and k.incident_energy_support.maximum_mev
        == xs.incident_energy_support.maximum_mev
        == q.energy_mev[-1]
        == 200
        and q.energy_mev[0] == s.energy_mev[0]
    ):
        raise ValueError("Unexpected kernel or optical coverage.")
    data = [
        constants.AVOGADRO_CONSTANT_MOL_INV / constants.AL27_MOLAR_MASS_G_MOL,
        constants.BARN_CM2,
        k.incident_energy_support.maximum_mev,
        *inner._GAUSS_LEGENDRE_4_NODES,
        *inner._GAUSS_LEGENDRE_4_WEIGHTS,
        len(knots),
        *(s.range_at_energy(e) for e in knots),
        len(s.energy_mev),
        *s.energy_mev,
        *s.range_g_cm2,
        len(q.energy_mev),
        *q.energy_mev,
        *q.cumulative_optical_depth,
    ]
    for arr in (
        q.sigma_left_barn,
        q.sigma_right_barn,
        q.stopping_left_mev_cm2_g,
        q.stopping_right_mev_cm2_g,
    ):
        if len(arr) != len(q.energy_mev) - 1:
            raise ValueError("Invalid MT3 segment count.")
        data.extend(arr)
    data.append(len(k.products))
    for p in k.products:
        sig = k.cross_sections_by_mt[p.mt]
        left = {x.energy_mev: x.left_sigma_barn for x in sig.discontinuities}
        inc = p.pdf_incident_energy_mev
        if not 1 <= len(inc) <= 32:
            raise ValueError("Unexpected MF6 size.")
        data.extend(
            [
                len(sig.energy_mev),
                *sig.energy_mev,
                *sig.sigma_barn,
                *(left.get(x, y) for x, y in zip(sig.energy_mev, sig.sigma_barn, strict=True)),
                len(p.incident_energy_mev),
                *p.incident_energy_mev,
                *p.yield_value,
                len(inc),
                *inc,
            ]
        )
        for _, edges, y in zip(
            inc, p.emitted_energy_mev_by_incident, p.pdf_per_mev_by_incident, strict=True
        ):
            if len(edges) != len(y) or len(edges) < 2:
                raise ValueError("Invalid PDF size.")
            data.extend([len(edges), *edges, *y])
    return np.asarray(data, dtype=np.float64)


class Responses:
    def __init__(self) -> None:
        self.data = _pack()
        self.call = ct.CDLL(str(LIB)).responses
        pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        self.call.argtypes = [
            pointer,
            ct.c_double,
            pointer,
            ct.c_int,
            ct.c_int,
            pointer,
            ct.c_int,
            pointer,
        ]
        self.call.restype = ct.c_int

    def compute(
        self, energies: list[float], d: float, edges: tuple[float, ...], halves: int, workers: int
    ) -> Array:
        if (
            halves not in (1, 2)
            or not 1 <= workers <= 8
            or not 0 <= d <= 10
            or not 2 <= len(edges) <= 513
            or not all(isfinite(x) and x > 0 for x in edges)
            or any(b <= a for a, b in zip(edges, edges[1:]))
            or not all(isfinite(e) and e > 0 for e in energies)
        ):
            raise ValueError("Invalid response request.")
        x = np.asarray(energies, dtype=np.float64)
        grid = np.asarray(edges, dtype=np.float64)
        out = np.zeros((len(x), len(grid)), dtype=np.float64)

        def block(i: int) -> None:
            xx = x[i : i + 112]
            code = self.call(
                self.data, d, grid, len(grid) - 1, halves, xx, len(xx), out[i : i + 112]
            )
            if code:
                raise ValueError(f"Native response error {code} at offset {i}.")

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(block, range(0, len(x), 112)))
        if (
            not np.all(np.isfinite(out))
            or np.any(out < 0)
            or not np.all(np.isin(out[:, -1], [0.0, 1.0]))
        ):
            raise ValueError("Invalid response or coverage.")
        return out
