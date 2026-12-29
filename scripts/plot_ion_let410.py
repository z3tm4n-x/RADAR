"""Plot the GEO control and re-evaluate the sharp He and Fe features in Si."""
from dataclasses import replace
from pathlib import Path
import argparse

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from radar.core.types import AssessmentMode, Particle
from scripts.check_ion_let410 import EDGES, FINE
from scripts.check_ions_al410 import orbital_ions
from scripts.run_ion_let410 import resources, sep


def zoom():
    # Keep every original edge. Additional cuts resolve both sides of each turn.
    hze, tables = resources()
    edges = np.unique(np.r_[FINE, np.linspace(1.2, 1.8, 151), np.linspace(24, 34, 251)])
    hze = replace(hze, let_edges=tuple(map(float, edges)))
    products = tuple(
        p for p in orbital_ions("GEO")["sep"]
        if p.spectrum.assessment_mode is AssessmentMode.PEAK
        and p.spectrum.particle is Particle.HZE
        and p.spectrum.quantity.value == "peak_differential_flux"
    )
    result = sep(products=products, thickness_g_cm2=0.01, tables=tables, hze_transport=hze)
    parts = {case.z: np.asarray(case.let_product.spectrum.y)
             for case in result.hze_transport_result.cases}
    return edges, np.asarray(result.let_products[0].spectrum.y), parts


def draw(folder, target):
    fine, y, parts = zoom()
    with np.load(folder / "GEO.npz") as data:
        sep_y, gcr_y = data["peak_sep"], data["peak_gcr"]
    old = sep_y[1]
    rebinned = np.add.reduceat(y * np.diff(fine), np.searchsorted(fine, EDGES[:-1]))
    np.testing.assert_allclose(rebinned, old * np.diff(EDGES), rtol=1e-10, atol=0)
    ink, sea, orange, grey = "#142f48", "#007b74", "#c55220", "#536574"
    fig, grid = plt.subplots(2, 2, figsize=(13.6, 9.6), dpi=140)
    fig.subplots_adjust(left=.077, right=.97, top=.81, bottom=.125, hspace=.51, wspace=.18)
    fig.text(.045, .932, "ЛПЭ тяжёлых ионов в кремнии  /  ГСО", fontsize=23, color=ink, weight="bold")
    fig.text(.045, .887, "35 786 км  ·  0°  ·  2026–2030  ·  максимум потока  ·  Kp = 3  ·  P = 0,1"
             "     /     Без протонов", fontsize=12, color=grey)
    for ax in grid.flat:
        ax.set_yscale("log")
        ax.tick_params(colors=grey, labelsize=10)
        ax.spines[:].set_visible(False)
        ax.grid(color="#dde6ed", lw=.65)
        ax.set_axisbelow(True)
        ax.set_xlabel("ЛПЭ, МэВ·см²/мг", color=ink)
    for ax, src, data in zip(grid[0], ("СКЛ", "ГКЛ"), (sep_y, gcr_y), strict=True):
        ax.set_title(f"{src}   /   разные толщины Al", loc="left", color=ink, pad=10, weight="bold")
        ax.set_xscale("log")
        for idx, label, c in ((1, "0,01", sea), (5, "1", ink), (9, "10", orange)):
            active = data[idx] > 0
            ax.stairs(np.where(active, data[idx], np.nan), EDGES, color=c, lw=1.5,
                      baseline=None, label=label + " г/см²")
        ax.set_xlim(.005, 160)
        ax.set_ylim((1e-7, 1e7) if src == "СКЛ" else (1e-15, 1e4))
        ax.legend(loc="upper right", frameon=False, labelcolor=ink)
    for ax, z, title, low, high, cut in (
        (grid[1, 0], 2, "Гелий", 1.22, 1.78, 1.53),
        (grid[1, 1], 26, "Железо", 24.5, 33.5, 30.),
    ):
        mask = (fine[:-1] >= low) & (fine[1:] <= high)
        exact = np.diff(fine) @ np.where(fine[:-1] >= cut, y, 0.)
        approx = np.maximum(EDGES[1:] - np.maximum(EDGES[:-1], cut), 0.) @ old
        print(title, cut, exact, approx, approx / exact)
        ax.set_xlim(low, high)
        ax.set_ylim(y[mask & (y > 0)].min() * .65, y[mask].max() * 6)
        ax.stairs(np.where(old > 0, old, np.nan), EDGES, color=ink, lw=2.1, baseline=None,
                  label="Штатные каналы")
        ax.stairs(np.where(y > 0, y, np.nan), fine, color=sea, lw=1.8, baseline=None,
                  label="Уточнение")
        ax.stairs(np.where(parts[z] > 0, parts[z], np.nan), fine, color=orange, lw=1.5,
                  baseline=None, label=f"Только {title.lower()}")
        ax.axvline(cut, color=grey, ls=":", lw=1)
        ax.set_title(f"{title}   /   СКЛ за 0,01 г/см²", loc="left", color=ink, pad=10, weight="bold")
        ax.legend(loc="upper left", frameon=False, labelcolor=ink, fontsize=9, ncol=3)
    fig.text(.047, .047, "По вертикали: дифференциальная плотность потока, см⁻²·с⁻¹ / (МэВ·см²/мг)."
             "  Пунктир: пороги 1,53 и 30.", color=ink, fontsize=11)
    fig.text(.047, .02, "Уточнение — повторный пересчёт из энергии на более мелкую сетку ЛПЭ."
             "  При обратном сложении площади исходных каналов сохраняются.", color=grey, fontsize=10)
    fig.savefig(target)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("target", type=Path)
    args = cli.parse_args()
    draw(args.folder, args.target)
