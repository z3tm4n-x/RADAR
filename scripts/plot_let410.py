"""One-page illustration for the local cross-check. Requires matplotlib."""
import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render(folder):
    with (folder / "triangle.csv").open(encoding="utf-8-sig") as src:
        data = [r for r in csv.DictReader(src, delimiter=";")
                if r["depth"] == "0.01" and r["run"] == "K46_01_GEO_P010"
                and r["kind"] == "hze_let" and r["threshold"] in ("1", "3", "5", "10", "20")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), dpi=135)
    ink = "#163249"
    fig.subplots_adjust(left=.085, right=.965, bottom=.26, top=.7, wspace=.28)
    fig.text(.04, .91, "Интегральный поток выше порога ЛПЭ", color=ink, size=20, weight="bold")
    fig.text(.04, .85, "ГСО 36 000 км, 0°   /   Al 0,01 г/см²   /   САС 10 лет   /   2026   /   P = 0,1",
             color=ink, size=12)
    for ax, source, name in zip(axes, ("sep", "gcr"), ("СКЛ", "ГКЛ"), strict=True):
        subset = sorted([r for r in data if r["source"] == source], key=lambda r: int(r["threshold"]))
        x = [int(r["threshold"]) for r in subset]
        if x != [1, 3, 5, 10, 20]:
            raise ValueError(f"Missing thresholds for {name}")
        for key, label, style, color in (
            ("ost", "ОСТ, приложение Л", "--s", "#935b21"),
            ("cosrad", "COSRAD, за сутки / 86 400", ":o", "#954796"),
            ("radar", "RADAR, максимум", "-D", "#006b77"),
        ):
            y = np.array([float(r[key]) for r in subset])
            ax.loglog(x, y, style, lw=2.2, ms=7 if key == "ost" else 5, label=label,
                      color=color, markerfacecolor="white" if key != "radar" else color)
        ax.set_title(f"{name}   /   до {subset[0]['hi'].removesuffix('.0').replace('.', ',')} МэВ·см²/мг",
                     loc="left", size=13, color=ink, weight="bold", pad=10)
        ax.set_xticks(x, labels=x)
        ax.set_xlabel("Порог ЛПЭ, МэВ·см²/мг", color=ink, labelpad=6)
        ax.set_ylabel("Поток, см⁻²·с⁻¹", color=ink)
        ax.tick_params(colors=ink)
        ax.spines[:].set_visible(False)
        ax.grid(color="#dce4e8")
        ax.minorticks_off()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.03, .81),
               frameon=False, ncol=3, fontsize=11, handlelength=3)
    fig.text(.04, .105, "RADAR: только ТЗЧ. COSRAD: максимальный орбитальный поток пересчитан в секунды; это не пик.",
             size=10, color=ink)
    fig.text(.04, .058, "ОСТ: Л.3.1.4 и Л.3.2.4 для класса орбит. Две линии ГКЛ почти совпадают. Сравнение диагностическое.",
             size=10, color=ink)
    with (folder / "let.png").open("xb") as target:
        fig.savefig(target, format="png")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    render(cli.parse_args().report)
