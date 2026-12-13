"""Compare the identified legacy proton/Si workbook export and NIST STAR 1.2.

Only exact common kinetic-energy knots are compared. No spectral weighting,
interpolation, extrapolation, percent dose error or release decision is implied.
Run `python -m radar.validation.proton_si_comparison` for the full JSON ledger.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from decimal import Decimal
from importlib.resources import as_file, files

from radar.shielding.proton_si_let import load_proton_si_let_table
from radar.validation.pstar_silicon import PSTAR_SILICON_SHA256, load_pstar_silicon

# These legacy column semantics apply to this particular workbook export only.
_LEGACY_SHA256 = "e8b536e3a1eac9eefad062fd12d763f24d1a7f7cc84f311d510a323e2d0832d8"


@dataclass(frozen=True)
class _Comparison:
    energy_mev: float
    legacy: float
    pstar: float
    legacy_minus_pstar_percent_of_pstar: float


def _column(energy: float, legacy: float, pstar: float) -> _Comparison:
    return _Comparison(energy, legacy, pstar, 100.0 * (legacy - pstar) / pstar)


def _summary(points: list[_Comparison]) -> dict[str, object]:
    def signed(p: _Comparison) -> float:
        return p.legacy_minus_pstar_percent_of_pstar

    def four_sig_figs(x: float) -> Decimal:
        # Common display precision only; not a claim about a measurement error.
        return Decimal(format(Decimal(str(x)), ".4g"))

    return {
        "signed_min": asdict(min(points, key=signed)),
        "signed_max": asdict(max(points, key=signed)),
        "largest_absolute_difference": asdict(max(points, key=lambda p: abs(signed(p)))),
        "equal_after_rounding_both_to_4_significant_figures": sum(
            four_sig_figs(p.legacy) == four_sig_figs(p.pstar) for p in points
        ),
    }


def compare_packaged_tables() -> dict[str, object]:
    """Return exact-grid, component-labelled comparisons of the two pinned sources."""
    resource = files("radar.validation").joinpath("reference", "workbook", "proton_si_let.csv")
    legacy_sha = hashlib.sha256(resource.read_bytes()).hexdigest()
    if legacy_sha != _LEGACY_SHA256:
        raise ValueError("Unrecognized legacy proton/Si export; recheck column provenance.")
    with as_file(resource) as path:
        legacy = load_proton_si_let_table(path)
    pstar = load_pstar_silicon()
    li = {e: i for i, e in enumerate(legacy.energy_mev)}
    pi = {e: i for i, e in enumerate(pstar.energy_mev)}
    common = sorted(li.keys() & pi.keys())
    electronic: list[_Comparison] = []
    total: list[_Comparison] = []
    rows = []
    for e in common:
        i, j = li[e], pi[e]
        el = _column(e, legacy.let_electronic_mev_cm2_mg[i], pstar.let_electronic_mev_cm2_mg[j])
        tot = _column(e, legacy.let_total_mev_cm2_mg[i], pstar.let_total_mev_cm2_mg[j])
        electronic.append(el)
        total.append(tot)
        rows.append({
            "energy_mev": e,
            "legacy_electronic": el.legacy, "pstar_electronic": el.pstar,
            "electronic_difference_percent_of_pstar": el.legacy_minus_pstar_percent_of_pstar,
            "legacy_total": tot.legacy, "pstar_total": tot.pstar,
            "total_difference_percent_of_pstar": tot.legacy_minus_pstar_percent_of_pstar,
            "legacy_nuclear_placeholder": legacy.let_nuclear_mev_cm2_mg[i],
            "pstar_nuclear": pstar.let_nuclear_mev_cm2_mg[j],
        })
    return {
        "scope": "exact_common_energy_nodes_only",
        "normative_export_allowed": False,
        "stopping_unit": "MeV cm2/mg",
        "relative_difference_convention": "100 * (legacy - PSTAR) / PSTAR, per component",
        "rounding": "Unrounded stored values for differences; 4 significant figures only "
                    "for the separate display-equality count (not physical precision).",
        "legacy_sha256": legacy_sha, "pstar_silicon_reference_sha256": PSTAR_SILICON_SHA256,
        "legacy_node_count": len(li), "pstar_node_count": len(pi),
        "common_node_count": len(common), "common_domain_mev": [common[0], common[-1]],
        "electronic": _summary(electronic),
        "total": _summary(total),
        "total_interpretation": "Literal legacy total (H_coll only) versus PSTAR "
                                "(electronic + nuclear); not two independent total measurements.",
        "nuclear": {
            "status": "not_comparable_missing_legacy_nuclear_column",
            "relative_difference_percent": None,
            "note": "The legacy exporter filled a missing H_nucl column with zero.",
        },
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(compare_packaged_tables(), indent=2, allow_nan=False))
