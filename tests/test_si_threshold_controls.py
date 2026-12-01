"""Portable numeric and provenance checks for the bounded U/Si probe."""
from __future__ import annotations

from copy import deepcopy
import importlib
from math import isclose
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest


@pytest.fixture(scope="module")
def worker() -> ModuleType:
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        return importlib.import_module("probe_si_threshold_controls")


def source() -> dict[str, Any]:
    x = tuple(10**(4.9*i/80) for i in range(81))
    return {"source": "gcr", "assessment_mode": "cumulative", "particle": "hze",
        "species": {"atomic_number": 92, "is_aggregate": False, "mass_number": 238, "symbol": "U"},
        "quantity": "differential_fluence", "ordinate_basis": "point_sample",
        "angular_basis": "omnidirectional_4pi", "temporal_basis": "mission_total",
        "axis_kind": "kinetic_energy_per_nucleon", "bin_edges": None,
        "x_unit": "MeV/nucleon", "y_unit": "cm^-2 (MeV/nucleon)^-1",
        "mission_duration_s": 157788000.0, "location": "outside_magnetosphere", "shielding": None,
        "x": (*x[:-1], 79432.82347242821), "y": tuple(1/e for e in x)}


def report(worker: ModuleType) -> dict[str, Any]:
    return {"schema_version": "radar.paired_protected_external_spectra.v1", "source_refinement": 1,
        "controls_sha256": worker.CONTROL_SHA, "status": "INCOMPLETE", "normative_export_allowed": False,
        "production_and_source_sha256": {"sample": "a"*64}, "input_spectra": [source()]}


def controls(worker: ModuleType) -> dict[str, Any]:
    rows = []
    for i in range(147):
        e = .01*(4621.8487395/.01)**(i/146)
        sn = worker.native.nuclear_stopping(92, 238., 14, 28.0855, e)
        se = 350000*e if e < 1 else 15000000/e
        total = se+sn
        rows.append({"z": 92, "material_z": 14, "region": "common", "mass_parameter_u_decimal": "238",
            "energy_mev_per_nucleon": e, "srim_electronic_mev_cm2_g": 350000*e if e < 1 else 10000000/e,
            "catima_electronic_mev_cm2_g": total-sn, "catima_nuclear_mev_cm2_g": sn,
            "catima_nonradiative_mev_cm2_g": total, "catima_total_mev_cm2_g": total,
            "catima_radiative_mev_cm2_g": 0., "native_row_index": i+10})
    return {"rows": rows}


class Config:
    def get(self) -> dict[str, Any]:
        return dict(vars(self))


class Material:
    def get_element(self, index: int) -> Any:
        assert index == 0
        return SimpleNamespace(A=28.0855, Z=14, stn=1.)

    def density(self) -> float:
        return 2.33

    def I(self) -> float:  # noqa: E743 - native API name
        return 0.

    def ncomponents(self) -> int:
        return 1


class FakeProjectile:
    def __init__(self, a: float, z: int, q: int):
        assert (a, z, q) == (238., 92, 92)
        self.energy = 0.

    def T(self, energy: float) -> None:
        self.energy = energy


class Backend:
    Config = Config
    Projectile = FakeProjectile

    def __init__(self, worker: ModuleType):
        self.worker = worker
        self.calls: list[tuple[float, int]] = []
        self.radiative = False
        self.charge = 90.

    def get_material(self, z: int) -> Material:
        assert z == 14
        return Material()

    def dedx(self, p: FakeProjectile, m: Material, c: Any) -> float:
        self.calls.append((p.energy, c.corrections))
        v = float(15000000/p.energy+self.worker.native.nuclear_stopping(92, 238., 14, 28.0855, p.energy))
        if c.corrections == 2:
            v -= 1000.
        if self.radiative and c.corrections == 0:
            v += 1.
        return v

    def z_effective(self, p: FakeProjectile, t: Any, c: Any) -> float:
        assert c.z_effective == 1
        return self.charge


def test_curve_interpolation_and_exact_source_area(worker: ModuleType) -> None:
    x, y = worker.curve((1., 2., 4.), (1., 3., 7.))
    assert worker.interpolate(x, y, 4.) == 7.
    assert worker.interpolate(x, y, 3.) == 5.
    assert worker.source_integral(x, y, 1., 4.) == 12.
    assert worker.source_integral(x, y, 2., 3.) == 4.
    assert worker.source_integral(x, y, 2., 2.) == 0.
    assert worker.signed_interval(x, y, 3., 2.) == -4.


@pytest.mark.parametrize("x,y", [([], []), ([1], [1]), ([1, 2], [1]), ([1, 1], [1, 2]),
    ([2, 1], [1, 2]), ([0, 1], [1, 2]), ([True, 2], [1, 2]), ([1, 2], [-1, 2]),
    ([1, 2], [True, 2]), ([1, float("nan")], [1, 2]), ([1, 2], [1, float("inf")])])
def test_bad_curve(worker: ModuleType, x: list[float], y: list[float]) -> None:
    with pytest.raises(ValueError):
        worker.curve(x, y)


@pytest.mark.parametrize("low,high", [(.5, 2.), (1., 5.), (2., 1.), (float("nan"), 2.), (True, 2.)])
def test_source_has_no_extrapolation(worker: ModuleType, low: float, high: float) -> None:
    with pytest.raises(ValueError):
        worker.source_integral((1., 2., 4.), (1., 3., 7.), low, high)


def test_all_linear_crossings_and_excluded_plateau(worker: ModuleType) -> None:
    roots = worker.linear_crossings((1., 2., 3., 4., 5.), (1., 3., 1., 3., 1.), 2.)
    assert [r["root_mev_per_source_a"] for r in roots] == [1.5, 2.5, 3.5, 4.5]
    assert [r["direction"] for r in roots] == ["ascending", "descending", "ascending", "descending"]
    with pytest.raises(ValueError, match="exact-node"):
        worker.linear_crossings((1., 2., 3.), (1., 2., 2.), 2.)


def test_bisection_analytic_descending_and_exact_case(worker: ModuleType) -> None:
    result = worker.bisect_descending(lambda x: 100/x, 2., 10., 17.5)
    lo, hi = result["final_bracket_mev_per_source_a"]
    assert lo <= 100/17.5 <= hi and hi-lo <= 1e-8
    assert result["global_monotonicity_claim"] is False
    exact = worker.bisect_descending(lambda x: 10-x, 1., 5., 7.)
    assert exact["exact_binary64_equality"] is True
    assert exact["final_bracket_mev_per_source_a"] == [3., 3.]


@pytest.mark.parametrize("mode", ["ascending", "unbracketed", "nan", "zero", "budget", "bad_tol", "bool"])
def test_bisection_fails_closed(worker: ModuleType, mode: str) -> None:
    def f(x: float) -> float:
        return {"ascending": x, "unbracketed": 100., "nan": float("nan"), "zero": 0.}.get(mode, 100/x)
    args: dict[str, Any] = {}
    if mode == "budget":
        args["max_iterations"] = 1
    elif mode == "bad_tol":
        args["tolerance"] = 0
    elif mode == "bool":
        args["max_iterations"] = True
    with pytest.raises(ValueError):
        worker.bisect_descending(f, 2., 10., **args)


def test_plan_retains_both_roots_common_nodes_and_fixed_ablation(worker: ModuleType) -> None:
    plan = worker.make_plan(controls(worker))
    assert len(plan["fixed_anchor_energies"]) == 9
    assert len(plan["energy"]) == 147
    assert plan["linear_crossings"]["srim"][0]["root_mev_per_source_a"] < 1
    assert all(350 < e < 1100 for e in plan["sample_energies"])
    for cell in plan["interpolation_cells"]:
        assert set(cell["bracket_mev_per_source_a"]+cell["interior_mev_per_source_a"]).issubset(plan["sample_energies"])


@pytest.mark.parametrize("mutation", ["missing", "mass", "wrong_target", "flat", "extra_crossing"])
def test_plan_rejects_changed_inventory(worker: ModuleType, mutation: str) -> None:
    c = controls(worker)
    if mutation == "missing":
        c["rows"].pop()
    elif mutation == "mass":
        c["rows"][0]["mass_parameter_u_decimal"] = "238.02891"
    elif mutation == "wrong_target":
        c["rows"][0]["material_z"] = 13
    elif mutation == "flat":
        for r in c["rows"]:
            r["catima_electronic_mev_cm2_g"] = 17500.
    else:
        c["rows"][-2]["catima_electronic_mev_cm2_g"] = 20000.
    with pytest.raises(ValueError):
        worker.make_plan(c)


def test_source_contract_and_no_additional_time_factor(worker: ModuleType) -> None:
    r = report(worker)
    assert worker.read_source(r, {"sample": "a"*64}) == source()
    assert worker.source_integral(source()["x"], source()["y"], 500., 800.) < 1


@pytest.mark.parametrize("field,value", [("quantity", "differential_flux"), ("ordinate_basis", "bin_average"),
    ("angular_basis", "directional"), ("temporal_basis", "per_second"), ("mission_duration_s", 1.),
    ("x_unit", "MeV"), ("y_unit", "cm^-2 s^-1 MeV^-1"), ("bin_edges", []),
    ("location", "behind_shield"), ("shielding", {}), ("particle", "proton")])
def test_source_wrong_physical_contract(worker: ModuleType, field: str, value: Any) -> None:
    r = report(worker)
    r["input_spectra"][0][field] = value
    with pytest.raises(ValueError):
        worker.read_source(r, {"sample": "a"*64})


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "mass", "hash", "refinement", "release"])
def test_source_inventory_and_pins(worker: ModuleType, mutation: str) -> None:
    r = report(worker)
    if mutation == "missing":
        r["input_spectra"] = []
    elif mutation == "duplicate":
        r["input_spectra"] *= 2
    elif mutation == "mass":
        r["input_spectra"][0]["species"]["mass_number"] = 238.03
    elif mutation == "hash":
        r["production_and_source_sha256"] = {}
    elif mutation == "refinement":
        r["source_refinement"] = 2
    else:
        r["normative_export_allowed"] = True
    with pytest.raises(ValueError):
        worker.read_source(r, {"sample": "a"*64})


def test_native_probe_counterfactual_and_units(worker: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(worker, "_elemental_i_values", lambda: {13: 166., 14: 173.})
    b = Backend(worker)
    plan = worker.make_plan(controls(worker))
    result = worker.evaluate(b, plan, source())
    assert result["native_sample_count"] <= 256
    assert result["native_crossing"]["root_midpoint_mev_per_source_a"] == pytest.approx(15000/17.5, abs=1e-8)
    for row in result["samples"]:
        assert row["catima_native_electronic_let_mev_cm2_mg"] == pytest.approx(15000/row["energy_mev_per_source_a"])
        assert row["native_radiative_mev_cm2_g"] == 0
        assert row["effective_charge_pierce_blann"] == 90.
    ablation = result["fixed_no_lindhard_counterfactual"]
    assert len(ablation) == 9
    assert [r["full_minus_disabled_let_mev_cm2_mg"] for r in ablation] == pytest.approx([1.]*9, abs=1e-13)
    assert {e for e, c in b.calls if c == 2} == set(plan["fixed_anchor_energies"])
    assert result["backend_configuration"]["z_effective"] == 1
    effect = result["source_boundary_effect"]
    assert isclose(effect["native_minus_srim_boundary_contribution"],
                   effect["linear_intermodel_difference"]+effect["native_minus_linear_boundary_contribution"], rel_tol=1e-14)
    assert effect["native_minus_linear_boundary_contribution"] < 0
    assert all(value is False or key == "status" for key, value in worker.FLAGS.items())


@pytest.mark.parametrize("mutation", ["charge", "radiative", "historical_value"])
def test_native_runtime_invariants(worker: ModuleType, monkeypatch: pytest.MonkeyPatch, mutation: str) -> None:
    monkeypatch.setattr(worker, "_elemental_i_values", lambda: {13: 166., 14: 173.})
    b = Backend(worker)
    plan = worker.make_plan(controls(worker))
    if mutation == "charge":
        b.charge = 92.1
    elif mutation == "radiative":
        b.radiative = True
    else:
        for r in plan["rows"]:
            r["catima_electronic_mev_cm2_g"] *= 1.001
    with pytest.raises(ValueError):
        worker.evaluate(b, plan, source())


def test_cli_refuses_existing_output_before_any_backend(worker: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "existing.json"
    path.write_text("original", encoding="utf-8")
    monkeypatch.setattr(worker.sys, "argv", ["probe", "--output", str(path)])
    with pytest.raises(FileExistsError):
        worker.main()
    assert path.read_text(encoding="utf-8") == "original"


def test_no_snapshot_mutation_by_plan(worker: ModuleType) -> None:
    c = controls(worker)
    original = deepcopy(c)
    worker.make_plan(c)
    assert c == original
