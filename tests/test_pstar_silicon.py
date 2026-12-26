from __future__ import annotations

import hashlib
from decimal import localcontext
from importlib.resources import files
from math import nextafter
from pathlib import Path

import pytest

from radar.data import pstar_silicon as pstar
from radar.validation import pstar_silicon as verification


_REPO = Path(__file__).resolve().parents[1]
_ARCHIVE = _REPO / "research/nist_star_20261031/STAR.tar.gz"
_REGULAR = _REPO / "outputs/validation/pstar_silicon_014_live_20261202.html"
_EXTRA = _REPO / "outputs/validation/pstar_silicon_014_22p5_live_20261202.html"


def test_pinned_offline_fixture_and_grid() -> None:
    ref = files("radar.data").joinpath("pstar_silicon_1_2.txt").read_bytes()
    assert hashlib.sha256(ref).hexdigest() == pstar.PSTAR_SILICON_SHA256
    table = pstar.load_pstar_silicon()
    assert len(table.energy_mev) == len(set(table.energy_mev)) == 133
    assert table.energy_mev[0] == 0.001 and table.energy_mev[-1] == 10_000.0
    assert table.let_electronic_mev_cm2_mg != table.let_total_mev_cm2_mg
    assert all(v > 0 for v in table.let_nuclear_mev_cm2_mg)


@pytest.mark.parametrize(
    ("e", "electronic", "nuclear", "total"),
    [
        (0.001, 0.104984, 0.0118848, 0.1168688),
        (1.0, 0.175298, 0.000138541, 0.175436541),
        (22.5, 0.0184091, 0.00000853001, 0.01841763001),
        (10_000, 0.00182963, 0.0000000274945, 0.0018296574945),
    ],
)
def test_silicon_native_mass_stoppings_per_mg(
    e: float,
    electronic: float,
    nuclear: float,
    total: float,
) -> None:
    table = pstar.load_pstar_silicon()
    index = table.energy_mev.index(e)
    assert table.let_electronic_mev_cm2_mg[index] == electronic
    assert table.let_nuclear_mev_cm2_mg[index] == nuclear
    assert table.let_total_mev_cm2_mg[index] == total


def test_table_is_not_a_source_for_above_or_below_domain() -> None:
    table = pstar.load_pstar_silicon()
    for outside in (nextafter(0.001, 0), nextafter(10_000, float("inf"))):
        with pytest.raises(ValueError):
            table.total_let_at_energy(outside)


def test_native_sum_does_not_depend_on_caller_precision() -> None:
    reference = pstar.load_pstar_silicon()
    with localcontext() as context:
        context.prec = 2
        assert pstar.load_pstar_silicon() == reference


def test_arbitrary_archive_not_a_reference(tmp_path: Path) -> None:
    path = tmp_path / "fake.tar.gz"
    path.write_bytes(b"synthetic stand-in must not acquire a NIST identity")
    with pytest.raises(ValueError, match="SHA-256"):
        verification.pstar_silicon_from_archive(path)


def test_derivative_pin_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pstar, "PSTAR_SILICON_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        pstar.load_pstar_silicon()


@pytest.mark.skipif(not _ARCHIVE.is_file(), reason="optional original NIST STAR archive")
def test_native_reproduction() -> None:
    assert verification.pstar_silicon_from_archive(_ARCHIVE) == pstar.load_pstar_silicon()


@pytest.mark.skipif(
    not all(p.is_file() for p in (_ARCHIVE, _REGULAR, _EXTRA)),
    reason="optional original archive and two retained NIST web responses",
)
def test_every_native_value_has_an_independent_published_control(tmp_path: Path) -> None:
    assert verification.verify_online_controls(_ARCHIVE, _REGULAR, _EXTRA) == 133
    changed = tmp_path / "different.html"
    changed.write_bytes(_EXTRA.read_bytes().replace(b"1.841E+01", b"2.841E+01"))
    with pytest.raises(ValueError, match="Unrecognized"):
        verification.verify_online_controls(_ARCHIVE, _REGULAR, changed)
