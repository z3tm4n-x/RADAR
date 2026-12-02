from importlib import import_module
from pathlib import Path

import pytest


def test_batch_observations_respect_mass_units_scope_and_threshold_equality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    tool = import_module("check_catima_all_subfloor_observations")
    read = import_module("iaea_stopping_reference")
    rows = []
    for i, overrides in enumerate(({}, {"ion_isotope": "13", "energy": "130"},
                                   {"energy": "119", "target_name": "Al"},
                                   {"ion_isotope": ""}, {"energy": "120.001"},
                                   {"ref_id": "ICRU49"}, {"phase": "g"}), 2):
        fields = dict.fromkeys(read.DATA_HEADER, "")
        fields.update(projectile_name="C", ion_isotope="12", target_name="Si", phase="s",
                      energy="120", energy_unit="keV", stopping_power="5",
                      stopping_unit="MeV/(mg/cm2)", ref_id="X")
        fields.update(overrides)
        rows.append(read.SourceRecord(i, tuple(fields[k] for k in read.DATA_HEADER)))
    result = tool.compare(tuple(rows), {6: 12., 92: 238.}, lambda z, a, e, target: 4.)
    al, _, si, exact = result["groups"]
    assert al["records"] == 1 and al["model_excluded_but_observed_ge"] is None
    assert (si["records"], exact["records"], exact["no_selected_record_z"]) == (2, 1, [92])
    assert si["model_excluded_but_observed_ge"]["5"] == [2, 3]
    assert exact["same_energy_threshold_disagreements"]["5"] == {"observed_only": 1, "model_only": 0}
    assert result["exclusions"] == {"no_explicit_isotope_before_energy_selection": 1}
    assert not result["normative_export_allowed"] and not result["physical_accuracy_verified"]
    with pytest.raises(ValueError, match="Nonpositive"):
        tool.compare(tuple(rows), {6: 12.}, lambda *args: 0.)
