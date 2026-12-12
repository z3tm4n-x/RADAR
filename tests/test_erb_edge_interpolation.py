"""Off-line ERB edge challenge: no extrapolation, no filled production products."""

import json
from pathlib import Path

import numpy as np
import pytest

from radar.erb.ost_tables import OstErbShell, load_ost_erb_appendix_a_tables
from scripts.check_erb_edge_interpolation import main, predict, score


@pytest.mark.parametrize("angular", [False, True])
def test_exact_nodes_zero_and_log_rule_on_an_edge(angular: bool) -> None:
    left = OstErbShell(1.0, (1.0, 2.0), ((1.0, 0.0), (0.0, 12.0)))
    right = OstErbShell(2.0, (1.0, 8.0), ((9.0, 6.0), (0.0, 0.0)))
    mask, linear, hybrid = predict(
        left, right, np.array([[1, 2], [1.5, 1], [2, 8], [2, 1]]), angular=angular,
    )
    assert mask.all()
    # A zero at the unused third vertex must not disable log interpolation.
    np.testing.assert_allclose(linear, [[0, 12], [5, 3], [0, 0], [9, 6]])
    np.testing.assert_allclose(hybrid, [[0, 12], [3, 3], [0, 0], [9, 6]])


def test_absolute_field_endpoint_is_not_a_linear_ratio_limit() -> None:
    # B0 is proportional to L^-3. At L=1.5 the angular proxy ends at
    # (2/1^3 + 8/2^3)/2 * 1.5^3 = 5.0625, versus 5 for the raw chord.
    left = OstErbShell(1.0, (1.0, 2.0), ((2.0,), (1.0,)))
    right = OstErbShell(2.0, (1.0, 8.0), ((3.0,), (2.0,)))
    targets = np.array([[1.5, 5.0625], [1.5, 5.07], [0.9, 1], [2.1, 1], [1.5, 0.9]])
    mask, linear, _ = predict(left, right, targets, angular=True)
    assert mask.tolist() == [True, False, False, False, False]
    np.testing.assert_allclose(linear, [[1.5]])
    mask, linear, _ = predict(left, right, targets, angular=False)
    assert not mask.any()
    assert linear.shape == (0, 1)
    with pytest.raises(ValueError, match="finite"):
        predict(left, right, np.array([[1.5, np.nan]]), angular=True)


def test_error_cannot_cancel_or_ignore_false_positives() -> None:
    stats = score(np.array([[2, 0], [0, 0]]), np.array([[0, 1], [2, 0]]))
    assert stats["l1_pct_by_energy"] == [200, None]
    assert stats["false_positives"] == 2
    assert stats["missed_positives"] == 1


def test_challenge_uses_only_common_gaps_and_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "holdout.json"
    main(["--output", str(path)])
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["status"] == "INCOMPLETE"
    assert report["normative_export_allowed"] is False
    tables = load_ost_erb_appendix_a_tables().tables
    assert set(report["tables"]) == {t.name for t in tables}
    for t in tables:
        rec = report["tables"][t.name]
        assert rec["held_out_rows"] == sum(len(s.flux) for s in t.shells[1:-1])
        assert rec["covered_by_candidate"]["raw"] <= rec["unsupported_after_removal"]
        assert rec["covered_by_candidate"]["angular"] <= rec["unsupported_after_removal"]
        assert len(rec["paired"]) == 4
        assert len({r["rows"] for r in rec["paired"].values()}) == 1
    e = report["tables"]["elec_max"]
    assert e["unsupported_after_removal"] == 105
    angular = e["paired"]["angular_log_else_linear"]
    assert angular["rows"] == 91
    peak = angular["largest_error_shell_by_energy"][e["energies_mev"].index(0.6)]
    assert peak["l"] == 10
    assert peak["share_pct"] == pytest.approx(88.48, abs=0.1)
    with pytest.raises(FileExistsError):
        main(["--output", str(path)])
