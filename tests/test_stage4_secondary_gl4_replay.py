from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import check_stage4_secondary_gl4_replay
        return check_stage4_secondary_gl4_replay


def test_all_kinks_boundaries_and_newly_active_panels(tool: ModuleType) -> None:
    panels = [{"lower_mev": 1., "upper_mev": 2., "classification": "evaluate"},
              {"lower_mev": 2., "upper_mev": 3., "classification": "source_zero"},
              {"lower_mev": 3., "upper_mev": 4., "classification": "omitted_unsupported"}]
    source = {"x": (1., 2., 3., 4.), "y": (3., 0., 0., 2.)}
    assert tool.check_panels(source, panels) == {"evaluate": 1.5, "source_zero": 0., "omitted_unsupported": 1.}
    with pytest.raises(ValueError, match="nonzero"):
        tool.check_panels({**source, "y": (3., 0., 1., 2.)}, panels)
    with pytest.raises(ValueError, match="breakpoints"):
        tool.check_panels({"x": (1., 1.5, 4.), "y": (0., 0., 0.)}, panels)
    with pytest.raises(ValueError, match="range"):
        tool.check_panels({"x": (.5, 2., 3., 4.), "y": source["y"]}, panels)
