"""Reproduce the 4.5 experiment with its explicitly built, separate library."""

from pathlib import Path

from radar.shielding.mission_native import Responses as NativeResponses

LIB = Path(__file__).resolve().parents[1] / "outputs/validation/stage45_response.dll"


class Responses(NativeResponses):
    def __init__(self) -> None:
        super().__init__(LIB)
