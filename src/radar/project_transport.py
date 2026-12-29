"""Path-independent HZE provenance for project replay, not export qualification."""

from __future__ import annotations

import re
from dataclasses import dataclass

from radar.core.result import CalculationResult
from radar.core.project_snapshot import load_project_json
from radar.shielding.hze_policy import (
    DEFAULT_CATIMA_SHA256, DEFAULT_HZE_LET_EDGES, HzeTransportOptions, load_default_catima,
    validate_hze_grids,
)

_PROVIDERS = {"catima_bounded": "CATIMA", "srim_observed_bounded": "SRIM"}


@dataclass(frozen=True)
class ProjectHzeSelection:
    backend_id: str
    dataset_sha256: str
    # 1.0 recorded the provider and digest in the results, but not the grids.
    let_edges: tuple[float, ...] | None = None
    output_energy_edges: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.backend_id, str) or self.backend_id not in _PROVIDERS:
            raise ValueError("Неизвестная модель переноса ТЗЧ.")
        if (not isinstance(self.dataset_sha256, str)
                or not re.fullmatch(r"[a-f0-9]{64}", self.dataset_sha256)):
            raise ValueError("Некорректный SHA256 комплекта ТЗЧ.")
        if self.let_edges is not None:
            validate_hze_grids(self.let_edges, self.output_energy_edges)
        elif self.output_energy_edges is not None:
            raise ValueError("Не указана сетка ЛПЭ ТЗЧ.")

    @property
    def name(self) -> str:
        return _PROVIDERS[self.backend_id]

    @classmethod
    def default_catima(cls) -> ProjectHzeSelection:
        return cls.from_options(load_default_catima())

    @classmethod
    def legacy_catima_grid(cls) -> ProjectHzeSelection:
        """Auto-selection used up to 0.2.2, before the Si turning points."""
        return cls("catima_bounded", DEFAULT_CATIMA_SHA256, DEFAULT_HZE_LET_EDGES)

    @classmethod
    def from_options(cls, options: HzeTransportOptions) -> ProjectHzeSelection:
        return cls(options.backend_id, options.dataset.sha256,
                   options.let_edges, options.output_energy_edges)

    def check_replay(self, options: HzeTransportOptions | None) -> None:
        if self.backend_id == "srim_observed_bounded":
            raise ValueError(
                "Архивный расчёт SRIM доступен только для просмотра. "
                "Для расчёта CATIMA создайте новый проект с теми же исходными данными."
            )
        if (options is None or self.backend_id != options.backend_id
                or self.dataset_sha256 != options.dataset.sha256):
            raise ValueError(
                f"Проект требует {self.name}: --catima-hze-bundle PATH "
                f"--catima-hze-sha256 {self.dataset_sha256}. "
                "Для смены модели или комплекта используйте исходный проект без результата."
            )
        if self.let_edges is not None and self != self.from_options(options):
            raise ValueError("Сетки переноса ТЗЧ отличаются от сохранённых в проекте.")

    def snapshot(self) -> dict[str, object]:
        return {
            "backend_id": self.backend_id, "dataset_sha256": self.dataset_sha256,
            "let_edges": None if self.let_edges is None else list(self.let_edges),
            "output_energy_edges": (None if self.output_energy_edges is None
                                    else list(self.output_energy_edges)),
        }

    @classmethod
    def restore(cls, data: object) -> ProjectHzeSelection:
        if not isinstance(data, dict) or set(data) != {
            "backend_id", "dataset_sha256", "let_edges", "output_energy_edges",
        }:
            raise ValueError("Неполная или неизвестная структура hze_transport.")
        let, energy = data["let_edges"], data["output_energy_edges"]
        if not isinstance(let, list) or not (energy is None or isinstance(energy, list)):
            raise ValueError("Неверный формат сеток переноса ТЗЧ.")
        return cls(data["backend_id"], data["dataset_sha256"], tuple(let),
                   None if energy is None else tuple(energy))


def recorded_hze(result: CalculationResult | None) -> ProjectHzeSelection | None:
    """Recover 1.0 identity; reject contradictory SEP/GCR records and orphan tables."""
    if result is None:
        return None
    selection = None
    settings = None
    for entry in result.log.entries:
        details = dict(entry.details)
        if "hze_selection" in details:
            if settings is not None or len(details) != len(entry.details):
                raise ValueError("Повторная запись настроек ТЗЧ в журнале расчёта.")
            settings = ProjectHzeSelection.restore(load_project_json(details["hze_selection"]))
        if "hze_backend" not in details and "dataset_sha256" not in details:
            continue
        if len(details) != len(entry.details):
            raise ValueError("Повторяющийся параметр в записи о переносе ТЗЧ.")
        current = ProjectHzeSelection(details.get("hze_backend", ""),
                                      details.get("dataset_sha256", ""))
        if selection is not None and selection != current:
            raise ValueError("Журнал содержит противоречивые данные переноса ТЗЧ.")
        selection = current
    if settings is not None:
        if selection is not None and (
            settings.backend_id != selection.backend_id
            or settings.dataset_sha256 != selection.dataset_sha256
        ):
            raise ValueError("Настройки ТЗЧ противоречат записям СКЛ или ГКЛ.")
        selection = settings
    for model in result.model_info:
        if model.name in {"sep_catima_hze", "gcr_catima_hze", "sep_srim_hze", "gcr_srim_hze"}:
            if (selection is None or model.name.split("_")[1] != selection.name.lower()
                    or not model.source.endswith(f"sha256:{selection.dataset_sha256}")):
                raise ValueError("Модель ТЗЧ и SHA256 не подтверждены журналом расчёта.")
    for table in result.output_tables:
        for key, value in table.metadata:
            if key == "hze_backend" and (selection is None or value != selection.backend_id):
                raise ValueError("Модель ТЗЧ в таблицах не подтверждена журналом расчёта.")
    return selection
