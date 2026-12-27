# Инструменты разработчика

Для обычной работы достаточно [команд RADAR](../docs/usage.md). Этот каталог
содержит проверки, сборку исходных данных и воспроизведение экспериментов.
В устанавливаемом пакете этих сценариев нет.

## С чего начать проверку

| Задача | Сценарий | Как интерпретировать |
|---|---|---|
| Проверить IRENE на всём САС | [check_irene_full.py](check_irene_full.py) | [Две временные сетки и перенос за Al](../docs/validation/irene_engineering.md#mean-five-year-replay) |
| Проверить карты AE8/AP8 и малые L | [verify_radbelt_maps.py](verify_radbelt_maps.py), [check_ap8_low_l.py](check_ap8_low_l.py) | [Сопоставление карт](../docs/validation/erb_orbit_sampling_convergence.md#low-l-substitution) |
| Проверить нормировку ГКЛ ОСТ | [check_gcr_main_normalization_geo.py](check_gcr_main_normalization_geo.py) | [Сравнение единиц](../docs/validation/ost_main_gcr_normalization.md) |
| Проверить три компоненты ГКЛ ОСТ | [check_ost_gcr_m1.py](check_ost_gcr_m1.py) | [Формулы В.1–В.13, единицы и коэффициенты](../docs/validation/ost_gcr_m1.md) |
| Подготовить данные CATIMA для ТЗЧ | [build_catima_runtime_bundle.py](build_catima_runtime_bundle.py) | [Внешний комплект](../docs/validation/catima_runtime_integration.md#default) |
| Проверить таблицы протонов CATIMA | [check_catima_proton_references.py](check_catima_proton_references.py) | [Границы энергий](../docs/validation/catima_protons.md) |

Команды запускают из корня репозитория в [среде разработчика](../docs/release.md).
Пример просмотра параметров: `python -m scripts.check_irene_full --help`.
Для [матрицы этапа 4](../docs/validation/checks.md) используется модуль
`radar.validation.stage4_spectra`, а не перебор всех сценариев подряд.

Полный расчёт IRENE может идти несколько часов. Для нового опыта выбирайте
отдельный каталог в `outputs/`. Для продолжения прерванного запуска используйте
ту же команду и каталог. Не запускайте одну орбиту дважды в одном каталоге.

## Указатель по задачам

Часть имён и путей зафиксирована в контрольных суммах предыдущих экспериментов.
Сценарии сгруппированы здесь с сохранением этих путей. Вспомогательные модули
не всегда имеют отдельную команду запуска. Скрипты `fetch_*` требуют сети
только при подготовке исследовательских данных.

<details>
<summary>ЕРПЗ: AE9/AP9, AE8/AP8, таблицы ОСТ и COSRAD (14)</summary>

- [check_ae8_transport.py](check_ae8_transport.py)
- [check_ap8_low_l.py](check_ap8_low_l.py)
- [check_cosrad_erb_tables.py](check_cosrad_erb_tables.py)
- [check_erb_boundaries.py](check_erb_boundaries.py)
- [check_erb_edge_interpolation.py](check_erb_edge_interpolation.py)
- [check_erb_models.py](check_erb_models.py)
- [check_erb_sampling.py](check_erb_sampling.py)
- [check_erb_trara_transfer.py](check_erb_trara_transfer.py)
- [check_irene_full.py](check_irene_full.py)
- [check_irene_mean_al.py](check_irene_mean_al.py)
- [check_irene_windows.py](check_irene_windows.py)
- [check_ost_erb_transport.py](check_ost_erb_transport.py)
- [check_radbelt_mcilwain.py](check_radbelt_mcilwain.py)
- [verify_radbelt_maps.py](verify_radbelt_maps.py)

</details>

<details>
<summary>Орбита, геомагнитное экранирование и источники частиц (18)</summary>

- [check_gcr_main_normalization_geo.py](check_gcr_main_normalization_geo.py)
- [check_gcr_v4_low_energy_support.py](check_gcr_v4_low_energy_support.py)
- [check_gcr_v4_orbit_density.py](check_gcr_v4_orbit_density.py)
- [check_gcr_v4_proton_density.py](check_gcr_v4_proton_density.py)
- [check_gcr_v4_secondary_exit_bands.py](check_gcr_v4_secondary_exit_bands.py)
- [check_gcr_v4_secondary_exit_grid.py](check_gcr_v4_secondary_exit_grid.py)
- [check_gcr_v4_secondary_pilot.py](check_gcr_v4_secondary_pilot.py)
- [check_gcr_v4_secondary_source_grid.py](check_gcr_v4_secondary_source_grid.py)
- [check_gcr_zero_let_fix.py](check_gcr_zero_let_fix.py)
- [compare_cosrad_cutoff.py](compare_cosrad_cutoff.py)
- [compare_gcr_v4_secondary_exit_grid.py](compare_gcr_v4_secondary_exit_grid.py)
- [compare_heo_mission_windows.py](compare_heo_mission_windows.py)
- [validate_geomagnetic_operator.py](validate_geomagnetic_operator.py)
- [validate_heo_mission_window.py](validate_heo_mission_window.py)
- [validate_heo_orbit_sampling.py](validate_heo_orbit_sampling.py)
- [validate_mlt_correlation.py](validate_mlt_correlation.py)
- [validate_nymmik_source.py](validate_nymmik_source.py)
- [verify_gcr_v4_secondary_source_grid.py](verify_gcr_v4_secondary_source_grid.py)

</details>

<details>
<summary>CATIMA: сборка данных и проверка области применимости (13)</summary>

- [build_catima_proton_tables.py](build_catima_proton_tables.py)
- [build_catima_runtime_bundle.py](build_catima_runtime_bundle.py)
- [check_catima_al_floor.py](check_catima_al_floor.py)
- [check_catima_all_subfloor_impact.py](check_catima_all_subfloor_impact.py)
- [check_catima_all_subfloor_models.py](check_catima_all_subfloor_models.py)
- [check_catima_all_subfloor_observations.py](check_catima_all_subfloor_observations.py)
- [check_catima_he_floor_impact.py](check_catima_he_floor_impact.py)
- [check_catima_he_floor_references.py](check_catima_he_floor_references.py)
- [check_catima_he_subfloor_model.py](check_catima_he_subfloor_model.py)
- [check_catima_proton_matrix.py](check_catima_proton_matrix.py)
- [check_catima_proton_references.py](check_catima_proton_references.py)
- [check_catima_si_evidence.py](check_catima_si_evidence.py)
- [generate_catima_candidate.py](generate_catima_candidate.py)

</details>

<details>
<summary>Протоны в алюминии и вторичные частицы (15)</summary>

- [benchmark_secondary_bin_quadrature.py](benchmark_secondary_bin_quadrature.py)
- [check_secondary_mt3_partition.py](check_secondary_mt3_partition.py)
- [check_stage4_secondary_gl4_replay.py](check_stage4_secondary_gl4_replay.py)
- [compare_stage4_secondary_matrix.py](compare_stage4_secondary_matrix.py)
- [compare_stage4_secondary_panels.py](compare_stage4_secondary_panels.py)
- [stage4_secondary_batch_inputs.py](stage4_secondary_batch_inputs.py)
- [stage4_secondary_batch_operator.py](stage4_secondary_batch_operator.py)
- [stage4_secondary_mt3_matrix_delta.py](stage4_secondary_mt3_matrix_delta.py)
- [stage4_secondary_panel_batch.py](stage4_secondary_panel_batch.py)
- [validate_proton_grid_convergence.py](validate_proton_grid_convergence.py)
- [validate_proton_incident_panels.py](validate_proton_incident_panels.py)
- [validate_secondary_active_cells.py](validate_secondary_active_cells.py)
- [validate_secondary_full_source.py](validate_secondary_full_source.py)
- [verify_proton_three_orbit_replay.py](verify_proton_three_orbit_replay.py)
- [verify_stage4_secondary_batch_direct.py](verify_stage4_secondary_batch_direct.py)

</details>

<details>
<summary>Независимые данные торможения и контрольные точки (15)</summary>

- [check_astar_helium_impact_witness.py](check_astar_helium_impact_witness.py)
- [compare_astar_helium.py](compare_astar_helium.py)
- [compare_astar_helium_impact.py](compare_astar_helium_impact.py)
- [compare_iaea_stopping.py](compare_iaea_stopping.py)
- [fetch_gsi_atima_evidence.ps1](fetch_gsi_atima_evidence.ps1)
- [fetch_gsi_si_charge.ps1](fetch_gsi_si_charge.ps1)
- [generate_astar_helium_controls.py](generate_astar_helium_controls.py)
- [generate_high_energy_anchors.py](generate_high_energy_anchors.py)
- [generate_iaea_stopping_controls.py](generate_iaea_stopping_controls.py)
- [gsi_atima_anchors.py](gsi_atima_anchors.py)
- [gsi_si_charge_comparison.py](gsi_si_charge_comparison.py)
- [iaea_stopping_reference.py](iaea_stopping_reference.py)
- [probe_si_charge_controls.py](probe_si_charge_controls.py)
- [probe_si_threshold_controls.py](probe_si_threshold_controls.py)
- [reproduce_nist_estar.py](reproduce_nist_estar.py)

</details>

<details>
<summary>Сравнение моделей торможения, сеток и переноса (16)</summary>

- [attribute_candidate_let.py](attribute_candidate_let.py)
- [audit_ion_mass_contract.py](audit_ion_mass_contract.py)
- [build_paired_stopping_controls.py](build_paired_stopping_controls.py)
- [build_stopping_mass_manifest.py](build_stopping_mass_manifest.py)
- [check_candidate_pushforward_witness.py](check_candidate_pushforward_witness.py)
- [compare_ion_stopping_candidate.py](compare_ion_stopping_candidate.py)
- [compare_ion_stopping_grids.py](compare_ion_stopping_grids.py)
- [compare_parameterized_stopping_grids.py](compare_parameterized_stopping_grids.py)
- [generate_parameterized_stopping.py](generate_parameterized_stopping.py)
- [paired_stopping_impact.py](paired_stopping_impact.py)
- [probe_paired_source_refinement.py](probe_paired_source_refinement.py)
- [report_paired_stopping_impact.py](report_paired_stopping_impact.py)
- [run_paired_stopping_impact.py](run_paired_stopping_impact.py)
- [validate_candidate_transport.py](validate_candidate_transport.py)
- [validate_ion_stopping_candidate.py](validate_ion_stopping_candidate.py)
- [validate_parameterized_stopping.py](validate_parameterized_stopping.py)

</details>

<details>
<summary>Архив: исходные расчёты и таблицы SRIM (22)</summary>

- [audit_legacy_workbook_srim.py](audit_legacy_workbook_srim.py)
- [audit_srim_energy_support.py](audit_srim_energy_support.py)
- [audit_srim_range_stopping.py](audit_srim_range_stopping.py)
- [audit_srim_upper_budget.py](audit_srim_upper_budget.py)
- [build_srim_hze_bundle.py](build_srim_hze_bundle.py)
- [build_srim_range_candidate.py](build_srim_range_candidate.py)
- [compare_srim_lower_support.py](compare_srim_lower_support.py)
- [compare_srim_source_overlap.py](compare_srim_source_overlap.py)
- [compare_srim_upper_overlap.py](compare_srim_upper_overlap.py)
- [compare_srim_upper_support.py](compare_srim_upper_support.py)
- [generate_srim_overlap_controls.py](generate_srim_overlap_controls.py)
- [generate_srim_upper_overlap_controls.py](generate_srim_upper_overlap_controls.py)
- [run_srim_controls.py](run_srim_controls.py)
- [run_srim_coverage.py](run_srim_coverage.py)
- [run_srim_hze_products.py](run_srim_hze_products.py)
- [run_srim_low_energy.py](run_srim_low_energy.py)
- [run_srim_low_energy_full.py](run_srim_low_energy_full.py)
- [run_srim_source_campaign.py](run_srim_source_campaign.py)
- [run_srim_source_extension.py](run_srim_source_extension.py)
- [run_srim_upper_full.py](run_srim_upper_full.py)
- [run_srim_upper_pilot.py](run_srim_upper_pilot.py)
- [summarize_srim_source_campaign.py](summarize_srim_source_campaign.py)

</details>
