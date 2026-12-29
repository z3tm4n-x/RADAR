# Документация RADAR

**Текущая работа:** [план завершения этапа 4 и журнал приёмки](stage4_plan.md).
Здесь фиксируем порядок шагов, критерии перехода и результат каждого шага.

[Аудит 29 декабря: замечания, исправления и границы использования](validation/audit_2026_12_29.md).

Шаг 4.9: [новое расчётное ядро — алгоритм и порядок замены](spectral_core.md).

Чтобы **запустить расчёт**, откройте [краткое начало](../README.md)
или [пошаговое руководство](usage.md).
Чтобы **понять результат**, начните со [сводки по ТЗ](validation/status_vs_spec.md)
и [реестра спектров за защитой](validation/required_spectral_outputs.md).
При статусе `INCOMPLETE` проверьте в реестре причину для каждой толщины
защиты. Наличие чисел не даёт разрешения на нормативный выпуск.

## Действующие решения

[Математическое обеспечение RADAR](mathematical_basis.md) — что означают
«Максимальный поток» и «Флюенс», где применяются НЭК, АКЛ и Kp,
какие формулы следуют из ОСТ и какие допущения приняты в программе.

[Проверка соответствия ОСТ и ГОСТ](validation/standards_review.md) —
сопоставление формул, таблиц и областей применения с реализацией,
а также план расчёта структурных повреждений в кремнии.

| Вопрос | Где смотреть |
|---|---|
| Что должна делать программа и как она устроена? | [Техническое задание](requirements.md) и [проектная архитектура](architecture.md). Реализованные функции перечислены в сводке по ТЗ. |
| Как выбрать модель ЕРПЗ? | Для новых проектов — [AE9/AP9, локальная IRENE](validation/irene_engineering.md) по умолчанию или [AE8/AP8, оригинальные карты RADBELT](validation/erb_orbit_sampling_convergence.md#erb-20261226). |
| Какой участок полёта охватывает IRENE Mean? | [Обзор первых десяти витков](validation/irene_engineering.md#mission-window) и [отдельный расчёт за весь САС](validation/irene_engineering.md#mean-full-mission). |
| Откуда берутся пробеги в Al и ЛПЭ в Si? | CATIMA: [встроенные таблицы протонов](validation/catima_protons.md) и [локальный комплект для ТЗЧ](validation/catima_runtime_integration.md#default). |

Для разработчика: [состав поставки](release.md) · [каталог сценариев](../scripts/README.md)
· [команды проверки](validation/checks.md) · [происхождение данных](validation/stage4_data_provenance.md)
→ [контрольные расчёты этапа 4](validation/stage4_reference_runner.md).
В контрольном запуске указывайте `--erb-model` явно: без него воспроизводится
исторический расчёт по приложению А ОСТ, в отличие от `radar init`.

## Исследования и проверки

- СКЛ и ГКЛ по ОСТ 134-1044-2007: [диапазон энергий СКЛ](validation/sep_energy_domain.md), [нормировка ГКЛ](validation/ost_main_gcr_normalization.md), [проверка сетки ГКЛ](validation/gcr_v4_low_bound_and_orbit_density.md).
- ЕРПЗ: [сравнение с COSRAD](validation/cosrad_erb_tables.md) и [опыт с заменой данных AP8 при L ≤ 1,5](validation/erb_orbit_sampling_convergence.md#low-l-substitution). Это не дополнительные режимы расчёта.
- Защита и ЛПЭ: [вторичные протоны](validation/secondary_batch_matrix.md), [границы применимости CATIMA для ТЗЧ](validation/catima_hze_stage4_acceptance.md).

## Архив и воспроизведение

[ЕРПЗ по таблицам ОСТ](validation/ost_erb_decision.md), [прежний расчёт с SRIM](validation/srim_runtime_integration.md)
и [старые таблицы торможения протонов в Si](validation/proton_si_stopping_support.md)
нужны для разбора прошлых расчётов. Датированные JSON в [архиве](validation/archive/)
содержат результаты экспериментов, а не входные таблицы RADAR.
