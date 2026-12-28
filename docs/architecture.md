# Как устроен RADAR

[Запуск](usage.md) · [Что реализовано](validation/status_vs_spec.md) · [Состав поставки](release.md)

Здесь описан действующий код. По [плану замены ядра](spectral_core.md)
уже обновлён [помесячный расчёт внешних ГКЛ по ОСТ](../src/radar/gcr/monthly.py).
Модель передаёт первый месяц вместе с результатом за САС. Для таблиц
его не вычисляют повторно.

## Путь от проекта до результата

1. **Ввод.** [Команды](../src/radar/__main__.py) `init`, `run` и `show`
   создают проект, запускают расчёт и показывают сохранённый результат.
   [Параметры](../src/radar/core/project.py) и [профиль](../src/radar/core/profiles.py)
   задаются до расчёта. Выбор режима не меняет модель ЕРПЗ.
2. **Загрузка.** [project_io.py](../src/radar/project_io.py) читает JSON.
   [project_transport.py](../src/radar/project_transport.py) отвечает за выбор
   комплекта ТЗЧ при повторном запуске. Для новых проектов применяется CATIMA.
3. **Расчёт.** Начните с [execute_calculation](../src/radar/calculation.py).
   [Реестр моделей](../src/radar/model_registry.py) связывает профиль с
   реализациями, а [pipelines/execution.py](../src/radar/pipelines/execution.py)
   передаёт параметры в расчёты СКЛ, ГКЛ и ЕРПЗ.
4. **Выход.** [Объединение результатов](../src/radar/aggregate_outputs.py)
   и [проверка покрытия](../src/radar/spectral_coverage.py) показывают,
   какие спектры получены за каждой толщиной Al. Затем проверяются статус
   дозы, готовность ОРЭ и допустимость нормативной выдачи.
5. **Сохранение.** [Формат проекта](../src/radar/project_file.py) связывает
   [входные данные](../src/radar/core/project_snapshot.py), [снимок результата](../src/radar/calculation_result_snapshot.py)
   и [протокол](../src/radar/calculation_protocol.py). Чтение файла не является
   повторным расчётом.

## Где искать физическую модель

| Задача | Реализация | Сборка результата |
|---|---|---|
| Солнечные космические лучи (СКЛ) | [sep](../src/radar/sep/) | [pipelines/sep.py](../src/radar/pipelines/sep.py) |
| Галактические космические лучи (ГКЛ) | [gcr](../src/radar/gcr/) | [pipelines/gcr.py](../src/radar/pipelines/gcr.py) |
| Естественные радиационные пояса Земли (ЕРПЗ) | [erb](../src/radar/erb/): [IRENE за весь САС](../src/radar/erb/irene_mission.py), [RADBELT](../src/radar/erb/radbelt.py) | [pipelines/erb.py](../src/radar/pipelines/erb.py) |
| Защита и ЛПЭ | [shielding](../src/radar/shielding/), [реакции в Al](../src/radar/nuclear/tendl.py) | [перенос ТЗЧ](../src/radar/pipelines/catima_hze.py), [таблицы ЛПЭ протонов](../src/radar/proton_let_tables.py) |
| Накопленная доза | [dose](../src/radar/dose/) | [pipelines/dose.py](../src/radar/pipelines/dose.py) |

Общие расчёты: [орбита](../src/radar/orbit/), [солнечная активность](../src/radar/solar_activity/),
[геомагнитное экранирование](../src/radar/geomagnetic/), [частицы и жёсткость](../src/radar/physics/).
Типы спектров и единицы заданы в [core](../src/radar/core/).
Пик — поток в секунду, суммарный режим — флюенс за САС.
Поканальная огибающая не обязательно наблюдается целиком в один момент.

**Что ещё не является расчётом.** Для ОРЭ есть [входы](../src/radar/see/inputs.py)
и [типы вкладов](../src/radar/single_event_effects.py), но итоговая таблица
пока заглушка. Мощность дозы не вычисляется из накопленной дозы.
Пользовательский интерфейс сейчас — командная строка и JSON.

## Данные и проверка

[Таблицы](../src/radar/data/) отделены от формул. Для проверки конкретного
результата смотрите [аудит](../src/radar/data/audit.py), [контрольные суммы](../src/radar/data/integrity.py)
и [происхождение данных](validation/stage4_data_provenance.md).
Для повторения экспериментов см. [сценарии](../scripts/README.md).
Код экспериментов и архивные отчёты не должны становиться зависимостями
нового расчёта. Проверку состава пакета запускает [CI](../.github/workflows/ci.yml).
