# RADAR 0.2.5

RADAR — инженерный расчёт радиационной обстановки на орбите космического
аппарата. Программа рассчитывает энергетические и ЛПЭ-спектры, перенос
через алюминиевую защиту, первичные и вторичные протоны. Результат —
максимальный поток в секунду либо флюенс за срок активного существования.

## Какую версию выбрать

- **Windows x64, локальный комплект.** Распакуйте всю папку и откройте
  `RADAR.cmd`. Мастер создаст проект в `Projects`. Команда
  `.\RADAR.cmd --help` показывает возможности командной строки.
  Python и внешние расчётные данные уже в комплекте.
- **[Исходники 0.2.5](https://github.com/z3tm4n-x/RADAR/archive/refs/tags/v0.2.5.zip).**
  Ядро, встроенные таблицы, исходный код GL4 и средства сборки. Локальные
  комплекты IRENE и CATIMA для ТЗЧ в этот архив не включены.
- **[Репозиторий](https://github.com/z3tm4n-x/RADAR).**
  Для разработки клонируйте репозиторий: в нём сохранены тесты, история
  и [документация](https://github.com/z3tm4n-x/RADAR/tree/v0.2.5/docs).

Это инженерная версия, без нормативного допуска. Если результат имеет статус
`INCOMPLETE`, проверьте причины по каждой защите. Доступны отдельные вклады
в накопленную дозу. Расчёт мощности дозы и ОРЭ, графический интерфейс и
итоговый отчёт XLSX пока не готовы.

## Первый проект из исходников

Нужен Python 3.11 или новее. Для сборки из исходников требуется компилятор
C11: при установке собирается библиотека GL4 для переноса вторичных протонов.
Готовый совместимый wheel уже содержит её; для расчёта компилятор не нужен.
Пример для PowerShell из корня репозитория:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install ".[mcilwain]"
python -m radar init leo.radar.json --perigee-km 400 --apogee-km 400 --inclination-deg 51.6 --launch-year 2026 --lifetime-years 5 --assessment-mode Флюенс
python -m radar show leo.radar.json
```

Если wheel RADAR и все зависимости уже находятся в каталоге `wheelhouse`,
вместо `pip install .` можно установить пакет без сети:
`python -m pip install --no-index --find-links wheelhouse radar-radiation`.

Команды `init` и `show` создают и показывают **исходные данные**. Расчёт ещё не запущен.
Для `run` нужны [таблицы CATIMA для ТЗЧ](https://github.com/z3tm4n-x/RADAR/blob/v0.2.5/docs/usage.md#расчёт-с-catima-и-повторный-запуск)
и локальные компоненты выбранной модели. Расчёт работает без обращения в сеть.

```powershell
python -m radar run leo.radar.json --output leo-result.radar.json
python -m radar verify leo-result.radar.json
python -m radar show leo-result.radar.json --spectral-coverage
```

- **СКЛ и ГКЛ:** ОСТ 134-1044-2007. Для протонов таблицы CATIMA уже в пакете.
- **ЕРПЗ:** [AE9/AP9](https://github.com/z3tm4n-x/RADAR/blob/v0.2.5/docs/usage.md#автономный-расчёт-с-irene) через локальную IRENE
  или [AE8/AP8](https://github.com/z3tm4n-x/RADAR/blob/v0.2.5/docs/usage.md#автономный-расчёт-с-исходными-картами-ae8ap8)
  по картам RADBELT с SpacePy/IRBEM. Автоматической подмены нет.
- **Режим:** «Максимальный поток» (`peak`) по каналам в секунду или «Флюенс»
  (`cumulative`) за САС. [Смысл максимума и выбор Kp](https://github.com/z3tm4n-x/RADAR/blob/v0.2.5/docs/mathematical_basis.md).
  Для новых проектов AE9/AP9 по умолчанию используется **быстрый расчёт**
  по выборке витков за САС. Для подробного расчёта всех витков укажите
  `--irene-full-mission`, для обзора первых 10 витков — `--irene-preview`.
  В существующих проектах сохраняется выбранный режим.
- **Сетки и перенос:** обычный `init` для обеих моделей включает `mission_grid_v3`.
  Перед серией расчётов можно один раз выполнить `python -m radar prepare-gl4 leo.radar.json`.
  Команда готовит отклики вторичных протонов для защит проекта. Без неё
  недостающие отклики строятся при расчёте; файл `--mission-gl4` не требуется.
  Обзор и старые проекты сохраняют свои настройки. [Подробности](https://github.com/z3tm4n-x/RADAR/blob/v0.2.5/docs/usage.md#выбор-модели-ерпз).

## Для разработчика

[Сборка и проверка](https://github.com/z3tm4n-x/RADAR/blob/v0.2.5/docs/release.md) ·
[Архитектура](https://github.com/z3tm4n-x/RADAR/blob/v0.2.5/docs/architecture.md) ·
[Протоколы проверок](https://github.com/z3tm4n-x/RADAR/tree/v0.2.5/docs/validation)
