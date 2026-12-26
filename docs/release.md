# Состав поставки RADAR

[Начало](../README.md) · [Настройка моделей](usage.md) · [Архитектура](architecture.md)

Сейчас RADAR поставляется как Python-пакет с командой `python -m radar`.
Это не готовый установщик Windows и не допуск к нормативному выпуску.

## Что нужно для расчёта

| Компонент | Откуда берётся |
|---|---|
| Команды, ядро, таблицы протонов CATIMA, карты RADBELT, данные SHIELDOSE-2 и ядерных реакций | Пакет `radar-radiation`. Зависимости: Python ≥ 3.11, NumPy и SciPy |
| Комплект CATIMA для ТЗЧ | Внешний файл [с проверкой SHA256](usage.md#расчёт-с-catima-и-повторный-запуск); для установленного пакета задайте `RADAR_CATIMA_BUNDLE` или используйте каталог `share/radar` среды Python |
| ЕРПЗ AE9/AP9 | [Локальная IRENE](usage.md#автономный-расчёт-с-irene) для Windows x64, путь в `RADAR_IRENE_HOME` |
| ЕРПЗ AE8/AP8 | [SpacePy с IRBEM](usage.md#автономный-расчёт-с-исходными-картами-ae8ap8), установка из исходников RADAR: `python -m pip install ".[mcilwain]"` |

Для выбранной модели нужна только соответствующая строка ЕРПЗ. Подготовьте
компоненты заранее: при расчёте RADAR не загружает их из сети. Установка
через pip без локального набора зависимостей может обращаться в сеть.

## Что остаётся у разработчика

- [Сценарии](../scripts/README.md), тесты, инструкции и архивные отчёты
  не входят в пакет. Локальные результаты, личные документы, комплекты
  моделей и исполняемые файлы сторонних программ не публикуются.
- Из `radar.validation` для чтения прежних проектов SRIM сохранены только
  `srim_output`, `srim_anchored_range` и `range_stopping_consistency` с
  инициализатором пакета. Конвертер Excel `shielding/stopping_tables.py`
  нужен при подготовке данных, а не для обычного расчёта.
- [Правила сборки](../pyproject.toml) и [проверка содержимого](../tests/test_installed_package.py)
  разделяют полный исходный код и устанавливаемый пакет. Если добавляется
  модуль переноса, проверьте список `py-modules` и тест установленного пакета.
  Не переносите в него эксперименты ради импорта одной функции.

## Как проверить изменения

В среде разработчика из корня репозитория:

```powershell
python -m pip install -e ".[dev]"
python -m pytest
python -m ruff check src tests
python -m mypy src
```

[Контрольные расчёты](validation/checks.md) требуют исходного дерева.
Для их запуска в PowerShell можно явно задать
`$env:PYTHONPATH = (Resolve-Path .\src).Path` в отдельном сеансе.
Внешние программы и наборы исходных данных не устанавливаются с `dev`.

Сборку проверяйте **в чистой копии репозитория и отдельной среде** без
редактируемой установки. Пример для PowerShell:

```powershell
py -m venv .venv-wheel
.\.venv-wheel\Scripts\python.exe -m pip wheel . --no-deps --wheel-dir dist
.\.venv-wheel\Scripts\python.exe -m pip install (Get-Item dist\radar_radiation-*.whl).FullName
.\.venv-wheel\Scripts\python.exe -I -X utf8 -m radar --help
.\.venv-wheel\Scripts\python.exe -I -X utf8 tests/test_installed_package.py
```

Ключ `-I` исключает подмену установленного пакета кодом из `PYTHONPATH`.
[CI](../.github/workflows/ci.yml) проверяет установку на Windows и Linux:
состав и содержимое файлов, импорт модулей, доступность таблиц, создание
и чтение проектов обеих моделей. Для проверки физических результатов нужны
[отдельные прогоны](validation/status_vs_spec.md) с локальными данными.
