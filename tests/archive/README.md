# Архив сравнений с SRIM

Эти тесты проверяют прежние таблицы, исходные выгрузки и сравнения моделей.
Они не входят в обычный запуск `python -m pytest`. Загрузчик и расчётные
функции для исследований находятся в `src/radar/validation/`, вне wheel.
Данные и исполняемые файлы SRIM для работы RADAR не нужны.

Из корня репозитория:

```text
python -m pytest tests/archive
```

Отсутствующие локальные материалы отмечаются как пропуски; повреждённые
материалы должны вызывать ошибку. Для просмотра старых проектов используйте
[`radar show`](../../docs/usage.md).

Проверки снятого с поддержки расчётного интерфейса сохранились в
[последней версии с этим интерфейсом](https://github.com/z3tm4n-x/RADAR/tree/2d67c9207c5fdf11ce04725ac47cf4f1abe551da/tests):
`test_srim_runtime_entry.py`, `test_srim_runtime_policy_output.py`,
`test_srim_shielding_integration.py`, `test_srim_source_pipeline_integration.py`.
Общие проверки загрузки таблиц и отказа от подмены модели остаются в основном
наборе.
