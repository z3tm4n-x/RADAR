# CATIMA: перенос ТЗЧ в алюминии и ЛПЭ в кремнии

<a id="default"></a>

## Штатный выбор с 13.12.2026

В профилях `ost` и `engineering` команда `radar run` и
`execute_calculation` используют один проверенный комплект CATIMA для СКЛ
и ГКЛ. Режимы не смешиваются. ЕРПЗ, протоны и электроны не зависят
от таблиц торможения ТЗЧ. Для установки см. [README](../../README.md#расчёт-с-catima-и-повторный-запуск).
Файл — набор 100 точек на декаду из раздела ниже, без запуска нативной
библиотеки. Проверяются SHA256, состав, сетки и происхождение данных.
При отсутствии файла или несовпадении проверок другой набор не выбирается.
Старые проекты можно смотреть без комплекта. Для пересчёта результата
по прежним встроенным таблицам нужен отдельный файл.

Штатный протокол этапа 4 использует этот же набор, в том числе при
нулевой защите. Аудит при расчёте проверяет именно выбранный комплект;
для профиля ОСТ отдельно проверяются 13 встроенных ресурсов. Позднее
в этот же день [обновлены две протонные таблицы](catima_protons.md).
Нормативная квалификация для ТЗЧ и протонов пока не завершена.
Старые таблицы ТЗЧ остаются в глобальном аудите и исторических проверках.
Переход не является подтверждением физической точности CATIMA.

### Контроль перехода ТЗЧ (до изменения таблиц протонов)

ГСО 35786 км, 0°, старт 2026, 5 лет, Kp=3, Al 0,1 г/см². База —
`b3068af` с явно заданным комплектом CATIMA. Сравнение со штатным выбором
того же набора: совпали все поля выходных таблиц, модели и сведения
об исходных данных. Журнал выбора и состав причин запрета выпуска изменились.

| Профиль ОСТ | Таблиц | Строк | Повтор нового сохранённого проекта |
|---|---:|---:|---|
| PEAK | 350 | 103 625 | побайтное совпадение JSON |
| CUMULATIVE | 351 | 103 631 | побайтное совпадение JSON |

При повторе оба загрузчика старых таблиц ТЗЧ были заменены проверками,
завершающими расчёт при обращении. Ни один не вызван. Число загрузок
CATIMA — одна на запуск. Сравнение подтверждает выбор модели и повторяемость,
а не равенство с прежними таблицами ТЗЧ из рабочей книги.

С теми же входами отдельно выполнен `engineering` в CUMULATIVE:
351 таблица, в метаданных СКЛ/ГКЛ — CATIMA, ЕРПЗ — IRENE 1.58.001 Mean.
Все 11 обязательных спектральных выходов помечены `INCOMPLETE`.
Это проверка совместного запуска, не проверка сценариев ЕРПЗ за пять лет.

---

## Исторический протокол отдельного подключения — 01.12.2026

Описанный ниже порядок выбора модели относится к прежней версии.

### Delivered scope

CATIMA can be explicitly selected for the HZE Al transport and electronic Si
LET conversion in ordinary `radar run` calculations. This is a separate model
over its whole declared interval, not a CATIMA high-energy extension of SRIM.
Without either provider option, the previous default remains unchanged. The
previous SRIM option and Python `srim_hze=` alias remain supported.

The upstream OST source spectra, source mass parameters, solar/geomagnetic
models, proton transport, ERB, dose and SEE implementation are not changed.
All CATIMA-derived spectra remain `INCOMPLETE`; normative export is forbidden.

## Data and physical interpretation

The portable bundle retains the authenticated earlier 84-ion Al/Si stopping
campaign, 0.01--100000 MeV per literal source A. The 100/200-points-per-decade
grids have 704/1404 nodes respectively, including explicitly selected control
energies. The bundle records the exact original base hash, source package and
binary provenance, literal masses, target composition, configuration and
mass-interpolation diagnostics. Native CATIMA range values are deliberately
not used for this operator; none are invented for the added boundary samples.

The frozen package reports the literal version string `CATIMA version = 1.7`,
even though its package/archive names differ. A recorded source archive is
not proof that its source built that binary. This limitation remains explicit.
Literal source A is preserved as the numeric transport mass, not rounded to
an isotope; numerical equality of source MeV/n and backend MeV/u is a declared
assumption, not a verified physical isotope assignment. The retained LS mass
interpolation/extrapolation flags remain in the bundle.

The Al path coordinate integrates total electronic, elastic nuclear and
radiative stopping. For E measured per source A and whole-ion stopping S,
the path increment is `A * integral(dE / S(E))`, in g/cm². Integration and
inversion use the same analytic piecewise log-log interpolant. The offset
`R(E_min)=0` is only a coordinate choice. Residuals below 0.01 MeV/source A
remain unresolved; they are not classified as physically stopped particles.

The selected CATIMA configuration activates its radiative terms strictly
above 50000 MeV/source A. The builder therefore rechecks the original value
at the boundary and samples its binary64 right neighbour for every ion in
both materials. For Al these are two one-sided limits at the same coordinate;
no interpolation across the jump or artificial one-ULP path interval is used.
The Si electronic component is checked for right continuity. Radiative and
nuclear stopping are not included in the exported electronic Si LET.

LET bins integrate the original source measure over all preimages of each
bin, using the existing conservative electronic-LET operator. They do not
depend on the displayed energy histogram. No extra SAS, angular, density or
source normalization factor is applied. PEAK remains a rate and CUMULATIVE
remains mission fluence. Nuclear-reaction attenuation and fragmentation are
not included.

## Reproducible use

Building the portable data requires the previously authenticated local
CPython 3.12 CATIMA runtime and archived raw campaign. It does not install a
library or modify those archives:

```powershell
$env:PYTHONPATH='src;scripts'
& $CATIMA_PYTHON -B scripts/build_catima_runtime_bundle.py --points-per-decade 100 --output outputs/catima_runtime_100.json
```

`$CATIMA_PYTHON` is the path to that retained interpreter. Outputs must be new
paths; existing files are not overwritten. Use `--points-per-decade 200` for
the retained dense base. The builder authenticates inputs before sampling and
rechecks them afterward. Only boundary samples are recomputed, not the entire
stopping campaign. The deterministic bundle has no timestamp or local paths.

Ordinary calculation requires only the portable JSON, not the native library:

```powershell
.venv/Scripts/python.exe -B -m radar run INPUT.json --output RESULT.json --catima-hze-bundle outputs/catima_runtime_100.json --catima-hze-sha256 EXPECTED_SHA256
```

Both flags must be supplied together. A simultaneous SRIM and CATIMA selection
is rejected before loading or writing results. Python callers use
`hze_transport=CatimaHzeTransportOptions.from_bundle(path, expected_sha256=...)`
through `execute_calculation`, `calculate_project_file`, or the configured
SEP/GCR pipelines. The old `srim_hze` and new `hze_transport` arguments are
mutually exclusive. The bundle path is not persisted as a project default;
results retain its SHA256 and per-ion dataset references.

The loader authenticates the selected file, rejects nonfinite/duplicate JSON
values and altered metadata, and checks the current 84-positive-ion/24-SEP
source roster without requiring old production code to remain byte-identical.
There is no SRIM or legacy-table fallback. Missing ion pairs remain explicit
rows with null numerical entries, even if the current source model is zero.
The public shield configuration still requires positive thickness; exact
zero-shield identity is separately exercised at the lower operator level.

## Observed integration checks

Both data densities were built twice from the retained native runtime. Each
repeat was byte-identical. All 168 exact-boundary rechecks reproduced the base
components exactly. The largest relative Si electronic right-limit difference
was 2.220446049250313e-16. An independent comparison confirmed every retained
base row field, value and type unchanged after removing only the unused native
range. The positive source roster is complete in both materials: 84 GCR and
24 SEP species. The bundle preserves 64 LS mass-extrapolation flags out of 84.

Local data artifacts (not committed):

| File in `outputs/` (and its `_repeat_` counterpart) | SHA256 |
| --- | --- |
| `catima_runtime_100_20261201.json` | `a4878a0e9f34b289c0673e75dd0b6e1e09e344393f0ffb7a91b039f1e361f283` |
| `catima_runtime_200_20261201.json` | `f3c3956c4e9938d84aa7c32bb87e57206e076fc24c7ba845f05697b6a6244123` |

Two ordinary CLI runs reused the exact project inputs of the preceding SRIM
checkpoint: GEO 35786/35786 km, inclination 0 degrees, launch 2026, five years,
SEP probability 0.1, Kp=4, Al 0.1 g/cm², once for PEAK and once for CUMULATIVE.
Each saved result has 341 spectrum tables, two support ledgers and the existing
SEE placeholder. Each contains 24 requested SEP and 91 requested GCR ion cases.
The seven unsupported GCR pairs (Z=84--89,91) remain explicit missing cases
with null numerical fields; their current sampled source spectra are zero,
which does not establish physical absence of those ions.

Independent saved-result verification found:

- 108 supported HZE energy, 108 individual HZE LET and two aggregate HZE LET
  spectra; all explicit bin edges are preserved;
- each aggregate LET ordinate equals the `fsum` of its species ordinates
  exactly; reintegration of energy/LET bins agrees with the support ledgers;
- all 122 tables outside the selected transport batch are identical to the
  preceding SRIM snapshots; proton rows/columns inside the batch are also
  unchanged (only their batch/provider metadata changes);
- all 84 GCR and 24 SEP supported species have nonzero output above
  5000 MeV/source A, and the CATIMA energy grids extend to 100000;
- the input integrals are exactly those of the preceding SRIM ledgers; no
  source rescaling or extra time factor was applied;
- maximum relative energy and LET balance residuals are 1.742e-16 and
  2.112e-16, respectively; these are numerical closure checks, not accuracy
  estimates for the stopping physics;
- both saved files reload through the normal project reader with
  `has_errors=false`, separately from `normative_release=INCOMPLETE`.

For supported species in these two GEO runs, the outside-Al and outside-Si
integrals are zero on the declared source interval. By comparison, the
preceding bounded SRIM path had 5.874--12.231% (PEAK) and 7.102--14.072%
(CUMULATIVE) of each GCR species input outside its Al domain. This is coverage
by a different, whole-domain stopping model, **not an accuracy improvement
percentage** and not a SRIM spectrum with a tail appended.

The unresolved-low-residual category remains important. Species-wise in this
GEO/0.1-g/cm² check it is 0.001748--3.27128% for peak GCR and
0.000865--0.994858% for cumulative GCR. SEP values are 82.0004--99.6217% and
84.6005--99.7025%, respectively. These categories include trajectories that
leave the tabulated range at low energy; they are not a computed transmitted
population, a proven stopped population, or a numerical-error percentage.

Local ordinary calculation artifacts (not committed):

- `outputs/stage4_catima_runtime_peak_20261201.json`, SHA256
  `64bf1b2255a709ce735718d06bdd2ed8caeba8370c53ef9bff868f41100705bb`;
- `outputs/stage4_catima_runtime_cumulative_20261201.json`, SHA256
  `29a7b7ec634dc5de852b647b30854c8690aa4c5de1be2cf5b5f43c9f7aa5f0ba`.

### Stopping-grid check on the saved GEO sources

An independent follow-up retained exactly the saved on-orbit point arrays and
mass/unit traces and changed only the CATIMA stopping grid from 100 to 200
points/decade. It exercised 108 supported species, both modes and the six
shields 0, 0.01, 0.1, 1, 3 and 10 g/cm²: **1296 ion/mode/shield cases**.
It compared source/exit/support integrals and LET integrals above 1, 5, 10,
20, 40, 60 and 100 MeV·cm²/mg. LET integrals use original-source preimages,
not an interpolated display histogram. Species sums are reported for GCR,
SEP and their sum separately (36 aggregate rows).

- Largest individual positive-relative change: **0.73152%**, peak GCR Z=34,
  Al 1 g/cm², LET >=40; 1.351553096148077e-8 to
  1.361439966599224e-8 cm^-2 s^-1.
- Largest aggregate positive-relative change: **0.018932%**, peak GCR,
  Al 0.01 g/cm², LET >=10.
- Largest aggregate supported-exit change: **0.0003297%**.
- Largest aggregate absolute difference normalized to its incoming source:
  **0.000361062%** (not the same denominator as a threshold-relative change).
- Source integrals were unchanged; there were no zero-to-positive or
  positive-to-zero transitions in the compared metrics.

All compared positive integrals changed by less than 1%. This is a successive
**stopping-table-grid** observation for these fixed GEO sources and selected
integrals. It is not a bound on physical error, not refinement of the source
spectra, not a check of every narrow LET bin and not the full orbit matrix.
The seven missing zero-model GCR species per mode remain separately recorded.

Local report `outputs/verify_catima_stopping_grid_20261201.json`, SHA256
`84063f3c54f13325a9a2183e39b09c090ab8b2f6b2dd69a3b0ba7ebb714a0b2e`;
its executable reproduction script is retained alongside it in `outputs/`.

### Portable code regression

The final focused run passed **514 tests**, covering the new CATIMA data,
transport, product and runtime paths; retained SRIM data/transport/runtime
compatibility; and the prior original-GSI charge comparison. Ruff and strict
mypy passed all 19 changed/new Python files. The focused JUnit record is
`outputs/pytest_catima_runtime_release_20261201.xml`.

On this Windows sandbox, the default pytest temporary root made the prior
GSI comparison's nested SHA-named cache files exceed the usable path length.
Its 61 tests passed with a new shorter `--basetemp` below `outputs/`, and are
included in the 514-test run. No physical formula, cache policy or parser was
changed to accommodate this environment issue. Reproductions should use a
fresh short temporary path, never an existing directory containing data.

The broad run exercised **7141 tests** in 1313.34 seconds: 7085 passed and
56 failed, all in that GSI file with the same cache-path `FileNotFoundError`.
Matching the JUnit test identifiers confirms that every one of those 56
passed in the shorter-path run above; no other module failed. This records
the actual two-run evidence, not a falsely reported clean first full run.
The full JUnit artifact `outputs/pytest_catima_runtime_full_20261201.xml` has
SHA256 `b32b2b05a7cb901705a434a447ceb89389932e325a6795b26d641db1347400c8`;
the 514-test record has SHA256
`37699e0cf8d1e17c9ace42cf769baaf8934a8cd6ad1af32a0e58a23be5534cd1`.

## Release boundary

Providing a bounded whole-domain alternative closes a runtime coverage gap,
not an experimental validation of CATIMA. It does not establish a percentage
physical accuracy, qualify the low-energy origin, eliminate source-grid error,
or complete the LEO/GEO/HEO acceptance matrix. All five existing default OST
resource findings remain visible. Source data outside the declared interval
and missing ion pairs are not silently replaced with zeros.
