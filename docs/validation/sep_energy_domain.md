# SEP source and shielding energy-domain contract

## Текущая сетка протонов (4.10)

Для внешнего и орбитального спектра протонов СКЛ верхний узел — 100 ГэВ,
для положительных защит — правый край выходного бина. Это граница
численного интегрирования, а не физический обрыв по Б.1 и не подтверждение
экспериментальной области модели. Для ТЗЧ СКЛ сетка не менялась.

Базовая сетка протонов содержит 101 узел. В штатной миссии — 761 узел
(для проверки 1 521), из них прежние 473 сохранены. Выход после Al —
101 интервал: первые 83 центра сохранены, от последнего из них до 100 ГэВ
размещены 18 логарифмических шагов и полшага до правого края. Нулевая
защита оставляет исходные узлы. Старый пакет GL4 v1 загружается только
на собственных осях; короткий источник не получает новый статус полноты.
Кэш полной матрицы различает обе оси. Подготовленные отклики одной энергии
можно переиспользовать при совпадении энергии, толщины, ядра, таблиц и
фактических границ энергии вылета.

Проверка: [24 орбиты](matrix_410.md), 2026 г., 5 лет, Kp=3, q=0,1,
оба режима, до Al и за 0,01 / 0,1 / 1 / 3 / 10 г/см². Максимальная доля
интеграла между указанным пределом и 100 ГэВ, относительно 100 ГэВ:

| Предел, ГэВ | Флюенс | Пиковый поток |
|---:|---:|---:|
| 12,589 | 72,04% | 72,60% |
| 20 | 12,08% | 12,61% |
| 30 | 2,24% | 2,42% |
| 50 | 0,251% | 0,282% |

На EQ350 рабочая сетка даёт 604,715 см⁻² и 0,0128174 см⁻²·с⁻¹ до
защиты. При размещении точных узлов также на 20, 30 и 50 ГэВ сетка
немного меняется. На 240 сочетаниях орбиты, режима и толщины Al отклонение
рабочих интегралов от контрольных с этими узлами не превышает 0,00048%.
При формальном продолжении верхней ветви Б.1 от T, где 2γ₂ > 1, оценка
остатка сверху — φ(T)·(T+938)/(2γ₂−1) для T в МэВ. Действительно, помимо
(E+938)^(−2γ₂) в спектр входит убывающий множитель
[1−(938/(E+938))²]^(−γ₂). При 100 ГэВ для этого сценария остаток внешнего
спектра меньше 0,129 см⁻² и 3,26·10⁻⁶ см⁻²·с⁻¹. Не переносить на все миссии.

CATIMA задаёт пробеги протонов в Al до 100 ГэВ. Используемые данные
TENDL для p + Al-27 ограничены 200 МэВ. При выходе за них сохранены
верхняя оценка числа первичных без ядерного ослабления, только покрытая
часть вторичных и INCOMPLETE. Итог не является верхней оценкой суммы.
[Таблица для ТЗ](../usage.md#короткая-таблица-протонов-для-тз) не заменяет
детальную сетку. Сравнение с COSRAD остаётся на общей области энергий.

## Historical baseline: COSRAD comparison and original GL4 v1

OST 134-1044-2007 Appendix B defines analytical proton and heavy-ion SEP
spectra but does not introduce the former RADAR cut-offs at 1,000 MeV for
protons or 500 MeV/nucleon for ions.  Those cut-offs were implementation
choices and removed non-zero particles before transport through the thicker
Stage-4 aluminium shields.

The installed COSRAD 4 `SFN.txt` result uses logarithmic centres from
1 MeV/nucleon through the printed 12,600 MeV/nucleon centre.  The retained
local validation run has 42 numerical rows at 0.1 decade spacing; its exact
last unrounded centre is `10**4.1 = 12589.254117941662 MeV/nucleon`.  The
source artifact used during the audit had:

- size: 14,073 bytes;
- SHA-256:
  `89e27e63de8ec6b554e5e42448a827a949722a2518a290a688d8fb333d91c6e0`;
- orbit: 36,000/36,000 km, inclination 0 degrees;
- mission: start in cycle year 1, duration 10 years, SEP probability 0.1.

This COSRAD output is implementation evidence for the evaluation domain, not
a normative coefficient table and not a numerical gold result.

The original implementation evaluated both proton and HZE analytical source models over
the same 1..`10**4.1` domain.  The production density is 0.05 decade for
protons (83 centres) and 0.025 decade for HZE (165 centres).  The different
densities are deliberate: the proton secondary-production operator is more
expensive, while the HZE CSDA and LET transformations required the finer grid
to satisfy the Stage-4 convergence criterion after 10 g/cm2 aluminium.

In this baseline any OST SEP source model whose first centre is above 1 MeV or whose last
centre is below `10**4.1` MeV is explicitly `INCOMPLETE`; a calculation may
remain available diagnostically, but it cannot pass the release gate.

### Independent convergence dimensions of the baseline

The tests keep three questions separate:

1. endpoint coverage: the production domain reaches the COSRAD-observed last
   centre and a truncated custom source is rejected for release;
2. grid-density convergence: geometric midpoint refinement changes conserved
   protected energy and canonical HZE-only LET integrals by less than 1%;
3. transport support: a mapped input outside a stopping/range/TENDL table is
   recorded as `INCOMPLETE`, never silently converted to a valid zero.

The density check covers cumulative fluence and peak flux, aluminium depths
0.01, 0.1, 1, 3 and 10 g/cm2, representative p/He/Fe energy spectra, and the
aggregate HZE-only direct-ion LET spectrum.  Peak quantities remain per
second and are never multiplied by mission duration.

On 2026-10-02 the full regression run passed the current 40-comparison
protected-density matrix (both modes, five depths, p/He/Fe energy and
canonical HZE LET), as well as the separate p/He/Fe refinement checks behind
10 g/cm2. These are source-to-shield numerical checks for the represented
ions, not COSRAD agreement, complete all-ion transport coverage, or a
LEO/GEO/HEO orbit-and-transport reference validation. Provisional range data
and quarantined LET data retain their release blockers.

### Historical release limits before the CATIMA migration

Extending the analytical source domain does not repair the transport data.
The current HZE aluminium range tables cover only 15 ions and have
ion-dependent upper energies.  The HZE silicon LET table is quarantined due to
the confirmed discontinuity already present in its source workbook.  RADAR
does not extrapolate or smooth either gap.  Protected HZE energy and LET
results therefore remain diagnostic and carry their explicit table-domain and
data-eligibility reasons until verified replacements are regenerated from an
authoritative source.
