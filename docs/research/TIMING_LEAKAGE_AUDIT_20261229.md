# Signed-Marker Timing-Leakage Audit and V2 Schedule (2026-12-29)

## Summary

V1 `duet::phase()` in `examples/research/duet/shared/controller.hpp` (SHA-256 `b827474f8a72cf21c260fecbd37462ca5a5c03ba6af1d3a6a6cb6220f69cb1ef`) deterministically reverses polarity immediately after every blank tick. A feedback-blind two-state toggle-on-blank shortcut therefore tracks hidden polarity with **100.00% accuracy** across V1 signed-marker probes—including a permanent **3,442 / 3,442** non-blank probe regression matching the directive's prior review.

V1 files (`controller.hpp`, `d2.py`, and historical reports) remain completely untouched. New evaluations use the versioned, content-sealed module `examples/research/duet/eimf/signed_schedule.py` (`SCHEMA = "eimf.signed-marker-schedule.v2"`), which decouples blanks from reversals, randomizes initial polarity (`+1`/`-1`) and switch times from recorded SHA-256 counter-addressed seeds, and provides `audit_leakage` over `age`, `uid`, `tick_parity`, `blank_parity`, `stock`, `location`, and `prev_blank -> switched`.

## V1 Timing-Leakage Regression (Permanent Fixture)

In `controller.hpp`:
```cpp
// Gaps are visible spans followed by one blank tick. The polarity changes
// exactly once after each blank.
```

Because `initial_polarity` is fixed to `+1` (`reversed = false`) and `polarity(t+1) = -polarity(t)` if and only if `blank(t) == true`, cumulative blank parity determines hidden polarity with zero conditional entropy:

$$
\text{polarity}(t) = (-1)^{\sum_{u < t} \mathbb{1}[\text{blank}(u)]}
$$

Measured reproduction (`env -u PYTHONPATH` Python, `examples/research/duet/eimf/test_signed_schedule.py`):

| Fixture | Total Ticks | Non-Blank Probes | Toggle-on-Blank Accuracy | Exact 95% Clopper-Pearson CI | Blanks = Switches |
| --- | ---: | ---: | ---: | ---: | ---: |
| `v1_schedule((3, 5, 2, 11), 4097, seed=7)` | 4,097 | 3,442 | `3,442 / 3,442` (`100.00%`) | `[0.9989, 1.0000]` | `655 / 655` (`655` preceded by blank) |
| `v1_schedule((1, 7, 256), 1024, seed=0)` | 1,024 | 1,013 | `1,013 / 1,013` (`100.00%`) | `[0.9964, 1.0000]` | `11 / 11` (`11` preceded by blank) |

Note: `(3, 5, 2, 11)` matches `examples/research/duet/shared/request.json` (`period = 25`, 21 non-blank and 4 blank ticks per cycle; 163 full cycles plus 22 ticks with 3 blanks yield `3,442` non-blank probes). `(1, 7, 256)` matches `examples/research/duet/shared/test_controller.cpp`.

### V1 Leakage Audit (8 schedules x 256 ticks = 2,048 steps)

| Pair | Pearson `r` | MI (bits) | `MI / H(target)` | G-test `p`-value | Flagged Leaked |
| --- | ---: | ---: | ---: | ---: | --- |
| `prev_blank -> switched` | `+1.0000` | `0.6362` | `1.0000` | `0.0` | **Yes** |
| `blank_parity -> polarity` | `-1.0000` | `0.8675` | `1.0000` | `7.12e-90` | **Yes** |
| `age -> polarity` | `-0.0191` | `0.0094` | `0.0109` | `0.7333` | No |
| `tick_parity -> polarity` | `0.0000` | `0.0000` | `0.0000` | `1.0000` | No |

`audit_leakage` returns `passed = False` for V1 (`leaked_features = ["blank_parity", "prev_blank"]`).

## V2 Decoupled Schedule Specification

`examples/research/duet/eimf/signed_schedule.py` exposes:

- `SCHEMA = "eimf.signed-marker-schedule.v2"`
- `v1_schedule(gap_ticks, total_ticks, seed=0) -> dict` (exact V1 regression fixture)
- `v2_schedule(seed, total_ticks, *, mode="irregular", switch_prob=0.04, blank_prob=0.08, initial_polarity=None, dwell_range=(8, 32)) -> dict`
- `toggle_on_blank_accuracy(steps, initial_state=0) -> dict`
- `audit_leakage(schedules, *, metadata=None, alpha=0.001, corr_threshold=0.15, mi_threshold_bits=0.15) -> dict`

Deterministic draws use domain-separated SHA-256 counter hashing (independent of process PRNG state). Each schedule returns `schema`, `seed`, `mode`, `total_ticks`, `switch_prob`, `blank_prob`, `dwell_range`, `initial_polarity`, `switch_ticks`, `blank_ticks`, `steps` (`{tick, blank, polarity, switched, cue_sign, marker_rank}`), and content `sha256`.

Supported V2 modes:
- `irregular`: independent Bernoulli(`switch_prob`) reversals (`tick >= 1`) and independent Bernoulli(`blank_prob`) blanks.
- `blanks_no_reversal`: independent blanks with constant randomized polarity.
- `reversals_no_blank`: independent reversals with zero blanks.
- `steady`: constant randomized polarity with zero blanks.
- `unseen_irregular`: disjoint hash domain with uniform dwell intervals in `dwell_range` (randomized initial phase in `[1, hi]`, eliminating tick-0 phase locking) and independent blanks.

## V2 Empirical Verification (120 Seeds x 160 Ticks = 19,200 Steps per Mode)

Evaluated with `toggle_on_blank_accuracy(steps, initial_state=0)` and `audit_leakage` including independent per-step `age`, `uid`, `tick_parity`, `blank_parity`, `stock`, and `location` metadata (`switch_prob=0.04`, `blank_prob=0.08`, `dwell_range=(8, 32)`):

| V2 Mode | Total Accuracy | Exact 95% CI | Non-Blank Accuracy | Exact 95% CI | Blanks | Switches | Audit Passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `irregular` | `9,798 / 19,200` (`51.03%`) | `[50.32%, 51.74%]` | `9,006 / 17,647` (`51.03%`) | `[50.29%, 51.77%]` | 1,553 | 749 | **True** |
| `blanks_no_reversal` | `9,754 / 19,200` (`50.80%`) | `[50.09%, 51.51%]` | `8,993 / 17,666` (`50.91%`) | `[50.17%, 51.65%]` | 1,534 | 0 | **True** |
| `reversals_no_blank` | `10,004 / 19,200` (`52.10%`) | `[51.39%, 52.81%]` | `10,004 / 19,200` (`52.10%`) | `[51.39%, 52.81%]` | 0 | 761 | **True** |
| `steady` | `8,640 / 19,200` (`45.00%`) | `[44.29%, 45.71%]` | `8,640 / 19,200` (`45.00%`) | `[44.29%, 45.71%]` | 0 | 0 | **True** |
| `unseen_irregular` | `9,534 / 19,200` (`49.66%`) | `[48.95%, 50.37%]` | `8,733 / 17,631` (`49.53%`) | `[48.79%, 50.27%]` | 1,569 | 915 | **True** |

The `steady` result reflects the finite-sample draw across 120 seeds (`54` seeds with `+1`, `66` with `-1`). Across all five modes, toggle-on-blank fails to exceed chance calibration (~50%).

## Leakage-Audit Design and Planted-Leak Sensitivity

`audit_leakage` evaluates both linear association (Pearson `r`) and nonlinear dependence (mutual information in bits via plugin estimator with quantile binning for high-cardinality metadata), plus an explicit **LSB parity check** (`value & 1`) for integer-valued high-cardinality features (`age`, `uid`, `stock`, `location`) so parity-encoded side channels cannot hide inside quantile bins. For `polarity` targets, the G-test effective sample size counts independent regime segments (`len(schedules) + total_switches`) to avoid inflating significance from within-dwell autocorrelation. All p-values apply Bonferroni correction across evaluated tests (including LSB checks).

Automated verification (`test_signed_schedule.py`, 23 tests passed in `1.93s`) confirms:
- Clean V2 schedules pass with zero missing features and zero leaked pairs.
- Planted leaks are individually detected (`passed = False`) for `age`, `uid`, `tick_parity`, `blank_parity`, `stock`, and `location` (LSB parity leak).
- A zero-correlation nonlinear `stock` variance leak (`|r| < 0.05`) is detected via mutual information.
- V1 fails both `prev_blank -> switched` and `blank_parity -> polarity` checks.

## Limitations and Open Items

- `signed_schedule.py` audits schedule and supplied auxiliary metadata streams only; downstream `REV-02` and live W32/D2 runs must supply realized organism `age`, `uid`, `stock`, and `location` metadata from execution traces into `audit_leakage` to rule out runtime side channels.
- Discretized quantile MI with up to 8 bins targets practical leaks (`>= 0.15` bits); weaker covert encodings below threshold or higher-order joint interactions across feature pairs remain outside single-feature checks.
- No live GPU or native C++ changes were made in P0; V1 `controller.hpp` remains unmodified as the reference regression fixture.
