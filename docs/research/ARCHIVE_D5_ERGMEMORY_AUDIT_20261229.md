# Archive Investigation, D5 Rehearsal Benchmark, and ERG-Memory Audit (2026-12-29)

This report records three bounded, read-only/disposable P1 verification slices completed without modifying `PROSPECTIVE.md`, existing EIMF modules, existing `erg_memory/` archives/plans, or running any 512-origin campaign or live GPU job.

- All execution used isolated temporary directories (immediately cleaned up).
- All emitted envelopes carry `execution_authority: false`.
- All committed paths are repository-relative and privacy-clean.

---

## 1. P1 EIMF Deterministic Archive Investigation

**Files added:**
- `examples/research/duet/eimf/archive_investigator.py` (`eimf.archive-investigation.v1`, sealed via `eimf.records.seal`)
- `examples/research/duet/eimf/test_archive_investigator.py`

### Regression Recovery on Donor 169945 (`seed = 1782119077`)

Source: `examples/research/duet/autopilot/lifetime/threshold/feasibility/receipts.jsonl` (raw bytes SHA-256 `387774a8d7e316b6de17ce66e0651b05b638026f9c4e08dbc8b81b64cf32c0bd`; `eimf.records.digest(read_text())` JSON-quoted string digest recorded in `source_sha256`: `58cfb2ddc30295595bf5753a0120942413c6ad8e51b45e4bc9e8d4a96ff64c1d`), filtered to the 3 `scan` rows (`101010`, `01101010`, `01010110`).

- **Training split (lengths 2, 4, 6 only; 16 trajectories, 68 transitions; includes both balanced and unbalanced orders so `total_good_meals` is identifiable):**
  - Exact rational Gaussian elimination recovers `h(t) = -E(t) - h(t-1)` (`a = -1`, `b = -1`, `c = 0`, `is_alternating = true`, `exact_clipped = true`, `0` counterexamples).
  - Symbolic alternating reduction at even steps (`b = -1, c = 0`, `delta_good = +6`, `delta_bad = -8`) derives:
    - **`h(2k) = -18 + 8k - 14g`**, where `g` counts good meals on even (1-indexed) steps.
  - Classification: **`exact_identity`**.
- **Unseen validation split (8 trajectories: archived length-8 matched-suffix pair `01101010` / `01010110` and complements, plus unseen lengths 10 and 12):**

| Model | Expression | Params | Train exact | Train max abs err | Unseen exact | Unseen max abs err | Unseen counterexamples |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `alternating_parity` | `h(2k) = -18 + 8k - 14g` | 3 | 16/16 | 0 | **8/8** | **0** | **0** |
| `last_two_outcomes` | `mean_train(last_2)` | 4 | 1/16 | 41/3 | 0/8 | 89/3 | 8 |
| `last_meal_only` | `mean_train(last_1)` | 2 | 0/16 | 148/9 | 0/8 | 292/9 | 8 |
| `total_good_meals` | `h(2k) = -18 + 17/3k - 14/3good_total` | 3 | 2/16 | 21 | 2/8 | 35 | 6 |
| `constant` | `h(2k) = -127/8` | 1 | 0/16 | 175/8 | 0/8 | 303/8 | 8 |
| `last_three_balances` | `mean_train(E_{2k-2}, E_{2k-1}, E_{2k})` | 13 | 10/16 | 7 | 0/8 | undefined (`10^9` sentinel) | 8 |

- **Matched-suffix falsification:** `01101010` and `01010110` share identical `last_2` (`10`) and identical `last_3_balances` (`(10, 16, 8)`), yet diverge to `h(8) = 0` vs `-28`.
- **Clipping boundary counterexample (retained explicitly):** length-400 all-good sequence clips starting at step `336` (`336, 338..400`), yielding observed `h(400) = -1023` vs unclipped formula `-1218` (`diverged_due_to_clip = true`).

### Interventions, Protected Strata, Fallback, and Follow-Up Spec

- All 5 copy-only interventions (`reset`, `exchange`, `ablation`, `perturbation`, `restoration`) verified on archived scent-0 middle probes (`101010`, `01101010`, `01010110`) against `MOTOR = (0, -2, 0, 0, 1, -1, 0)` and `GAIN = 96`:
  - `factual_winners_differ`, `reset_eliminates_difference`, `ablation_eliminates_difference`, `exchange_transfers_winners`, and `restoration_exact` all pass (`true`) for all 3 orders.
  - Under `delta = +/-1` perturbation: `101010` and `01101010` preserve winners; `01010110` has arm B at `h = 0` so `-1` perturbation crosses the sign boundary (`perturbation_boundary_sensitive = true`, `perturbation_preserved_winners = false`).
- Protected reference strata (`ordinary`, `low_ranked`, `extinct`) are drawn deterministically by SHA-256 alongside `exceptional`, and lost useful mutations (`lost_parity_unit`) are retained explicitly.
- Optional consultation defaults to `fallback_deterministic` when absent, raising, or returning malformed / authority-claiming output; valid advisory payloads remain strictly `advisory_only`.
- Emits sealed read-only Autopilot follow-up spec (`eimf.archive-followup.v1`, `sha256 = e76fe7bccdae4e1acb64b805c7437125a2fa02c65f7b0f4cb72ebe3ddc8334df`, `requires_fresh_origins = true`).

---

## 2. P1 D5 `PROSPECTIVE.md` Verification & 3-Arm Native Rehearsal Benchmark

**Files added:**
- `examples/research/duet/autopilot/lifetime/pairing/rehearsal_benchmark.py` (`duet.pairing.rehearsal_benchmark.v1`)
- `examples/research/duet/autopilot/lifetime/pairing/test_rehearsal_benchmark.py`

**Pinned untouched files:**
- `PROSPECTIVE.md`: `db3e8e0ebabe116e5c3b0dfdf929175b7f61b3864e6d340c6bc07a9383b59da0`
- `pilot/operation.hpp`: `2d59f0e6d934c5a19b4f616b1ae5752848d98224eb2686215ef3bdcf602c77d9`

### Isolated Pairing Operation Checks

- `examples/research/duet/autopilot/lifetime/pairing/test_pairing.py`: `4/4 passed`.
- `examples/research/duet/autopilot/lifetime/pairing/pilot/test_operation.py`: `4/4 passed` (`17` worlds, `48,838` isolated one-birth records).

### Bounded Native 3-Arm Living Rehearsal (1 Seed, NOT 512 Origins)

Compiled unmodified `pilot/operation.hpp` via the real D5 CPU recurrence route (`driver.customize` / `opening.build`) inside a temporary directory and ran historical rehearsal seed `2937091394` across the full `57,600` prefix + `7,200` active window (`57,601..64,800`) + `7,200` post-restoration window (`64,801..72,000`). This historical seed is strictly a rehearsal fixture and is excluded from any fresh 512-origin pilot.

| Metric | Measured value |
| --- | ---: |
| Compile time / binary size | `5.373 s` / `278,768 B` |
| Run wall time (`57,600` prefix + 3 arms × `14,400` ticks + restore check) | `17.5262 s` (`22.9211 s` total) |
| Child CPU time (user / sys) | `22.526 s` / `0.1958 s` |
| Child peak RSS | `344,068,096 B` (`328.1 MiB`) |
| Uncompressed snapshots (entry / tick `64,800` / tick `72,000`) | `1,731,860 B` / `1,750,430 B` / `1,827,380 B` |
| Entrants at `57,600` | `512` |
| Live at `72,000` (`ordinary` / `sham` / `intact`) | `487` / `487` / `512` |
| `sham_exact_all_ticks` (all `14,400` post-fork ticks) | `true` |
| `restore_byte_identical` (disk save at `64,800` → restore → `72,000`) | `true` |
| `zero_post_window_overrides` (`64,801..72,000`) | `true` |
| `ordinary_eligible` / `sham_installed` | `15,955` / `15,955` |
| `intact_eligible` / `intact_installed` / `intact_changed_pairs` | `15,040` / `15,040` / `6,183` |
| Selector split (`0` / `1`) | `7,535` / `7,505` |
| `donor_matches_verified` / `ordinary_records` / `final_records` / `slot_reuses` | `87,888` / `43,944` / `43,944` / `34,008` |
| First eligible / first changed tick | `57,601` / `57,601` |
| Total fees (`ordinary` / `sham` / `intact`) | `233,671` / `233,671` / `200,909` |

**Extrapolation only (NOT launched, `execution_authority: false`):** 512 serial origins would cost roughly `8,973.4 s` wall (`~2.49 h`), `11,633.6 s` CPU (`~3.23 h`), and `2,718,551,040 B` (`~2.53 GiB`) of uncompressed checkpoints (excluding any extra loss-sample checkpoints). Timing extrapolations (`estimated_serial_wall_seconds`, `estimated_serial_cpu_seconds`), `compile_seconds`, `binary_bytes`, `total_wall_seconds`, CPU times, RSS, and per-seed timings are isolated inside `execution_metadata` (digested as `execution_metadata_sha256`), separate from the deterministic `scientific_sha256` payload (`protocol`, pins, per-seed simulation counts/flags/bytes, deterministic checkpoint-byte extrapolation, and `power_audit`).

### Exact Binomial Power Audit (`assigned = 512`, `alpha = 0.05` two-sided, `family = 1`)

Reuses `tools.assist.power.sensitivity` directly for H0 = 50% and computes exact binomial tail mixtures for keeping the exact 95% Clopper-Pearson CI lower bound above 60%.

| Informative rate | Expected non-ties | Sign test vs 50% at 75% | Sign test vs 50% at 60% | LCB95 > 60% (true = 65%) | LCB95 > 60% (true = 70%) | LCB95 > 60% (true = 75%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.02 | 10.24 | **24.87%** | 4.84% | 1.92% | 3.96% | 7.70% |
| 0.05 | 25.60 | 66.44% | 12.14% | 4.83% | 12.72% | 27.71% |
| 0.10 | 51.20 | **94.65%** | **25.52%** | 8.23% | 26.15% | 56.04% |
| 0.15 | 76.80 | 99.33% | 37.48% | 11.58% | 39.31% | 75.90% |
| 0.20 | 102.40 | 99.93% | 48.88% | 15.18% | 51.75% | 88.01% |

- Published `PROSPECTIVE.md` examples (`~94.6%` at 10%, `~24.9%` at 2%) evaluate **75% vs 50% only** and **do NOT establish power for the 60% practical target** (`published_75_establishes_60_power = false`).
- Informative origins required for **90% power** to keep exact 95% CI lower bound `> 60%`: `989` (true = 65%), `241` (true = 70%), `103` (true = 75%).
- **Endpoint-only `>=26/512` rule:** `evaluate_endpoint` enforces `early_stopping_permitted = false` unconditionally. Any interim look (`completed + missing < 512`) returns `ENDPOINT_ONLY_INCOMPLETE` / `WITHHELD_INCOMPLETE`; any missing row withholds the verdict and publishes extreme bounds.

---

## 3. P1 ERG-Memory Exception & 4-Category Per-Origin Export Audit

**Files added:**
- `examples/research/duet/experience/erg_memory/exception_reconcile.py` (`erg_memory.exception_reconciliation.v1`)
- `examples/research/duet/experience/erg_memory/test_exception_reconcile.py`

### `data/exception.json` Reconciliation (Read-Only)

- `state = "held"`, `audit_state = "not_started"`, `terminal_reason = "gpu_telemetry_unknown"`, `updated_at = "2026-12-28T20:09:17Z"`, `native_receipt_sha256 = null`, `contributes_evidence = false`.
- `source_revision = "28ef4430de03ecb5f81602c1108c3e88e4670c88"`.
- `engine_sha256 = "134232be2ef8b2263668a2ec01992acc9f1bfad4fc58f1644ffa36100cc4ef51"`.
- `plan_sha256 = "b333bbd489910352e89aa56ee821f06cb6e14dc394d8aa538160fd3034496cd9"`.
- `native_plan_sha256 = "13f43f86fa8d99f849a9612105b4f96f4b31be63ffe44c78e9c2927eb6388b00"` (independently verified against `verify.native_digest(plan)`).
- Progress: `22,400 / 49,152` assigned rows (`175` committed batches × `128` batch width = `22,400`, `45.5729%` complete, `26,752` uncommitted rows, `128` last-observed uncertified in-flight rows; `charged_gpu_seconds = 0`, `attempted_gpu_seconds = 0`, `failed_attempts = 0`).
- Control arm: `blank_lag3` (`1` survivor in verified `blank8192.json`). All `5` registered intersections against `LB` (`blank_exchange`, `copy`, `fresh`, `copy_exchange`, `fresh_exchange`) remain unresolved.

### Independent Exact Rational Linear System & `DURATION.md` Bounds

Across the **15 completed 8,192-origin panels** (`blank8192`, `copy8192`, `cross_blank`, `cross_copy`, `cross_fresh`, `fresh8192`, `fresh_marks`, `intact_lag`, `mark_intact`, `mark_lag`, `rc_links`, `rf_links`, `row_lag`, `wc_links`, `wf_links`):

- Independent exact `Fraction` RREF solver matches `exchange/sums.py` at **`rank = 13`** (identifying all 13 arm totals in `sums.ARMS` except separate `WF`/`RF`):
  - `blank = 115,232,152`, `blank_lag3 = 113,559,253`, `blank_exchange = 115,173,041`
  - `copy = 115,785,263`, `copy_withdraw = 115,467,898`, `copy_row3 = 115,710,189`, `copy_lag3 = 113,506,984`, `copy_exchange = 115,801,895`
  - `fresh = 115,079,692`, `fresh_withdraw = 114,847,642`, `fresh_row3 = 114,940,480`, `fresh_lag3 = 113,380,816`, `fresh_exchange = 115,041,202`
- `sums.development()` confirms non-empty feasible intervals (`low <= high`) for the implied shared pre-challenge development ticks (`total - challenge_ticks`, not bounds on the full logical totals themselves): `blank: [106,105,550, 113,486,516]` (full `blank = 115,232,152`), `copy: [106,047,951, 113,418,907]` (full `copy = 115,785,263`), `fresh: [105,932,753, 113,311,483]` (full `fresh = 115,079,692`).
- `sums.py` reports `separate_checks = 0` because `subtract()` requires `exception.json` to separate `LB` and `XB`, even though the committed `rc_links`/`rf_links`/`wc_links`/`wf_links` panels already resolve the full rank-13 system directly. Direct subtraction checks agree for `XF = 115,041,202`, `XB + F = 230,252,733`, `B = 115,232,152`, `LB + XB = 228,732,294`, and `LF = 113,380,816`.
- **`DURATION.md` shared-failure joint claim verdict: `unresolved`** (`duration_joint_prediction_verdict = "unresolved"`, `duration_joint_prediction_positive_lb_established = false`). All four aggregate lower bounds are strictly negative while all four upper bounds are strictly positive; **negative lower bounds from incomplete/aggregate data cannot establish a positive shared-failure lower bound and do not falsify the underlying claim** (`separate_checks = 0` and all `5` `LB = 1` intersections remain unresolved, and `blank_exchange_vs_blank_lag3` also lacks paired `left_only`/`right_only` counts). Under `DURATION.md`'s literal non-positive-lower-bound clause, the positive-lower-bound criterion is unmet, not falsified:
  - `blank_vs_blank_lag3`: `+1,672,899` ticks, bounds `[-54,981, +1,672,899]` (`120` left-only / `0` right-only) — `unresolved`
  - `blank_exchange_vs_blank_lag3`: `+1,613,788` ticks, bounds `[-70,895, +1,628,187]` (`null` / `null` left-/right-only survivors) — `unresolved`
  - `fresh_vs_fresh_lag3`: `+1,698,876` ticks, bounds `[-43,403, +1,698,876]` (`121` left-only / `0` right-only) — `unresolved`
  - `fresh_exchange_vs_fresh_lag3`: `+1,660,386` ticks, bounds `[-67,494, +1,660,386]` (`120` left-only / `0` right-only) — `unresolved`
- **`data/fresh_marks.json` verified complete (`16,384 / 16,384`):** `fresh_withdraw = 105`, `fresh_row3 = 111`, `retained = 94`, `losses = 11`, `gains = 17`, `neither = 8,070`, `net = +6` (`+0.07324 pp`); 3-way bounds: `all_three = [88, 94]`, `intact_and_all_without_row3 = [1, 7]`, `intact_and_row3_without_all = [11, 17]`, `either_removal_but_not_intact = [10, 16]`.
- **Digest separation:** `exception_reconcile.build_audit_report()` isolates `updated_at`, `charged_gpu_seconds`, `attempted_gpu_seconds`, and `failed_attempts` into `execution_metadata` (`execution_metadata_sha256`), separate from the deterministic `scientific_sha256` payload.

### 4-Category Per-Origin Export & Insufficiency Proof

Schema `erg_memory.four_category_entry_export.v1` enforces exact fields `consistent_copy_winners`, `copy_winners_where_fresh_entered`, `consistent_fresh_winners`, and `fresh_winners_where_copy_entered` alongside `assigned_origins`, `copy_entrants`, `fresh_entrants`, `joint_entrants`, and SHA-256 digest (`execution_authority = false`).

Constructive witness on the committed `lineage/blocks/entry.json` full totals (`assigned_origins = 8,192`, `copy_entrants = 1,841`, `fresh_entrants = 1,839`, fixed `joint_entrants = 1,500`, `consistent_copy_winners = 100`, `consistent_fresh_winners = 50`):
- High cross-entry witness (`sha256 = 399a346e...`): `(copy_winners_where_fresh_entered, fresh_winners_where_copy_entered) = (100, 50)`.
- Zero cross-entry witness (`sha256 = 52261603...`): `(copy_winners_where_fresh_entered, fresh_winners_where_copy_entered) = (0, 0)`.
- Both satisfy every marginal and set-inclusion constraint — proving a marginal joint-entry table alone is insufficient.

### Closed vs Unresolved

- **Closed from committed data:** `data/exception.json` accounting/digest verification; rank-13 independent rational solve matching `sums.py`; `fresh_marks.json` verification and 3-way bounds; computation of the 4 aggregate `DURATION.md` shared-failure bounds (all lower bounds `< 0`, all upper bounds `> 0`, verdict `unresolved` — positive lower bound not established, underlying claim not falsified); constructive insufficiency proof and 4-category per-origin export schema/validator.
- **Unresolved (requires custodian export or resumed audited GPU execution):** remaining `26,752` rows of `exception.json`; all `5` registered intersections against `LB = 1`; paired `left_only`/`right_only` counts for `blank_exchange_vs_blank_lag3`; `sums.subtract()` separate check (`separate_checks = 0`); `DURATION.md` shared-failure joint claim (negative lower bounds `-54,981`, `-70,895`, `-43,403`, `-67,494` from incomplete/aggregate data cannot establish a positive shared-failure lower bound and do not falsify the underlying claim); actual empirical 4-category per-origin export counts from the custodian's private per-origin table.

---

## 4. Verification Commands & Status

- `pytest -q -ra -o addopts= examples/research/duet/eimf/test_archive_investigator.py examples/research/duet/autopilot/lifetime/pairing/test_rehearsal_benchmark.py examples/research/duet/autopilot/lifetime/pairing/test_pairing.py examples/research/duet/experience/erg_memory/test_exception_reconcile.py` → **`17 passed in 25.07s`**.
- `unittest -v examples.research.duet.autopilot.lifetime.pairing.pilot.test_operation` → **`4 passed in 1.954s`**.
