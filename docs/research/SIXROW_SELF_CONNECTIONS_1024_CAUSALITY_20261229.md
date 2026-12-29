# Six-Row Native Self-Connections: 1,024-Origin Reproducibility, Extended Horizons, and Causal Diagonal Ablation (2026-12-29)

This report presents Steps 1 and 3 of the native `<= 6`-row self-connection study (`examples/research/duet/sixrow/recurrence_scale.py`, schema `eiel.sixrow_self_connections_1024_causality.v1`, **`scientific_sha256 = 30148a3242fac0fc9f510d8f26eebffa7b01d427f0673de0a0139aaf1ff46f71`**):
1. **Step 1 — 1,024-origin reproducibility and extended horizons:** 1,024 fresh independent paired origins (`self_connections=False` [`j < i`] vs `True` [`j <= i`]) run through `4,096` ticks (sampled at `[0, 256, 512, 1024, 2048, 4096]`) plus a preregistered random `128`-origin × `8,192`-tick paired subset (sampled at `[0, 1024, 2048, 4096, 8192]`), strictly using unchanged native energy inputs (`input_mode = "native_energy"`, `growth_mode = "silent_copy"`).
2. **Step 3 — Selective diagonal ablation causality:** All `740` surviving `self_connections=True` worlds carrying nonzero diagonal edges (`diag_nonzero_agents > 0`) at `fork_horizon = 1,024` ticks were forked into four matched checkpoint arms (`intact`, `sham`, `diag_ablated`, `diag_flipped`) for `2,048` post-fork ticks under `freeze_mutations = True` (pure causal effect of already-evolved self-connections without mutation drift), plus a preregistered random `64`-origin `freeze_mutations = False` mutation-on recovery check.

## Constraints, Provenance, and Scope

- **Strict native constraints preserved:** `1 <= rows <= 6` (`init_rows = 2`, `max_rows = 6`), `input_mode = "native_energy"` (`externally_supplied_computation = False`, `native_sensors_unchanged = True`, zero external `cue * obs_fb` multiplication, unchanged native `features[8]` scent), `growth_mode = "silent_copy"`, zero external 96-byte state tables, `ref_pol == 0` across every slot.
- **Backward compatibility:** Default `self_connections = False` remains unchanged in `contract.py`, `runner.py`, and `pilot.py`. Minimal opt-in `freeze_mutations: bool = False` support was added via `serial_ex` (`host.cpp`), `advance_ex` (`device.cu`, clearing `kMutation` in both `uniform_capability_mask` and `science_world_control[kScienceCapabilityMask]`), and `runner.resume_from_checkpoint(..., freeze_mutations=False)` without changing `Config` (136 B), `Overlay`, or `DUET_SIXROW_CKPT_V1` ABI layouts.
- **No qualification or commissioning claim:** All outputs carry `experimental_status = "unqualified"`, `erg_commissioned = False`, and `execution_authority = False`.
- **No historical files touched:** `genes.hpp`, `full_evolution_v2.cu`, `duplication/recurrence/*`, `shared/controller.hpp`, `eimf/d2.py`, and all V1/Wave 1 files remain untouched.
- **Hash separation:** Deterministic `scientific_sha256` (`30148a3242fac0fc9f510d8f26eebffa7b01d427f0673de0a0139aaf1ff46f71`) strictly excludes timing, backend, batch width, build hash, and temp directory metadata (`execution_metadata_sha256 = f56fdf2de9ca35b0f17e7479599581339949ee45645141aaa746b22bc55fb39b`).
- **Fresh disjoint origins:** `origin_base = 820,000,001`, `origin_stride = 1,009`, `n_origins = 1,024` (`820,000,001..821,032,208`), strictly disjoint from the Wave 2 256-origin pilot (`1,300,000,003..1,300,257,298`) and the Item 4 64-origin preview (`1,400,000,009..1,400,063,576`). Shared seeds/ecology/schedule match Item 4 verbatim (`field_seed = 401,009`, `schedule_seed = 502,027`, `p_bad = 0.55`, `good_marker_p_bad = 0.0`, `cue_reliability = 1.0`, `uptake_base = 8`, `carrying_base = 80`, `growth_base = 4`, `controller_cost = 1`, `mutation_prob_per_1024 = 8`, `resize_prob_per_1024 = 24`, `schedule.mode = "unseen_irregular"`).
- **Preregistered random protected cohort:** `256 / 1,024` (`25.00%`), SHA-256 over `("protected", seed=2026122903, origin)`, `protected_origins_sha256 = 81c34a723fbacab2803df892a29de56a1be2fc0a9574c9b839018c4a64aedb74`. Extended `8,192`-tick subset uses the first `128` sorted members of this preregistered random cohort (zero survivorship selection).
- **Execution provenance (CUDA `sm_75`, GTX 1660 Ti, `batch_width = 256`, `dispatch_ticks = 64`):**
  - `source_sha256`: `e9ee963e04ed66dcba91a709dd19479719a8d2cc7995b65e378fe601766a8ca4`
  - `build_sha256`: `2c0cea152ceef67e27810523e78a3a2dcc07ef9910fc3096210f738ba810f0e8`
  - 16-origin × 4,096-tick benchmark probe (`batch_width = 16`): `0.62s` kernel (`79,478` wt/s), `7.65s` wall (`3/16` surviving, `3/3` with nonzero diagonals).
  - Full run timings: `main_false = 12.54s`, `main_true = 17.67s`, `extended_8192 = 5.68s`, `causal_ablation (n=740 frozen + n=64 recovery) = 62.81s`, total wall including parity and bootstrap (`n_boot = 5,000`) = `131.72s`.
  - Overlap check between main `1,024 × 4,096` and extended `128 × 8,192` at ticks `[1024, 2048, 4096]`: `consistent_with_main_at_overlap = True`.

## Exact CPU == CUDA (`sm_75`) Parity Verification

Parity was verified directly on two nonzero-diagonal origins (`820,000,001` and `820,001,010`) from the 1,024-origin panel:
- **Panel parity (`0 -> 288` ticks):**
  - `self_connections = False`: `exact_parity = True` (`820000001`: `764c721b...`, `820001010`: `9670ae47...`).
  - `self_connections = True`: `exact_parity = True` (`820000001`: `4db8c965...`, `820001010`: `26161e2a...`).
- **Four-arm frozen causal ablation parity (`fork_tick = 256`, `post_fork_ticks = 32`, `freeze_mutations = True`):**
  - `exact_parity = True` across all 4 arms (`intact`, `sham`, `diag_ablated`, `diag_flipped`) on both origins.
  - Non-vacuous diagonal edits verified: `49` and `53` nonzero-diagonal living slots (`163` and `175` `link(i, i)` alleles zeroed/flipped).
  - `intact_equals_sham_all = True`, `max_frozen_mutation_delta = 0`, `ablated_diverged_end_count = 2/2`, `flipped_diverged_end_count = 2/2`.

## Step 1: 1,024-Origin Longitudinal Results (`horizon = 4,096`)

All statistics below include **all 1,024 assigned origins** (extinctions included, `missing = 0`). Paired intervals use deterministic percentile bootstrap (`5,000` replicates) and exact two-sided binomial sign tests; survival rates carry exact Clopper-Pearson 95% CIs (`yield_bounds.interval`). When `self_connections = False`, `diag_copies`, `diag_nonzero_agents`, and all `lag7_*_delta` counts were strictly `0` across all `1,024` origins and every horizon.

| Tick | Surv. `False` (`k/1024`, CP95) | Surv. `True` (`k/1024`, CP95) | Surv. Δ (`CI95`, `W/T/L`, exact `p`) | Phys. Ticks Δ (`CI95`, `p`) | Births Δ (`CI95`, `p`) | Net Energy Δ (`CI95`, `p`) | Good Gather Δ (`CI95`, `p`) | Max Depth `F / T` (Δ) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1024 (100.0%) | 1024 (100.0%) | +0.0000 ([0.0000, 0.0000], 0/1024/0, 1.0) | +0.0 ([0.0, 0.0], 1.0) | +0.0 ([0.0, 0.0], 1.0) | +0 ([0, 0], 1.0) | +0.0000 (1.0) | 0.00 / 0.00 (+0.00) |
| 256 | 1024 (100.0%) | 1024 (100.0%) | +0.0000 ([0.0000, 0.0000], 0/1024/0, 1.0) | +0.0 ([0.0, 0.0], 1.0) | +52.0 ([+46.5, +57.4], 2.46e-71) | +7,358 ([+6,705, +8,019], 2.95e-83) | −0.0056 ([−0.0075, −0.0037], 8.85e-07) | 3.73 / 5.18 (+1.45) |
| 512 | 818 (79.88%, [77.29, 82.30]) | 971 (94.82%, [93.28, 96.10]) | **+0.1494** ([+0.1230, +0.1758], 183/811/30, 5.69e-28) | +10.8 ([+8.8, +12.8], 6.46e-26) | +128.7 ([+113.8, +143.5], 1.70e-53) | +19,773 ([+17,725, +21,789], 6.80e-62) | −0.0074 ([−0.0096, −0.0053], 1.42e-08) | 5.53 / 8.40 (+2.87) |
| 1024 | 532 (51.95%, [48.84, 55.05]) | 741 (72.36%, [69.51, 75.08]) | **+0.2041** ([+0.1660, +0.2412], 331/571/122, 2.35e-23) | +108.1 ([+91.4, +125.2], 2.51e-25) | +421.8 ([+367.2, +471.7], 1.50e-48) | +64,557 ([+57,389, +71,967], 1.88e-47) | −0.0058 ([−0.0079, −0.0036], 1.42e-08) | 9.16 / 15.33 (+6.16) |
| 2048 | 491 (47.95%, [44.85, 51.06]) | 718 (70.12%, [67.21, 72.91]) | **+0.2217** ([+0.1826, +0.2607], 348/555/121, 1.66e-26) | +328.9 ([+272.1, +384.3], 3.75e-26) | +1,304.3 ([+1,156.3, +1,451.4], 3.27e-46) | +201,069 ([+177,704, +224,553], 2.14e-45) | +0.0008 ([−0.0012, +0.0028], 6.52e-02) | 16.42 / 27.77 (+11.36) |
| 4096 | **75 (7.32%, [5.80, 9.09])** | **156 (15.23%, [13.09, 17.58])** | **+0.0791** ([+0.0527, +0.1055], 136/833/55, 4.19e-09) | **+623.7** ([+524.2, +722.7], 6.27e-24) | **+1,758.7** ([+1,550.3, +1,967.9], 2.14e-45) | **+312,609** ([+277,123, +348,573], 2.14e-45) | **+0.0035** ([+0.0015, +0.0054], 1.54e-04) | **3.59 / 8.17 (+4.57)** |

- **Terminal means (`T = 4,096`):** `physical_ticks` `1,801.9` (`False`) vs `2,425.6` (`True`); `births` `1,845.0` vs `3,603.8`; `net_energy` `375,994` vs `688,603`; `good_gather_rate` `0.8932` vs `0.8967`. Note `max_gen_depth` summarizes currently living terminal agents (`0` for extinct origins).
- **Protected random subset check (`256 / 1,024` at `T = 4,096`):** `False = 13/256 (5.08%)`, `True = 35/256 (13.67%)`, `Δ = +0.0859`, closely tracking the full panel (`+0.0791`).
- **Temporal shift in `good_gather_rate`:** Early (`T = 256..1,024`), `self_connections = True` gathers slightly **more** spoiled food than `False` (`Δ = −0.0056` to `−0.0074`, `p <= 8.85e-07`), while already strongly increasing births and net energy; the gather-purity difference crosses zero near `T = 2,048` (`+0.0008`, `p = 0.065`) and becomes slightly positive by `T = 4,096` (`+0.0035`, `p = 1.54e-04`).

### Diagonal Evolution and Lag-7 Counterfactual Totals (`self_connections = True`, `n = 1,024`)

| Tick | Origins w/ `diag != 0` | Living `diag != 0` Agents | Cumul. `diag_copies` | Living `diag +1` / `-1` Edges | `% diag = -1` | Cumul. `lag7_hidden_delta` | Cumul. `lag7_score_delta` | Cumul. `lag7_action_delta` (`origins`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1,024 | 251,691 | 0 | 209,922 / 209,548 | 50.0% | 0 | 0 | 0 (0) |
| 256 | 1,024 | 64,746 | 4,429 | 57,900 / 52,382 | 47.5% | 6,608,765 | 272,865 | 190,038 (1,024) |
| 512 | 967 | 57,364 | 9,849 | 48,662 / 54,386 | 52.8% | 13,170,165 | 447,257 | 317,048 (1,024) |
| 1,024 | 740 | 117,329 | 28,544 | 105,067 / 118,522 | 53.0% | 36,136,987 | 988,685 | 702,014 (1,024) |
| 2,048 | 718 | 202,557 | 87,966 | 193,240 / 215,802 | 52.8% | 122,882,093 | 2,888,304 | 2,028,930 (1,024) |
| 4,096 | 155 | 29,996 | 119,149 | 18,837 / 49,848 | **72.6%** | 189,264,902 | 4,963,449 | 3,516,305 (1,024) |

Note the progressive enrichment of negative self-connections (`diag = -1`): from `50.0%` at random founding (`T = 0`) to `72.6%` at `T = 4,096` (and `82.5%` at `T = 8,192` below).

## Step 1 (Extended Horizon): Preregistered 128-Origin × 8,192-Tick Subset

| Tick | Surv. `False` (`k/128`, CP95) | Surv. `True` (`k/128`, CP95) | Surv. Δ (`CI95`, `W/T/L`, `p`) | Phys. Ticks Δ (`CI95`, `p`) | Births Δ (`CI95`, `p`) | Net Energy Δ (`CI95`, `p`) | Good Gather Δ (`CI95`, `p`) | Max Depth `F / T` (Δ) | `diag +1 / -1` (`% -1`) | `lag7_action_delta` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 128 (100.0%) | 128 (100.0%) | +0.0000 | +0.0 | +0.0 | +0 | +0.0000 | 0.00 / 0.00 (+0.00) | 26,357 / 26,161 (49.8%) | 0 |
| 1024 | 52 (40.62%, [32.04, 49.66]) | 101 (78.91%, [70.81, 85.62]) | +0.3828 ([+0.2578, +0.5000], 63/51/14, 1.41e-08) | +195.9 ([+146.1, +244.8], 8.07e-09) | +566.7 ([+407.5, +723.2], 1.10e-10) | +88,044 ([+66,647, +109,857], 7.78e-12) | −0.0076 ([−0.0136, −0.0018], 6.30e-02) | 7.75 / 16.77 (+9.02) | 14,220 / 16,967 (54.4%) | 100,251 |
| 2048 | 49 (38.28%, [29.83, 47.28]) | 99 (77.34%, [69.11, 84.27]) | +0.3906 ([+0.2734, +0.5078], 64/50/14, 8.58e-09) | +594.7 ([+423.8, +759.5], 7.72e-09) | +1,842.8 ([+1,390.7, +2,287.8], 7.78e-12) | +284,016 ([+215,400, +354,082], 7.78e-12) | −0.0026 ([−0.0076, +0.0023], 7.91e-01) | 13.42 / 30.50 (+17.08) | 27,114 / 31,410 (53.7%) | 291,522 |
| 4096 | 7 (5.47%, [2.23, 10.94]) | 22 (17.19%, [11.10, 24.86]) | +0.1172 ([+0.0469, +0.1953], 20/103/5, 4.08e-03) | +1,048.1 ([+752.0, +1,344.7], 3.05e-09) | +2,585.4 ([+1,961.7, +3,227.5], 2.99e-11) | +457,023 ([+342,272, +566,638], 7.78e-12) | +0.0020 ([−0.0028, +0.0067], 5.36e-01) | 2.29 / 10.25 (+7.96) | 1,644 / 10,327 (86.3%) | 582,648 |
| 8192 | **5 (3.91%, [1.28, 8.88])** | **17 (13.28%, [7.93, 20.41])** | **+0.0938** ([+0.0312, +0.1641], 16/108/4, 1.18e-02) | **+1,471.3** ([+955.5, +1,989.4], 6.33e-09) | **+3,746.0** ([+2,661.3, +4,927.6], 1.10e-10) | **+605,245** ([+438,544, +775,672], 7.78e-12) | +0.0020 ([−0.0031, +0.0070], 6.59e-01) | **3.15 / 13.82 (+10.67)** | 3,310 / 15,609 (**82.5%**) | 1,434,271 |

Longer-horizon persistence replicates cleanly through `8,192` ticks (`3.40×` survival ratio, `+1,471.3` physical ticks, `+3,746.0` births, `+605,245` net energy, `diag_copies = 23,357`, `17/17` surviving `True` worlds carry nonzero diagonals).

## Step 3: Causal Selective Diagonal Ablation (`n = 740`, `freeze_mutations = True`)

### Fork-Horizon Selection and Isolation Verification

- Candidate surviving counts in `self_connections = True` (`n = 1,024`):
  - **`T = 1,024`: `741` alive, `740` with `diag_nonzero_agents > 0`** (selected — richer surviving set).
  - `T = 2,048`: `718` alive, `718` with `diag_nonzero_agents > 0`.
- All `740` qualifying checkpoints at `T = 1,024` were forked into four matched arms for `2,048` post-fork ticks (`1,024 -> 3,072`, with washout probe at `1,040`):
  - `intact`: raw evolved checkpoint.
  - `sham`: passed through identical unpack/repack/seal/restore loop with zero edits — **`intact == sham` bit-for-bit on `740 / 740` origins** at fork, washout (`1,040`), and end (`3,072`).
  - `diag_ablated`: selectively zeroed `link(i, i)` alleles on both diploid strands and `diag[i]` across all living agents (`0` forbidden/off-diagonal/sensory/motor/W32/`net`/`hist`/`sched` bytes modified). Verified `max_ablated_diag_nonzero_end = 0` and **`max_ablated_post_washout_lag7 = 0`** across `[1040, 3072]` (mean `24.7` pre-washout `lag7_action_delta` occurred strictly during `[1024, 1040]` from pre-fork `h`).
  - `diag_flipped`: selectively negated `link(i, i)` alleles and `diag[i] -> -diag[i]` on all living agents (`0` forbidden bytes modified; preserves nonzero self-feedback magnitude while inverting sign).
- Mutation freeze gate: **`max_frozen_mutation_delta = 0`** (zero native mutations and zero controller mutations across all `740 × 4` post-fork runs).

### Paired Causal Effects (`n = 740` Forked Origins, `1,024 -> 3,072`)

| Metric (post-fork delta) | `intact` mean | `diag_ablated` mean | `intact - diag_ablated` (`CI95`, `W/T/L`, exact `p`) | `diag_flipped` mean | `intact - diag_flipped` (`CI95`, `W/T/L`, exact `p`) |
|---|---:|---:|---:|---:|---:|
| Survival (`T=3,072`) | 220/740 (29.73%, [26.46, 33.17]) | 199/740 (26.89%, [23.73, 30.24]) | +0.0284 ([−0.0068, +0.0635], 96/569/75, 1.26e-01) | 200/740 (27.03%, [23.86, 30.38]) | +0.0270 ([−0.0081, +0.0608], 96/568/76, 1.47e-01) |
| Post-fork ticks | 1,831.7 | 1,796.3 | **+35.4** ([+19.9, +52.0], 315/188/237, 1.03e-03) | 1,762.6 | **+69.1** ([+46.7, +93.2], 328/162/250, 1.34e-03) |
| Post-fork births | 3,604.5 | 3,035.2 | **+569.3** ([+489.7, +652.0], 482/41/217, 5.02e-24) | 3,255.4 | **+349.0** ([+255.4, +444.2], 433/16/291, 1.47e-07) |
| Post-fork net energy | 705,665 | 609,477 | **+96,188** ([+84,477, +108,174], 556/32/152, 6.22e-55) | 639,868 | **+65,796** ([+50,627, +81,677], 478/8/254, 9.79e-17) |
| Spoiled-gather rate | 0.0977 | 0.1040 | **−0.0063** ([−0.0081, −0.0045], 208/32/500, 1.26e-28) | 0.1000 | **−0.0023** ([−0.0045, −0.0002], 323/8/409, 1.66e-03) |
| `lag7_action_delta` | 2,957.4 (pw 2,939.4) | 24.7 (pw **0.0**) | **+2,932.6** ([+2,610.1, +3,283.7], 656/47/37, 1.80e-147) | 2,122.4 (pw 1,856.9) | +835.0 ([+413.5, +1,274.9], 391/7/342, 7.62e-02) |
| State digest diverged | — | 740/740 wash & end | — | 740/740 wash & end | — |
| Washout action mismatch (`T=1,040`) | — | 0.1095 ([0.1006, 0.1194], 648/92/0, 1.71e-195) | — | **0.5192** ([0.4999, 0.5393], 729/11/0, 7.08e-220) | — |
| Post-fork `action_mix_l1` | — | 0.0719 ([0.0649, 0.0793], 709/31/0, 7.43e-214) | — | 0.1037 ([0.0933, 0.1143], 734/6/0, 2.21e-221) | — |

**Key causal insight:** Under completely frozen mutations (`max_frozen_mutation_delta = 0`), selectively removing already-evolved diagonal alleles causes immediate behavioral divergence (`740/740` worlds), eliminates all post-washout lag-7 action effects (`0.0`), increases spoiled-gather rate (`+0.63 pp`), reduces post-fork births (`−569.3`), reduces post-fork ticks (`−35.4`), and drops net energy by **`−96,188`** (`556` intact wins vs `152` losses, `p = 6.22e-55`). Inverting diagonal sign (`diag_flipped`) produces a nearly `5×` larger immediate washout action mismatch (`0.5192` vs `0.1095`) and larger tick loss (`−69.1` vs `−35.4`), while yielding a smaller mean net-energy penalty (`−65,796`) and smaller spoiled-gather shift (`+0.23 pp`) than zeroing — consistent with heterogeneous sign roles (where some lineages benefit from inverting `+1` loops toward `-1`, matching the late-horizon shift to `72.6%` `-1` at `T = 4,096`). Post-fork **survival** over `1,024 -> 3,072` with mutations frozen remains **unresolved** (`+0.0284`, `CI95 [-0.0068, +0.0635]`, `p = 0.126`).

### Explicit Per-Origin Counterexamples (`n = 740`, frozen)

- `diag_ablated` **helped** net energy in `152 / 740` (`20.5%`), births in `217 / 740` (`29.3%`), ticks in `237 / 740` (`32.0%`), and survival in `75 / 740` (`10.1%`).
- `diag_ablated` produced **zero outcome difference** (identical post-fork ticks, births, and net energy, e.g. rapid post-fork extinction before divergence altered aggregate counts) in `32 / 740` (`4.3%`; `0 / 740` identical bit-level state digest).
- `diag_flipped` **helped** net energy in `254 / 740` (`34.3%`) and survival in `76 / 740` (`10.3%`).
- Notable top-5 counterexamples where `diag_ablated` strongly outperformed `intact` on net energy:
  - `820004037`: `ΔnetE = −500,653`, `Δbirths = −2,489`, yet `Δticks = +255`, `Δsurv = +1` (classic boom-bust over-foraging under ablation; `24` `+1` / `20` `-1` edges at fork).
  - `820656860`: `ΔnetE = −324,865`, `Δbirths = −1,128`, `Δticks = −18` (`63` `+1` / `121` `-1` edges).
  - `820337007`: `ΔnetE = −262,776`, `Δbirths = −1,238`, `Δticks = −272`, `Δsurv = −1` (`45` `+1` / `72` `-1` edges).
  - `820712355`: `ΔnetE = −249,982`, `Δbirths = −2,671`, `Δticks = 0` (`40` `+1` / `5` `-1` edges).
  - `820556969`: `ΔnetE = −241,272`, `Δbirths = −912`, `Δticks = −1` (`229` `+1` / `2` `-1` edges).

### Mutation-On Recovery Check (`64` Random Forked Origins, `freeze_mutations = False`)

Deterministic subset `selected_origins_sha256 = 101551bbf9de1800aabe7bd5d8adf4cd880ab4b842b85ab112632f94a4f2b200` (`1,024 -> 3,072`):
- `10 / 64` (`15.6%`) `diag_ablated` origins re-evolved nonzero diagonals by `T = 3,072` (mean `diag_nonzero_agents_end = 3.80` vs `18.88` intact; mean `post_fork_diag_copies = 9.28` vs `115.69`; `post_fork_lag7_action_delta = 235.5` vs `2,964.0`).
- Even with mutations active, `intact - diag_ablated` stayed positive for net energy (`+82,979.3`, `CI95 [+49,060.9, +118,676.8]`, `W/T/L = 49/1/14`, `p = 1.11e-05`), births (`+464.4`, `CI95 [+224.2, +736.3]`, `p = 5.15e-03`), and spoiled-gather rate (`−0.0082`, `CI95 [−0.0124, −0.0040]`, `p = 2.23e-03`); survival (`17/64` vs `13/64`, `p = 0.481`) and ticks (`+23.4`, `p = 0.229`) remain unresolved at `n = 64`.
- `intact - diag_flipped` (`17/64` vs `12/64`): net energy `+69,677.9` (`p = 8.98e-04`), births `+406.8` (`p = 0.077`), ticks `+67.0` (`p = 0.111`), spoiled-gather rate `−0.0025` (`p = 0.207`).

## Honest Claim Status Summary

| Claim | Status | Basis |
|---|---|---|
| `self_connections_survival_advantage_1024` | **`observed`** | `T=4,096`: `156/1,024` (`15.23%`) vs `75/1,024` (`7.32%`), `Δ = +0.0791` (`[+0.0527, +0.1055]`, `p = 4.19e-09`); `T=8,192` (`n=128`): `17/128` vs `5/128`, `Δ = +0.0938` (`p = 0.0118`). |
| `self_connections_reproduction_energy_advantage_1024` | **`observed`** | `T=4,096`: births `+1,758.7` (`p = 2.14e-45`), net energy `+312,609` (`p = 2.14e-45`), ticks `+623.7` (`p = 6.27e-24`). |
| `evolved_diagonals_causally_improve_post_fork_energy_births_purity` | **`observed`** | `n=740` frozen ablation: `intact - diag_ablated` net energy `+96,188` (`p = 6.22e-55`), births `+569.3` (`p = 5.02e-24`), ticks `+35.4` (`p = 1.03e-03`), spoiled gather `−0.0063` (`p = 1.26e-28`), `intact == sham` on `740/740`. Counterexamples retained (`152` energy, `75` survival, `32` zero outcome). |
| `evolved_diagonals_causally_improve_frozen_post_fork_survival` | **`unresolved`** | `n=740` frozen (`1,024 -> 3,072`): `220/740` vs `199/740` (`Δ = +0.0284`, `CI95 [−0.0068, +0.0635]`, `p = 0.126`). |
| `functional_memory_or_confidence_or_learning_proven` | **`unresolved`** | This study proves ecological and causal fitness value of evolved native-energy diagonal dynamics, NOT signed-marker reversal learning, functional memory, confidence calibration, or Qualification (addressed separately by Steps 2, 4, and 5). |

## Verification

- `examples/research/duet/sixrow/test_recurrence_scale.py` + `examples/research/duet/sixrow/test_sixrow_durable.py`: **`18 passed in 291.80s`** (`4` new tests covering disjoint origins/stats, selective diagonal fork isolation + `intact == sham` bitwise identity + frozen zero-mutation/zero-post-washout-lag7 + unfrozen mutation recovery, exact CPU==CUDA 4-arm parity, compact 1,024-schema + double-run `scientific_sha256` invariance; plus all `14` existing durable tests unchanged).
- `privacy_guard.py` scan on owned files: verified zero findings prior to handoff.
- Temporary build scratch cleanup verified (`eiel_sixrow*` empty).
