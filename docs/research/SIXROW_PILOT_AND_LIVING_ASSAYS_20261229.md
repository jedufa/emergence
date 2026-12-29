# P2 Six-Row Evolutionary Pilot (256 Origins), Living Assays, and Self-Connection Comparison (2026-12-29)

This report documents:
1. The Wave 2 **256-origin** evolutionary pilot (`examples/research/duet/sixrow/pilot.py`, schema `eiel.sixrow_pilot.v1`, legacy Wave 2 mixed hash `29c343e1b2a5ef851860313a8b62eb9899486657a5c342a4366a5e877b3153f0`) and paired constant-stock living controlled-exposure assays (`examples/research/duet/sixrow/living_assay.py`, schema `eiel.sixrow_living_assay.v1`, Wave 2 scientific hash `9b73259da080cc744e5db1a779b67cbdab67c67740fbc957fe2e5a63100bf58d`), updated with **corrected interpretation (Item 2), representability enforcement (Item 3), input-mode disclosure (Item 5), and deterministic `scientific_sha256` separation from `execution_metadata` (Item 8)**.
2. An isolated opt-in **64-origin × 1,024-tick CUDA comparison** (`run_self_connection_comparison`, schema `eiel.sixrow_self_connection_comparison.v1`, **`scientific_sha256 = 334d18eeaf0e8319b0237ece5cd08690e4b1d014cf463a342c17d2a91b474aa8`**) comparing `self_connections=False` (`j < i`) vs `self_connections=True` (`j <= i`) on **unchanged native energy inputs** (`input_mode = "native_energy"`, `growth_mode = "silent_copy"`, **Item 4**).

## Architectural Constraints, Input Disclosure, and Corrected Interpretation

- Every evolving computational controller is strictly constrained to **`0 <= rows <= 6`** (initialized at `init_rows = 2`, capped at `max_rows = 6`, zero hidden layers, zero external 96-byte state tables, `ref_pol == 0` across evolving arms).
- **Corrected pilot interpretation (Item 2):** The Wave 2 256-origin pilot evolved on a **strictly lower-triangular topology lacking self-connections (`j < i`, `self_connections = False`)** and used **externally supplied `x = 127 * cue * obs_fb` (`features[8] = 16 * cue`, `externally_supplied_computation = True`)**, whereas the diagnostic references (`ref_sixrow_selfloop_positive_1row` with `j <= i` and `adaptive` with persistent `ref_pol`) could use self-connections / persistent state. Therefore, **the Wave 2 pilot did NOT test evolvable self-connections within 6 rows and MUST NOT be interpreted as showing that 6-row evolution fails when self-connections are evolvable.**
- **Representability enforcement (Item 3):** Both `pilot.py` and `living_assay.py` verify every candidate positive control against the evolving arm's actual inherited architecture (`j < i` vs `j <= i`), input mode (`native_energy` vs `external_signed_evidence`), and native 7-action decision rule (`contract.validate_positive_control` / `living_assay.verify_subject_representability`). Any reference using capabilities outside the evolving arm (such as `ref_sixrow_selfloop_positive_1row` during a `j < i` run, `adaptive`, or `inactive`) is segregated under **`external_diagnostic_references`** (`representable_by_evolving_arm = False`). Attempting to pass an unrepresentable reference into `paired_positive_controls` fails closed with `ValueError`.
- **External `cue * obs_fb` disclosure (Item 5):** The bilinear input `x = 127 * cue * obs_fb` and `features[8] = 16 * cue` used by Wave 2's signed-marker pilot and 3×3 living assay are **externally supplied preprocessing inputs** NOT present in native W32 / `mem::Net` controller inputs (`overlay.hpp` feeds end-of-tick energy; `full_evolution_v2.cu` sets `features[8] = clamp_i8(scent[site] / 4 - 16)`).
- **Hash separation (Item 8):** Updated `pilot.py`, `living_assay.py`, and `run_self_connection_comparison` emit `scientific_sha256` (aliased as `sha256`) over **deterministic scientific fields only**, strictly excluding `elapsed_seconds`, wall/kernel timings, throughput, timestamps, and temp `build_sha256`, which are placed in `execution_metadata` (`execution_metadata_sha256`). (The historical Wave 2 string `29c343e1...` mixed timings and temp `build_sha256` prior to Item 8.)
- All outputs carry `execution_authority = False`, `experimental_status = "unqualified"`, and `erg_commissioned = False`. No historical V1 or Wave 1 file was modified.
- **Exact `j < i` `mem::Net` decay finding (`experience/cuda/genes.hpp`):** With `self_connections = False` (`j < i`, zero diagonal self-loops), every hidden unit deterministically decays to `0` after at most `rows` consecutive blank ticks (`max_blank_retention_ticks <= 5` for `rows <= 6`). This falsifies multi-blank retention (`>= 6`-tick gaps) **strictly for the `j < i` topology lacking self-connections**, NOT for `j <= i` controllers with evolvable self-connections.

## Part 1: Registered Pilot Design (256 Fresh Independent Origins)

### Ecology, Schedule, and Preregistration

- **Fresh independent origins:** `n_origins = 256` (`base_origin = 1300000003`, `stride = 1009`, range `1300000003..1300257298`), disjoint from Wave 1 and durable test seeds. Origins share the paired `field_seed = 401009` and `schedule_seed = 502027` across arms while each origin initializes independent W32 world state, founder genomes, and ecology RNG.
- **Preregistered protected random subset:** `64 / 256` origins (`25.00% >= 20%` minimum requirement of `52/256`), selected deterministically by SHA-256 over `("protect", prereg_seed=2026122902, origin)` (`protected_origins_sha256 = 10b8e6ae71d017fdb423a9af49c1b1eb6e83a367284a63f74012fa9856662659`). All 256 origins ran to horizon or natural extinction without premature triage.
- **Calibrated net-negative bad-marker ecology:**
  - `p_bad = 0.55`, `good_marker_p_bad = 0.0`, `cue_reliability = 1.0`, `uncertainty_mode = "spatial"`, `uptake_base = 8`, `movement_cost = 1`, `carrying_base = 80`, `carrying_variation = 15`, `growth_base = 4`, `growth_variation = 2`, `wdl_damage = 0`, `jungle_damage_threshold = 64`, `eed_loss_shift = 5`, `controller_cost = 1` (`1/128` charge probability), `mutation_prob_per_1024 = 8`, `resize_prob_per_1024 = 24`, `uninformative_mode = "unrelated"`.
  - Analytical check: `breakeven_p_bad = 0.4375`, `gather_adv_bad_marker = -1.80` (strictly net-negative), `gather_adv_marginal = +2.60` (net-positive).
- **Decoupled V2 signed-marker schedule:** `mode = "unseen_irregular"`, `switch_prob = 0.04`, `blank_prob = 0.08`, `dwell_range = [16, 32]`, `initial_polarity = None`.
  - Native `preview_schedule` (512 ticks) passed `signed_schedule.audit_leakage`: **`passed = True`**, `leaked_pairs = []`, `toggle_on_blank_accuracy = 0.5234` (`shortcut_detected = False`).
- **Horizon and sampling:** `horizon_ticks = 4096`, `sample_horizons = [0, 256, 512, 1024, 2048, 4096]`, `sample_size = 6` stratified agents per snapshot.
- **Execution provenance (CUDA `sm_75`, GTX 1660 Ti, `batch_width = 128`, `dispatch_ticks = 64`):**
  - `evolving_source_sha256`: `8e923eaef614a765c23d49718de8beb3ffd822eb5d7dfaa92649f852fe78ed30`
  - `evolving_semantic_sha256`: `1cde625e672e73538e61d9bbf3493698b0e3344885d762894407d4c3248a2db2`
  - `evolving_build_sha256`: `ab87aef8480adc2123105701b02e6f019155bc6f5a6b4b1ccae1b9f9c6d86553`
  - Evolving pass (`1,024` worlds, `1,331,559` physical world-ticks): `6.27s` kernel (`212,429.7` physical wt/s), `17.04s` wall.
  - Diagnostic pass (`512` worlds, `1,406,513` physical world-ticks): `13.86s` wall.
  - Offline REV-02 genome scoring (all expressing sampled agents across all 6 families): `61.03s`.
  - Total end-to-end wall time (pilot + living assays): **`94.44s`**.

## Part 2: Unconditional Yield, Conditional Capability, and Exposure

Natural extinction is counted as **`0` unconditional yield** inside the full `assigned = 256` denominator (`missing = 0` across all arms). Exact confidence intervals and one-sided 95% upper bounds delegate to `yield_bounds.interval`.

| Arm | Role | Uncond. Survival (`k/256`, CP95) | Uncond. Gen. (`k/256`, 1-sided 95% upper) | Alive w/ Term. Sample | Cond. Expr. \| Alive | Cond. Gen. \| Alive | Mean Phys. Ticks | Mean Births | Mean Ctrl Muts (per birth) | Max Depth (term.*) | Mean Gen. Time (ticks) | Mean Good Gather Rate | Row Hist. (`0..6`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `active` | evolving | 36/256 (14.06%, [10.05%, 18.93%]) | 0/256 (0.00%, ≤1.1634%) | 36 | 36/36 (100.0%) | 0/36 (0.0%) | 1,188.3 | 1,555.5 | 660.8 (0.425) | 109 | 68.76 | 0.8413 | `0:22, 1:96, 2:4149, 3:311, 4:32, 5:4` |
| `masked` | evolving | 48/256 (18.75%, [14.16%, 24.08%]) | 0/256 (0.00%, ≤1.1634%) | 48 | 48/48 (100.0%) | 0/48 (0.0%) | 1,477.6 | 1,479.3 | 674.3 (0.456) | 85 | 73.82 | 0.8293 | `0:11, 1:75, 2:4554, 3:459, 4:58, 5:5, 6:1` |
| `uninformative` | evolving | 29/256 (11.33%, [7.72%, 15.86%]) | 0/256 (0.00%, ≤1.1634%) | 29 | 29/29 (100.0%) | 0/29 (0.0%) | 1,036.9 | 1,116.5 | 494.0 (0.442) | 119 | 60.06 | 0.8034 | `0:11, 1:73, 2:3990, 3:239, 4:36, 5:8` |
| `baseline` | evolving | 53/256 (20.70%, [15.91%, 26.19%]) | 0/256 (0.00%, ≤1.1634%) | 53 | 53/53 (100.0%) | 0/53 (0.0%) | 1,498.6 | 1,524.0 | 665.7 (0.437) | 97 | 73.55 | 0.8282 | `0:16, 1:113, 2:4539, 3:435, 4:55, 5:9` |
| `inactive` | `diagnostic_only` | 48/256 (18.75%, [14.16%, 24.08%]) | 0/256 (0.00%, ≤1.1634%) | 48 | 48/48 (100.0%) | 0/48 (0.0%) | 1,477.6 | 1,479.3 | 674.3 (0.456) | 85 | 73.82 | 0.8293 | `0:8, 1:63, 2:4565, 3:466, 4:55, 5:5, 6:1` |
| `adaptive` | `diagnostic_only` | 225/256 (87.89%, [83.25%, 91.62%]) | 0/256 (0.00%, ≤1.1634%) | 225 | 225/225 (100.0%) | 0/225 (0.0%) | 4,016.6 | 8,257.1 | 3,656.7 (0.443) | 96 | 67.80 | 0.9513 | `0:54, 1:417, 2:6701, 3:1492, 4:272, 5:46, 6:11` |

\*`max_gen_depth` in `runner.py` summarizes currently surviving terminal agents (extinct worlds report terminal `max_gen_depth = 0` despite having historical births). Mean native policy mutations per origin were `12,441.1` (`active`), `11,848.3` (`masked`), `8,935.0` (`uninformative`), `12,192.0` (`baseline`), `11,848.3` (`inactive`), and `66,048.8` (`adaptive`). Exposure saturation reached **`256/256`** origins across every arm for `both_markers`, `both_feedback_signs`, and `multi_polarity`.

**Important interpretation note on offline latent-genome scoring:** `pilot.py` evaluates every arm's exported `mem::Net` diploid genome offline via `score_agent_rev02`. Therefore `discovery`/`expression` on `masked`, `baseline`, `inactive`, and `adaptive` reflect **latent (unexpressed) strand geometry**, not runtime motor readout (`masked`, `baseline`, and `inactive` strictly zero motor offsets at runtime; `adaptive` strictly uses its isolated `ref_pol[j]` diagnostic rule outside evolving populations). Note also `masked` and `inactive` are identical on every physical counter as expected (`1,477.6` ticks, `1,479.3` births, `48/256` survival).

## Part 3: Complete 10-Stage Transition Funnel and First Blocked Transition

Chained funnel counts require passing all preceding stages `1..k` (unconditional per-stage counts and `protected` `64/256` subset shown below).

| Stage | `active` (chained / raw / prot. 64) | `masked` (chained / raw) | `uninformative` (chained / raw) | `baseline` (chained / raw) | `inactive` diag. (chained / raw) | `adaptive` diag. (chained / raw) |
|---|---:|---:|---:|---:|---:|---:|
| 1. `assignment` | 256 / 256 / 64 | 256 / 256 | 256 / 256 | 256 / 256 | 256 / 256 | 256 / 256 |
| 2. `establishment` | 256 / 256 / 64 | 256 / 256 | 256 / 256 | 256 / 256 | 256 / 256 | 256 / 256 |
| 3. `reproduction` | 254 / 254 / 63 | 256 / 256 | 252 / 252 | 256 / 256 | 256 / 256 | 256 / 256 |
| 4. `mutation_opportunity` | 234 / 234 / 59 | 256 / 256 | 241 / 241 | 255 / 255 | 256 / 256 | 256 / 256 |
| 5. `discovery` | 234 / 256 / 59 | 256 / 256 | 241 / 256 | 255 / 256 | 256 / 256 | 256 / 256 |
| 6. `expression` | 234 / 256 / 59 | 256 / 256 | 241 / 256 | 255 / 256 | 256 / 256 | 256 / 256 |
| 7. `benefit` | 77 / 78 / 21 | 123 / 123 | 77 / 79 | 0 / 0 | 123 / 123 | 254 / 254 |
| 8. `transmission` (`gen>=2`) | 73 / 169 / 21 | 114 / 220 | 69 / 157 | 0 / 221 | 114 / 220 | 254 / 256 |
| 9. `retention` (term. `T=4096`) | 31 / 36 / 8 | 32 / 48 | 26 / 29 | 0 / 53 | 32 / 48 | 220 / 221 |
| 10. `generalization` (REV-02) | **0 / 0 / 0** | **0 / 0** | **0 / 0** | **0 / 0** | **0 / 0** | **0 / 0** |

**First blocked transition (`active`):** **`generalization`** (`0 / 256`, exact one-sided 95% Clopper-Pearson upper bound **`1.1634%`**, two-sided 95% CI **`[0.0%, 1.4306%]`**; `steepest_drop = expression -> benefit`, dropping `157` origins from `234` to `77`, retention `32.91%`). Note `baseline` blocks at `benefit` (`0/256`) by definition because `benefit` compares non-baseline arms against `baseline`.

### Blank-Gap Retention and REV-02 Sub-Family Breakdown

Across all `256` origins in every arm:
- `blank_gap_1_retained_origins = 256 / 256` (1-tick short-horizon delay passes).
- **`blank_gap_6_retained_origins = 0 / 256`** (6-tick blank gap erases every strictly lower-triangular `<=6`-row `mem::Net` hidden state to exact zero).

| Arm | REV-02 Agents Eval. | `unseen_irregular` | `steady_and_blanks` | `mixed_parity_gaps` | `cue_relabeling` | `matched_recent_history` | `interventions` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `active` | 4,334 | 0 | 5 | 0 | 0 | 0 | 0 |
| `masked` | 4,890 | 0 | 4 | 0 | 0 | 0 | 0 |
| `uninformative` | 4,035 | 0 | 3 | 0 | 0 | 0 | 0 |
| `baseline` | 4,833 | 0 | 5 | 0 | 0 | 0 | 0 |
| `inactive` (diag.) | 4,897 | 0 | 8 | 0 | 0 | 0 | 0 |
| `adaptive` (diag.) | 8,369 | 0 | 8 | 0 | 0 | 0 | 0 |

The rare `steady_and_blanks` hits (`3–8` out of `4,035–8,369` genomes) reflect constant-polarity luck with zero cross-reversal generalization (`0` on every other family).

### Protected Random Subset Check (`64 / 256 = 25.00%`)

For `active`, the preregistered protected subset achieved `10 / 64` survival (`15.63%`, matching `36 / 256 = 14.06%` full panel) and proportional funnel retention (`64 -> 64 -> 63 -> 59 -> 59 -> 59 -> 21 -> 21 -> 8 -> 0`), confirming zero triage bias.

## Part 4: Origin-Paired Contrasts (`n = 256` Paired Origins)

| Contrast | Survival Δ (95% CI, W/T/L) | Phys. Ticks Δ (95% CI) | Births Δ (95% CI) | Good Gather Rate Δ (95% CI, W/T/L) | Net Energy Δ (95% CI) | Net Intake/Gather Δ (95% CI) |
|---|---|---|---|---|---|---|
| `active - masked` | −0.0469 ([−0.1030, +0.0092], 21/202/33) | −289.4 ([−484.2, −94.5]) | +76.1 ([−434.5, +586.8]) | **+0.0119** ([+0.0069, +0.0169], 160/0/96) | +835 ([−58,223, +59,894]) | **+0.426** ([+0.294, +0.558]) |
| `active - uninformative` | +0.0273 ([−0.0284, +0.0831], 30/203/23) | +151.4 ([−43.8, +346.6]) | +439.0 ([−117.1, +995.1]) | **+0.0378** ([+0.0334, +0.0422], 217/0/39) | +54,408 ([−10,566, +119,382]) | **+0.307** ([+0.186, +0.428]) |
| `active - baseline` | −0.0664 ([−0.1227, −0.0101], 19/201/36) | −310.3 ([−510.9, −109.7]) | +31.4 ([−490.2, +553.1]) | **+0.0131** ([+0.0082, +0.0180], 164/0/92) | −5,252 ([−65,884, +55,380]) | **+0.497** ([+0.362, +0.632]) |
| `adaptive(diag) - baseline` | **+0.6719** ([+0.6057, +0.7381], 181/66/9) | **+2,518.0** ([+2,339.1, +2,696.8]) | **+6,733.0** ([+6,307.2, +7,158.9]) | **+0.1231** ([+0.1188, +0.1275], 256/0/0) | **+1,179,217** ([+1,128,940, +1,229,494]) | −2.033 ([−2.152, −1.913])\* |
| `inactive(diag) - baseline` | −0.0195 ([−0.0686, +0.0295], 18/215/23) | −21.0 ([−179.9, +138.0]) | −44.7 ([−398.1, +308.7]) | +0.0011 ([−0.0022, +0.0044], 123/0/133) | −6,087 ([−48,333, +36,159]) | +0.071 ([−0.043, +0.185]) |

\*`adaptive` survives nearly to horizon (`4,016.6` ticks) and executes `483,234` gathers vs `56,163` for `baseline` (`8.6×` more exposure across depleted patches and polarity switches), lowering per-gather intake even while raising total net energy by `+1,179,217` and winning `256/256` origins on `good_gather_rate`.

**Key ecological finding:** `active` shows a modest, consistent short-horizon gather-purity gain (`+1.19 pp` vs `masked`, `+3.78 pp` vs `uninformative`, `+1.31 pp` vs `baseline`) and higher `net_intake_per_gather` (`+0.31` to `+0.50`), **yet** loses `−289.4` physical ticks vs `masked` (`−310.3` vs `baseline`) with unresolved survival (`−4.69 pp` vs `masked`, `+2.73 pp` vs `uninformative`). Short-horizon reactive DAG motor offsets yield local harvest modulation without durable cross-gap polarity learning or survival superiority.

## Part 5: P2 Living Controlled-Exposure Assays (`3 × 3` Matrix)

Selected subjects were evaluated in isolated single-agent living copies with **constant stock = 48** across acquisition and query, **identical matched disposable physical states** verified before every `cue in {-1, 0, +1}` and `sham`/`reset` probe, crossed across **`voluntary` / `forced_gather` / `scrambled` × `ABA` / `BAB` / `steady`** (`dwell = 16`, mixed-parity blank gaps `gap_a = 7`, `gap_b = 10`, `tail_dwell = 16`). Reversal-mean contrasts (average of `ABA` and `BAB`) explicitly separate exploration, update, retention, application, and physical benefit:

| Stratum | Subject | Rows | Diag. | Prot. | Class | Det. / Emb. | Expl. Gap (`F-V`) | `F-S` Mid / Anc | `V-S` Mid / Anc | `V` / `S` Net E | `V` / `S` Sched. Acc | `F` / `V` Ret. | `V` Alive |
|---|---|---:|:---:|:---:|---|:---:|---:|---:|---:|---:|---:|:---:|:---:|
| `promising` | `active_o1300062561_u10485_t4096` | 3 | No | No | `reactive_without_blank_retention` | No / No | 31.5 | +0.33 / +0.00 | −0.17 / +0.00 | −97.5 / −48.0 | 0.094 / 0.500 | No / No | No |
| `promising` | `active_o1300032291_u10227_t4096` | 4 | No | Yes | `reactive_without_blank_retention` | No / No | 19.5 | +0.50 / +0.00 | +0.00 / +0.25 | −48.5 / −48.0 | 0.594 / 0.500 | No / No | Yes |
| `promising` | `active_o1300062561_u9338_t4096` | 4 | No | No | `none` | No / No | 25.5 | +0.00 / +0.00 | +0.00 / +0.00 | −54.5 / −48.0 | 0.500 / 0.500 | No / No | No |
| `promising` | `active_o1300032291_u10108_t4096` | 2 | No | Yes | `reactive_without_blank_retention` | No / No | 48.0 | +0.33 / +0.00 | −0.17 / +0.00 | −96.0 / −48.0 | 0.333 / 0.500 | No / No | No |
| `random_protected` | `active_o1300011102_u224_t256` | 2 | No | Yes | `none` | No / No | 48.0 | +0.00 / +0.00 | +0.00 / +0.00 | −96.0 / −48.0 | 0.333 / 0.500 | No / No | No |
| `random_protected` | `active_o1300006057_u294_t512` | 2 | No | Yes | `none` | No / No | 48.0 | −0.33 / +0.00 | +0.17 / +0.00 | −96.0 / −48.0 | 0.333 / 0.500 | No / No | No |
| `random_protected` | `active_o1300208866_u275_t256` | 2 | No | Yes | `reactive_without_blank_retention` | No / No | 30.0 | +0.50 / +0.00 | +0.00 / +0.00 | −71.0 / −48.0 | 0.500 / 0.500 | No / No | Yes |
| `random_protected` | `active_o1300061552_u900_t1024` | 2 | No | Yes | `none` | No / No | 48.0 | −0.33 / +0.00 | +0.17 / +0.00 | −96.0 / −48.0 | 0.333 / 0.500 | No / No | No |
| `control_masked` | `masked_o1300121083_u9438_t4096` | 3 | No | No | `none` | No / No | 35.0 | +0.00 / +0.00 | +0.17 / +0.00 | −97.0 / −48.0 | 0.323 / 0.500 | No / No | No |
| `control_uninformative` | `uninformative_o1300240145_u10875_t4096` | 1 | No | No | `reactive_without_blank_retention` | No / No | 32.0 | +0.33 / +0.00 | +0.17 / +0.00 | −37.5 / −48.0 | 0.583 / 0.500 | No / No | Yes |
| `control_baseline` | `baseline_o1300147317_u11010_t4096` | 3 | No | No | `none` | No / No | 48.0 | +0.00 / +0.00 | +0.00 / +0.00 | −96.0 / −48.0 | 0.333 / 0.500 | No / No | No |
| `diagnostic_inactive` | `inactive_o1300127137_u1523_t4096` | 3 | Yes | No | `none` | No / No | 48.0 | +0.00 / +0.00 | +0.00 / +0.00 | −48.0 / −48.0 | 0.500 / 0.500 | No / No | Yes |
| `diagnostic_adaptive` | `adaptive_o1300244181_u9755_t4096` | 3 | Yes | No | **`embodied_learning`** | **Yes / Yes** | 22.5 | +0.00 / +0.33 | +0.00 / +0.33 | **+121.5 / −48.0** | **0.927 / 0.500** | **Yes / Yes** | Yes |
| `reference_known_positive` | `ref_sixrow_selfloop_positive_1row` | 1 | Yes | No | `detached_only_no_physical_benefit` | **Yes / No** | 24.0 | +0.50 / +0.00 | +0.33 / +0.00 | −27.5 / −48.0 | 0.500 / 0.500 | **Yes / No** | Yes |

- **Detached vs. embodied separation verified empirically:**
  - `adaptive` (`diagnostic_only`) achieves **`embodied_learning`** (`+121.5` vs `−48.0` net energy, `0.927` vs `0.500` scheduled accuracy, retains across both gaps `7` and `10`, survives `ABA` and `BAB`).
  - `ref_sixrow_selfloop_positive_1row` (`1` row `<= 6` with diagonal self-loop, `diagnostic_only`) achieves **`detached_success = True`** (`f-s_mid = +0.50`, `f_ret = True`) and **`embodied_learning = False`** (`detached_only_no_physical_benefit`) because the fixed native linear cue slope (`slope = 7`, `7*16 = 112 > 96`) prevents binary reversal of the `(-1, +1)` anchors.
  - Across **8** sampled `active` evolving descendants (`4` promising + `4` random protected): **`0 / 8` detached success, `0 / 8` embodied learning**. Four (`3` promising, `1` random protected) display short-horizon `reactive_without_blank_retention` (notably `active_o1300032291_u10227_t4096` reaches `v_acc = 0.594` and `v-s_anc = +0.25`, yet loses both blank retention and net energy `−48.5` vs `−48.0`). Note the `uninformative` representative also produced `reactive_without_blank_retention` (`v_acc = 0.583`, `f_ret = False`), proving reactive response does not require informative evolutionary feedback.

## Part 6: Item 4 — Opt-In Isolated Native-Energy Self-Connection Comparison (`64` Origins × `1,024` Ticks, CUDA)

`pilot.run_self_connection_comparison(n_origins=64, horizon_ticks=1024, backend="cuda", batch_width=64, dispatch_ticks=64, parity_origins=2, parity_ticks=128, input_mode="native_energy", growth_mode="silent_copy")` compares `self_connections = False` (`j < i`) against `self_connections = True` (`j <= i`, matching `examples/research/duet/experience/duplication/recurrence/`) on matched fresh origins (`1400000009..1400063576`), strictly isolated from any sensory or motor change (`input_mode = "native_energy"`, `externally_supplied_computation = False`, `native_sensors_unchanged = True`, unchanged `features[8]` scent).

- **Deterministic hash verification (Item 8):** Two independent runs produced byte-identical **`scientific_sha256 = 334d18eeaf0e8319b0237ece5cd08690e4b1d014cf463a342c17d2a91b474aa8`** while `execution_metadata_sha256` differed (`4a514781...` vs `1bfb59e6...`; `45.14s` wall).
- **Exact CPU == CUDA parity (`2` origins × `128` ticks):**
  - `self_connections = False`: **`exact_parity = True`** (`scientific_sha256 = 77797f985d9534f2b4057b95b2e9c4dc5d6525c4338dca6733e1588d6a34bd78`).
  - `self_connections = True`: **`exact_parity = True`** (`scientific_sha256 = 4b03f144e6e20c94fa12cdaaf7c2c05fe0746183aab09a4d8d7d9b958e4935a0`).
- **Representable positive controls (Item 3):**
  - Under `self_connections = False`: `native_energy_diff_2row` verified (`rising_h = [25, 3] -> action 5`, `falling_h = [22, -3] -> action 0`, `lag7_hidden_delta = False`, `lag7_native_feature_8 = -16`); `native_energy_selfloop_1row_lag7` rejected as unrepresentable (`selfloop_witness_rejected_as_external_diagnostic = True`).
  - Under `self_connections = True`: `native_energy_selfloop_1row_lag7` verified (`factual_h = [-2] -> action 5`, `altered_h = [4] -> action 0`, `lag7_hidden_delta = True`).

| Arm (`input_mode = "native_energy"`, `growth_mode = "silent_copy"`) | Arch. | Survival (`k/64`, CP95) | Mean Phys. Ticks | Mean Births | Mean Good Gather | Mean Net E | `growth_elig.` | `diag_copies` | `diag_nonzero` (origins) | `diag +/-` edges | `lag7` probes | `lag7` hidden Δ (origins) | `lag7` score Δ | `lag7` action Δ (origins) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `self_connections = False` | `j < i` | 32/64 (50.00%, [37.23%, 62.77%]) | 811.7 | 377.8 | 0.8798 | 80,679.3 | 1,038 | **0** | **0** (0/64) | 0 / 0 | 1,776,596 | **0** (0/64) | **0** | **0** (0/64) |
| `self_connections = True` | `j <= i` | 42/64 (65.63%, [52.70%, 77.05%]) | 877.4 | 712.7 | 0.8748 | 129,600.7 | 1,807 | **1,439** | **6,256** (42/64) | 5,065 / 6,669 | 2,951,703 | **1,968,338** (64/64) | **71,877** | **51,582** (64/64) |

**Paired contrast (`self_connections_true - self_connections_false`, `n = 64` matched origins, exploratory / `unqualified`):**
- `survived`: `+0.1563` (`95% CI [-0.0025, +0.3150]`, `19/36/9` — **unresolved**, CI crosses zero).
- `physical_ticks`: `+65.70` (`[-7.20, +138.60]`, `25/23/16` — **unresolved**).
- `births`: `+334.86` (`[+154.58, +515.14]`, `42/0/22`).
- `controller_mutations`: `+137.97` (`[+57.76, +218.18]`, `43/0/21`).
- `net_energy`: `+48,921.38` (`[+21,608.30, +76,234.45]`, `46/0/18`).
- `good_gather_rate`: `−0.0050` (`[-0.0147, +0.0047]`, `29/0/35` — **unresolved**).
- Interpretation: Under unchanged native energy inputs, enabling evolvable `j <= i` diagonal self-connections cleanly produces inherited loops and lag-7 temporal sensitivity (`51,582` altered actions across `64/64` origins vs strictly `0` when disabled). Survival and gather-purity differences remain unresolved at `n = 64 × 1,024` ticks; this bounded preview does not establish Qualification or durable adaptive generalization.

## Honest Status Summary

| Claim | Status | Basis |
|---|---|---|
| `spontaneous_sixrow_generalization_observed` | **`unresolved`** | Wave 2 (`j < i`, `external_signed_evidence`): `0 / 256` active origins passed 6-family REV-02 generalization (exact one-sided 95% CP upper bound `1.1634%`). Did NOT test evolvable self-connections. |
| `evolvable_self_connections_tested_in_pilot` | **`unresolved`** | Wave 2 ran `self_connections = False` (`j < i`), whereas diagnostic references (`ref_sixrow_selfloop_positive_1row` with `j <= i`, `adaptive` with `ref_pol`) had outside capabilities. Item 4's `64 × 1,024` native-energy comparison now demonstrates evolvable loops and lag-7 sensitivity (`64/64` origins), while survival advantage remains unresolved (`CI [-0.0025, +0.3150]`). |
| `dag_multi_blank_retention_possible` | **`falsified`** | Strictly lower-triangular `mem::Net` (`j < i`, `self_connections = False`, `rows <= 6`) deterministically decays to `0` after `<= 5` consecutive blanks (`0 / 1,536` worlds retained across 6 blanks). Applies ONLY to `j < i`, NOT to `j <= i` controllers with self-connections. |
| `active_survival_edge_over_masked` | **`unresolved`** | Paired `active - masked` survival delta `−0.0469` (`[−0.1030, +0.0092]`); `good_gather_rate` `+0.0119` (`[+0.0069, +0.0169]`) coexists with `−289.4` physical ticks. |
| `ecology_rewards_polarity_tracking` | **`observed`** | Bad-marker gather-minus-rest = `−1.80`; isolated diagnostic `adaptive` achieves `87.89%` survival vs `20.70%` `baseline` (`+6,733` births, `+1,179,217` net energy, `256/256` wins on `good_gather_rate`). |

## Reproduction

```text
env -u PYTHONPATH <venv-python> -B -m pytest -q -ra -o addopts='' \
  examples/research/duet/sixrow/test_pilot_living.py

env -u PYTHONPATH <venv-python> -B -m examples.research.duet.sixrow.pilot \
  --self-connection-comparison --origins 64 --horizon 1024 \
  --backend cuda --batch-width 64
```

(`test_pilot_living.py` post-corrections: **`9 passed in 78.00s`**.)

## Scope and Limitations

- The Wave 2 256-origin pilot evaluated strictly lower-triangular `j < i` `mem::Net` (`self_connections = False`) with externally supplied `x = 127 * cue * obs_fb`, so it **cannot** be used to claim that `<= 6`-row evolution fails when self-connections are evolvable.
- Item 4's `64 × 1,024` CUDA comparison isolates `self_connections` under unchanged `native_energy` inputs and verifies CPU/CUDA parity, loop evolution, and lag-7 sensitivity, but remains an exploratory `unqualified` preview (`n = 64`, survival CI crosses 0). A larger preregistered study is required to resolve long-horizon survival or signed-marker generalization with evolvable self-connections.
- No qualification, production readiness, or ERG commissioning claim is made.
