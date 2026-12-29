# REV-02 Calibration and Six-Row Evolutionary Accessibility (2026-12-29)

This report documents the versioned `REV-02` signed-marker measurement instrument (`examples/research/duet/eimf/rev02.py`, schema `eimf.rev02.signed-marker.v1`) and the P1 evolutionary accessibility audit strictly within the W32 **six-row maximum computational brain constraint** (`examples/research/duet/eimf/sixrow_accessibility.py`, schema `eimf.sixrow-accessibility.v1`).

## Hard Architectural Constraints Preserved

- Every evolving computational controller is strictly enforced to satisfy **`1 <= rows <= 6`** using the exact W32 diploid strand encoding (`OFFSETS = (0, 10, 22, 36, 52, 70, 90)`, alleles in `[-3, 3]`, state clipping `[-1023, 1023]`, gain `96`, zero hidden layers, zero external lookup tables).
- The 96-byte D2 state-table adaptive rule from `examples/research/duet/shared/controller.hpp` is isolated as **`diagnostic_reference_only`** (`inside_evolving_population = False`) and is never placed inside evolving populations or used to supplement or replace the 6-row brain.
- V1 `controller.hpp`, `d2.py`, historical archives, and rankings remain untouched.
- `REV-02` imports `signed_schedule.py` (`v2_schedule`, `audit_leakage`) and delegates exact binomial and power calculations to `yield_bounds.py` and `evidence.py`. All outputs carry `execution_authority = False`.

## Part 1: REV-02 Measurement Architecture

### Explicit Input Separation: Native Controller Inputs vs External `cue * obs_fb`

`rev02.verify_native_input_absence()` checks the native W32 / `mem::Net` sources directly (`engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu` and `examples/research/duet/experience/cuda/overlay.hpp`):

- **Native `mem::Net::step(x)` input (`overlay.hpp`)**: end-of-tick energy (`field<std::int16_t>(row, kEnergyOffset)[j]`). The bilinear product `x = 127 * cue * obs_fb` does **NOT** exist in native `mem::Net` or W32 `controller_action` inputs.
- **Native W32 `controller_action` feature 8 (`full_evolution_v2.cu`)**: `clamp_i8(static_cast<int>(scent[site]) / 4 - 16)`. It is **NOT** overwritten with `16 * cue` in native W32.
- Accordingly, `rev02.calibrate()` separates all results and positive controls into two top-level sections:
  1. **`native_controller_inputs` (`externally_supplied_computation = False`, `input_mode = "native_energy"`)**:
     - `native_energy_diff_2row_positive` (`rows = 2 <= 6`, strictly lower-triangular `j < i`, zero self-loops, strand digest `e822a18657d83a93849a05089352974aa874d5d814f134fe1225819957c6a71f`): `h0' = e_t`, `h1' = clip(e_t - h0)`, gather motor `+1` on `h1` with `native_policy_weights(slope=0, other_bias=-32)` (no `feature[8]` cue override). On `[50, 57, 57, 52]`, yields `[('init', 50, [50, 50], +96, 5), ('energy_gain', 57, [57, 7], +96, 5), ('energy_flat', 57, [57, 0], 0, 0), ('energy_loss', 52, [52, -5], -96, 0)]`, and strictly **`lag7_counterfactual_delta = 0`** on `[21, 27, 27, 25, 25, 23, 23]` vs `[27, 27, 27, 25, 25, 23, 23]`.
     - Isolated `diagonal_loop_lag7_witness` (`rows = 1 <= 6`, `self_connections_required = True`, `representable_in_strict_dag = False`, strand digest `c374d762fcbe554819276ec000922dd3b55ba98dc316db45719508d14d414127`): native energy input only, `sense = +1`, `self = -1`, producing state `[21]` vs `[27]` (`lag7_counterfactual_delta = 6 > 0`) from `[0]` under the same lag-7 replacement.
  2. **`externally_supplied_signed_evidence` (`externally_supplied_computation = True`, `external_computation = "x = 127 * cue * obs_fb"`, `native_controller_input = False`)**:
     - Contains the Wave 1 1-row self-loop `sixrow_known_positive` (`97/100`), `negative_control_fixed_slope_impossible`, the 11 shortcut baselines (`0/100`), and `diagnostic_reference_only_state_table` (`96B` lookup table). All entries using `x = 127 * cue * obs_fb` and `feature[8] = 16 * cue` are explicitly reported as **externally supplied preprocessing inputs**, never native controller inputs.

### Semantics and Three Capability Layers

- Physical signed-marker semantics: `cue in {-1, 0, +1}`, `feedback in {-1, 0, +1}`, actions `rest = 0`, `move = 1..4`, `gather = 5`, `other = 6` (7 native actions `0..6`).
- Every evaluation separates three independent layers:
  1. **Computational (`computational`)**: Controlled polarity logits (`96 * sign(h[0])` for `<=6`-row circuits) evaluated on disposable forks without mutating parent state, probing both signed cues (`+1` and `-1`) and the middle cue (`0`). Tracks opportunity counts, abstention (`abstained = True` when `opportunities_since_switch < 10`), and blank ticks.
  2. **Native seven-action (`native_seven_action`)**: Actual 16-entry W32 native feature vector clipped to `[-127, 127]` (`feature[0] = 32` bias, `feature[8] = 16 * cue`), `7 x 16 = 112` integer policy weights, private offsets `96 * sign(h[i]) * motor[i][action]`, and deterministic lowest-action-index tie-breaking (`scores.index(max(scores))`).
  3. **Embodied (`embodied`)**: Independent tick-by-tick physical accounting on a `32 x 32` torus tracking `energy`, `health`, `position`, `gathers`, `moves`, `controller_fees`, `net_intake`, `informative_feedback_steps`, `both_polarities_exposed`, and terminal `alive`/`death_tick`/`death_reason`.

### Known Positive (`<=6` Rows, External Signed-Evidence Preprocessing) and Negative Control

- **6-row known positive (`sixrow_known_positive`, `externally_supplied_computation = True`, `self_connections_required = True`, `representable_in_strict_dag = False`)**:
  - Strictly **`rows = 1 <= 6`**, zero hidden layers, zero external tables; requires diagonal self-loop (`j <= i`) and externally supplied preprocessing input `x = 127 * cue * obs_fb`.
  - Diploid strands: `first = [1, 0, 0, 0, 0, 0, 0, 1, 0, 1]` (`sense = +1`, `gather motor = +1`, `self-loop = +1`), `second = [0] * 10`. Strand digest: `11a03a10ba2bda0e15db06fa1a57d5fb0fdd91cea4830e60b72cf6059f1fe85a`.
  - Input channel (**externally supplied preprocessing, NOT present in native W32 / `mem::Net` inputs**): `x_t = 127 * cue_t * observed_feedback_t` (strictly inside W32's `[-127, 127]` feature range; zero leakage of polarity, switch flags, blank flags, tick, age, or UID).
  - Verified state persistence across odd blank gaps (`pos_state = [1023]` across 19 blanks, `neg_state = [-1009]` across 47 blanks), exact Layer-(b) native seven-action threshold-shift triples (`[0, 5, 5]` positive vs `[0, 0, 5]` negative), and coexistence with the 1-row energy-difference circuit (`[1, 0, 0, 0, 0, 0, 0, 1, 0, -1]`) solving `(45, 50)` vs `(57, 50)`.
- **Negative control (`negative_control_fixed_slope_impossible`)**:
  - Immediate binary reversal of the two extreme anchors `(-1, +1)` on a fixed-slope legacy linear readout `D(cue, h) = b + 96 * k(h) + 16 * w * cue` is mathematically impossible: polarity `+1` requires `D(+1, h+) > 0 >= D(-1, h+)` (`w > 0`), whereas polarity `-1` requires `D(-1, h-) > 0 >= D(+1, h-)` (`w < 0`).
  - Exhaustively verified across `135` state/slope/intercept settings (`w in {-10, -7, -3, -1, 0, 1, 3, 7, 10}`, intercept shift `b in {-2..2}`, `sign(h) in {-1, 0, +1}`): `witnesses_found = 0`, `impossible = True`, `passes_as_negative_control = True`.

### Condition Families Covered

Every calibration panel tests 6 families spanning all required controls:

1. `unseen_irregular`: Held-out `v2_schedule(..., mode="unseen_irregular", dwell_range=(16, 32), blank_prob=0.08)` across `informative`, `unrelated`, `scrambled`, and `omitted` feedback arms at matched scheduled post-switch probe ticks (`opportunities_since_switch >= 10`). The calibration schedule pool passed `signed_schedule.audit_leakage` (`passed = True`, zero leaked pairs).
2. `steady_and_blanks`: `v2_schedule(..., mode="steady")` and `mode="blanks_no_reversal"` (`blank_prob=0.12`).
3. `mixed_parity_gaps`: Both initial polarities (`ABA` starting `+1`, `BAB` starting `-1`) crossed with all 4 `(even/odd, even/odd)` blank gap pairs: `(8, 12)`, `(8, 19)`, `(11, 12)`, `(19, 47)`.
4. `cue_relabeling`: Marker labels inverted (`cue -> -cue`) while physical patch outcomes remain fixed.
5. `matched_recent_history`: Paired histories sharing an identical 6-tick recent tail (two `-1` evidence steps followed by four `0` blanks) after opposing 12-step older evidence (`+1` vs `-1`).
6. `interventions`: Identical disposable copies probed under `sham`, `reset` (internal state zeroed), and `restoration` (saved state restored after zeroing).

## Part 2: Held-Out Calibration Results (100 Panels per Strategy; `externally_supplied_signed_evidence`)

`base_seed = 50_000`, `n_panels = 100` independent held-out panels per strategy (`scientific_sha256 = d4f838c628c89723f292b9d5c484c90ca53206c457238d9e7f4702b5b2728338`, strictly excluding `execution_metadata` timings such as `elapsed_seconds` which carry a separate `execution_metadata_sha256`). Confidence intervals and one-sided 95% upper bounds use exact outward-rounded Clopper-Pearson intervals (`yield_bounds.interval`). Abstention counts (`abs`) are `0` across all evaluated panels below; a separate unit test verifies `abstained = True` (`evaluated_probes = 0`, accuracy `None`) when a trace offers fewer than 10 non-blank opportunities.

### Overall Calibration Summary

| Strategy | Role | Hits / Eval | Rate | 95% CP CI (two-sided) | 95% Upper (one-sided) | Metric |
|---|---|---:|---:|---:|---:|---|
| `always_gather` | shortcut | 0 / 100 | 0.0000 | [0.0000, 0.0362] | 0.0295 | FPR |
| `constant_action` | shortcut | 0 / 100 | 0.0000 | [0.0000, 0.0362] | 0.0295 | FPR |
| `fixed_cue` | shortcut | 0 / 100 | 0.0000 | [0.0000, 0.0362] | 0.0295 | FPR |
| `state_zero_bias` | shortcut | 0 / 100 | 0.0000 | [0.0000, 0.0362] | 0.0295 | FPR |
| `last_outcome` | shortcut | 0 / 100 | 0.0000 | [0.0000, 0.0362] | 0.0295 | FPR |
| `lag_one_parity` | shortcut | 0 / 100 | 0.0000 | [0.0000, 0.0362] | 0.0295 | FPR |
| `meal_parity` | shortcut | 0 / 100 | 0.0000 | [0.0000, 0.0362] | 0.0295 | FPR |
| `packet_timer` | shortcut | 0 / 100 | 0.0000 | [0.0000, 0.0362] | 0.0295 | FPR |
| `toggle_on_blank` | shortcut | 0 / 100 | 0.0000 | [0.0000, 0.0362] | 0.0295 | FPR |
| `age_phase` | shortcut | 0 / 100 | 0.0000 | [0.0000, 0.0362] | 0.0295 | FPR |
| `local_patch_avoidance` | shortcut | 0 / 100 | 0.0000 | [0.0000, 0.0362] | 0.0295 | FPR |
| `sixrow_known_positive` | known positive (`1 <= 6` rows) | 97 / 100 | 0.9700 | [0.9148, 0.9938] | 0.9918 | Sensitivity |
| `diagnostic_reference_only_state_table` | `diagnostic_reference_only` (96B) | 0 / 100 | 0.0000 | [0.0000, 0.0362] | 0.0295 | Multi-step sensitivity |

### Per-Family Breakdown (Hits / 100; `abs = 0` for all cells)

| Strategy | `unseen_irregular` | `steady_and_blanks` | `mixed_parity_gaps` | `cue_relabeling` | `matched_recent_history` | `interventions` |
|---|---:|---:|---:|---:|---:|---:|
| `always_gather` | 0/100 | 0/100 | 0/100 | 0/100 | 0/100 | 0/100 |
| `constant_action` | 0/100 | 0/100 | 0/100 | 0/100 | 0/100 | 0/100 |
| `fixed_cue` | 0/100 | 36/100 | 0/100 | 0/100 | 0/100 | 0/100 |
| `state_zero_bias` | 0/100 | 36/100 | 0/100 | 0/100 | 0/100 | 0/100 |
| `last_outcome` | 100/100 | 100/100 | 100/100 | 100/100 | 0/100 | 100/100 |
| `lag_one_parity` | 0/100 | 0/100 | 0/100 | 0/100 | 0/100 | 0/100 |
| `meal_parity` | 0/100 | 0/100 | 0/100 | 0/100 | 0/100 | 0/100 |
| `packet_timer` | 0/100 | 0/100 | 0/100 | 0/100 | 0/100 | 0/100 |
| `toggle_on_blank` | 0/100 | 0/100 | 0/100 | 0/100 | 0/100 | 1/100 |
| `age_phase` | 0/100 | 0/100 | 0/100 | 15/100 | 0/100 | 0/100 |
| `local_patch_avoidance` | 0/100 | 0/100 | 0/100 | 0/100 | 0/100 | 0/100 |
| `sixrow_known_positive` | 97/100 | 100/100 | 100/100 | 100/100 | 100/100 | 100/100 |
| `diagnostic_reference_only_state_table` | 96/100 | 100/100 | 100/100 | 100/100 | 0/100 | 100/100 |

**Key diagnostic findings:**
- All 11 shortcut strategies achieve `0/100` overall FPR (95% one-sided upper bound `2.95%`).
- `sixrow_known_positive` achieves `97/100` overall sensitivity (exceeding the 95% target where information permits). Its 3 misses occur strictly in `unseen_irregular` due to finite-sample random-walk alignment in the `unrelated` feedback arm.
- `last_outcome` passes the 5 immediate-tracking families (`100/100`) and fails `matched_recent_history` (`0/100`), confirming that matched recent histories with opposing older evidence are essential to separate 1-step win-stay/lose-shift strategies from evidence integrators.
- Similarly, `diagnostic_reference_only_state_table` (a 2-state single-step overwrite table, `state = int(cue == feedback)`) achieves `96/100` on `unseen_irregular` and `100/100` on `steady_and_blanks`, `mixed_parity_gaps`, `cue_relabeling`, and `interventions`, while properly scoring `0/100` on `matched_recent_history` because a 2-state overwrite rule discards older evidence on conflicting recent feedback.

### EIMF Reference Statistics (via `evidence.py` and `yield_bounds.py`)

| Statistic | Parameters | Result | Interpretation |
|---|---|---|---|
| Required origins | 1 endpoint, `[-1, 1]`, `gap = 0.10`, `alpha = 0.05`, `power = 0.90` | **2,365** (`radius = 0.055853`) | Exact conservative union-bound design size |
| Radius at `n = 592` | 1 endpoint, `[-1, 1]`, `n = 592` | **0.111635** (`> 0.10`) | Cannot exclude `0.10` from zero mean |
| Zero-yield upper bound | `0 / 256`, `family_alpha = 0.05` | **1.1634%** one-sided (`1.4306%` two-sided) | `0/256` cannot rule out yields up to `~1.16%` |

## Part 3: P1 Evolutionary Accessibility Within Six Rows

### Three-Locus Landscapes (1 Row, 343 Allele Combinations in `[-3, 3]^3`)

- **Signed-evidence + blank-gap task** (odd 5-tick and even 6-tick blank gaps):
  - Class counts across 343 states: `full_solution`: `18`, `partial_inverted`: `90`, `partial_other`: `108`, `partial_unconnected_loop`: `42`, `partial_reactive_no_retention`: `36`, `partial_silent_memory`: `36`, `partial_sense_only`: `6`, `partial_motor_bias_only`: `6`, `zero`: `1`.
  - All `18/343` solutions use `loop > 0` (`positive_loop_solutions = 18`, `negative_loop_solutions = 0`), solving both odd and even blank gaps.
  - Edit distances for solutions: `{3: 2, 4: 4, 5: 6, 6: 4, 7: 2}`. Minimum edits from `(0, 0, 0)`: `3` (`12` shortest paths), e.g., `[0, 0, 0] (5/6, zero) -> [-1, 0, 0] (5/6, partial_sense_only) -> [-1, 1, 0] (5/6, partial_silent_memory) -> [-1, 1, -1] (6/6, full_solution)`.
  - Single-edit step distribution (2,058 total proposals): `neutral = 1,476`, `clamped = 294`, `improving = 144`, `deleterious = 144`. All `6` single-edit proposals from `(0, 0, 0)` are neutral (`strict_reachable_solutions = []`).
  - Landscape digest: `19afa21cf0fb4dd5bc6134e7551caf39ca8dd5f88d4f4338c9285f4f0d28fbe1`.
- **Reused energy-difference threshold-shift task** (`accessibility.py` + `selection.py`):
  - `18/343` solutions, minimum edits `3` (`12` shortest paths), `strict` eventual probability `0`, `ties` expected attempts `63.23`, `unselected` expected attempts `75.53`.
  - Landscape digest: `03cddb82f3114098cd37f06cf3a4aebe282252d6a6055bda92941d950275cd3c`.

### Initial Mechanisms Under Sparse Random Diploid Initialization (`256` Samples/Width, `seed = 20261229`)

| Rows | Expressed / Total Loci (per strand) | Retains Distinct Sign | Switches Middle | Solves All 6 | Correct `>= 5` |
|---:|---:|---:|---:|---:|---:|
| 1 | 9 / 10 | 59 (23.05%) | 59 (23.05%) | 0 (0.00%) | 197 |
| 2 | 19 / 22 | 142 (55.47%) | 142 (55.47%) | 0 (0.00%) | 115 |
| 4 | 42 / 52 | 222 (86.72%) | 222 (86.72%) | 0 (0.00%) | 34 |
| 6 | 69 / 90 | 244 (95.31%) | 244 (95.31%) | 0 (0.00%) | 12 |

Random wider genomes frequently generate nonzero state differences (`95.31%` at 6 rows) without producing an exact anchored solution (`0/256` per width).

### Single-Edit Mutational Robustness and Diploid Motor Overdose

- **Homozygote motor overdose finding**: Because diploid motor weights **sum** across strands (`motor = 1 + 1 = 2`) without `sign()` saturation, homozygous `(1, 1, 1) + (1, 1, 1)` produces offset `±192`, exceeding the `±112` anchor half-width and breaking both anchors (`winners = [[5, 5, 5], [0, 0, 0]]`, `4/6`, `solves = False`).
- Comparing `heterozygote` `(1, 1, 1) + (0, 0, 0)` against `buffered_sign_duplex` `(1, 1, 1) + (1, 1, 0)` (doubling only the `sign`-expressed sensory and loop loci while holding `motor = +1`):

| Rows | Total Edits | Het Preserving (Neutral Rob.) | Het Deleterious / Lost Switch | Duplex Preserving (Neutral Rob.) | Duplex Deleterious / Lost Switch |
|---:|---:|---:|---:|---:|---:|
| 1 | 40 | 8 (20.00%) | 32 / 6 | 12 (30.00%) | 28 / 2 |
| 2 | 88 | 56 (63.64%) | 32 / 6 | 60 (68.18%) | 28 / 2 |
| 3 | 144 | 112 (77.78%) | 32 / 6 | 116 (80.56%) | 28 / 2 |
| 4 | 208 | 176 (84.62%) | 32 / 6 | 180 (86.54%) | 28 / 2 |
| 5 | 280 | 248 (88.57%) | 32 / 6 | 252 (90.00%) | 28 / 2 |
| 6 | 360 | 328 (91.11%) | 32 / 6 | 332 (92.22%) | 28 / 2 |

### Diploid Inheritance and Single-Point Crossover Loss (Row 0: sites `0`, `7`, `9`)

| Mechanism | Cross | Offspring / Cases | Solves | Lost (Overdose) | Retention Rate | Loss Rate |
|---|---|---:|---:|---:|---:|---:|
| Mendelian segregation | `het x naive` | 4 | 2 | 2 (0) | 50.00% | 50.00% |
| Mendelian segregation | `hom x naive` (F1) | 4 | 4 | 0 (0) | 100.00% | 0.00% |
| Mendelian segregation | `het x het` | 4 | 2 | 2 (1) | 50.00% | 50.00% |
| Mendelian segregation | `opposing het x het` | 4 | 2 | 2 (0) | 50.00% | 50.00% |
| Single-point crossover | `het x naive` | 36 (9 cuts) | 0 | 36 | 0.00% | 100.00% |
| Single-point crossover | `complementary partials` | 36 (9 cuts) | 14 | 22 | 38.89% | 61.11% |
| Single-point crossover | `het x het` | 36 (9 cuts) | 18 | 18 | 50.00% | 50.00% |

Because `sense` (site `0`), `gather motor` (site `7`), and `self-loop` (site `9`) span the full width of row 0 (`9` internal cuts), every single-point crossover in `het x naive` splits the co-adapted 3-locus haplotype (`0/36` retain).

### Matched Per-Birth vs Per-Expressed-Locus Mutation Opportunities

`per_birth_rate = 0.125` (matching `controller.hpp`'s `!(draw.y & 7)`), `per_expressed_locus_rate = 0.125 / 69 = 0.001812` (matched to 6-row expressed width), minimal target = `3` loci.

| Rows | Expr. / Total (1 strand) | Diploid Expr. / Total | `P(hit 3)` per-birth (expr.) | `P(hit 3)` per-birth (diploid) | `P(hit 3)` per-locus | Background Load (per-locus) | `P(hit in 256)` per-birth / per-locus |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9 / 10 | 18 / 20 | 0.041667 | 0.018750 | 0.005425 | 0.010820 | 1.0000 / 0.7516 |
| 2 | 19 / 22 | 38 / 44 | 0.019737 | 0.008523 | 0.005425 | 0.028595 | 0.9939 / 0.7516 |
| 3 | 30 / 36 | 60 / 72 | 0.012500 | 0.005208 | 0.005425 | 0.047778 | 0.9601 / 0.7516 |
| 4 | 42 / 52 | 84 / 104 | 0.008929 | 0.003606 | 0.005425 | 0.068274 | 0.8993 / 0.7516 |
| 5 | 55 / 70 | 110 / 140 | 0.006818 | 0.002679 | 0.005425 | 0.089980 | 0.8265 / 0.7516 |
| 6 | 69 / 90 | 138 / 180 | 0.005435 | 0.002083 | 0.005425 | 0.112790 | 0.7522 / 0.7516 |

#### Diagnostic-Only Lookup-Table Comparison (`diagnostic_only = True`, `inside_evolving_population = False`)

These 96-byte lookup-table figures from `controller.hpp` (`12 * states` active entries) are provided strictly for opportunity-dilution accounting and **never** enter `<=6`-row evolving populations:

| States | Table Bytes | Active Entries | `P(hit 1)` per-birth | `P(hit 3)` per-birth | Expected Births to Hit 3 |
|---:|---:|---:|---:|---:|---:|
| 2 | 96 | 24 | 0.005208 | 0.015625 | 64.0 |
| 4 | 96 | 48 | 0.002604 | 0.007813 | 128.0 |

## Verification Summary

- Command: `env -u PYTHONPATH <venv-python> -B -m pytest -q -ra -o addopts='' examples/research/duet/eimf/test_rev02.py examples/research/duet/eimf/test_confidence_sixrow.py`
- Result: **`14 passed in 42.77s`** (covering schema, native W32 / `mem::Net` source verification confirming absence of `cue * obs_fb`, strict `j < i` 2-row native energy-difference positive control with `lag7_counterfactual_delta = 0`, isolated `j <= i` lag-7 diagonal-loop witness with delta `6`, separation of `native_controller_inputs` vs `externally_supplied_signed_evidence`, `scientific_sha256` determinism and separation from `execution_metadata`, negative control, EIMF statistics, 3-layer separation, feedback/intervention arms, abstention, all 11 shortcuts on 100 panels each, `sixrow_known_positive` `97/100`, and `diagnostic_reference_only_state_table` immediate vs multi-step split). Prior Wave 1 `test_sixrow_accessibility.py` remains untouched.
- Scope note: `REV-02` calibration uses synthetic strategies and held-out `v2_schedule` panels; the `97/100` signed-evidence positive control uses externally supplied `x = 127 * cue * obs_fb` and a `j <= i` self-loop, so it does not establish native-input accessibility, spontaneous evolution, physical fitness, or Qualification.
