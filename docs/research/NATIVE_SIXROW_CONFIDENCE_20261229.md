# Step 5: Native Six-Row Confidence Evaluation Under End-of-Tick Energy Only (2026-12-29)

## Scope and Hard Boundaries

This report documents Step 5 (`examples/research/duet/eimf/native_confidence.py`, schema `eimf.native-sixrow-confidence.v1`, tests in `examples/research/duet/eimf/test_native_confidence.py`): resuming D2 confidence research using the opt-in native `<= 6`-row self-connection capability (`j <= i`) **without externally supplying computation**.

Hard constraints enforced across every baseline, fixture, and evolved descendant:
- Strictly `1 <= rows <= 6` computational rows (`0` rows permitted only for evolved empty-genome edge cases; `max_rows = 6`, `STATE_CLIP = 1023`, `GAIN = 96`, zero hidden layers, zero external lookup tables).
- Strictly `input_mode = "native_energy"`: `externally_supplied_computation = false`, `native_sensors_unchanged = true`, `external_computation = null`. **Zero** `x = 127 * cue * obs_fb` multiplication, **zero** `features[8] = 16 * cue` override (`features[8] = clamp_i8(scent / 4 - 16)` unchanged), and **zero** programmed confidence update formulas inside evolving populations.
- All four constructed baselines are segregated and tagged `classification = "diagnostic_only"`, `inside_evolving_population = false`, `evolved_through_selection = false`, `execution_authority = false`, and verified via `examples.research.duet.sixrow.contract.validate_positive_control` under `input_mode = "native_energy"`.
- `experimental_status = "unqualified"`, `erg_commissioned = false`, `execution_authority = false`.
- Deterministic `scientific_sha256` strictly excludes timings and `execution_metadata`.

Reproducibility identifiers:
- Source 1,024-origin handoff (`eiel.sixrow_1024_handoff.v1`): `scientific_sha256 = 30148a3242fac0fc9f510d8f26eebffa7b01d427f0673de0a0139aaf1ff46f71` (`input_mode = "native_energy"`, `growth_mode = "silent_copy"`, `n_origins = 1,024`, `horizon_ticks = 4,096` plus `128 x 8,192` extended cohort, `8,760` sampled genomes).
- Official Step 5 evaluation (`panels = 128`, `base_seed = 2026122905`, `max_per_bucket = 12`):
  - `scientific_sha256 = cd7e008bbad6bf8d208296d9aed1db1c5deb35c3751e1ed6ee6515eae38fa8a0`
  - `execution_metadata_sha256 = 282c9efa05f68c045d8769e485d2f2171f312b2ff5b35a5ad4820390f84ddfba`
  - Runtime: `108.23 s` pure CPU (excluded from `scientific_sha256`).

## Four Native Imperfect-Evidence Regimes (`128` Independent Held-Out Panels Each)

All regimes feed native integer end-of-tick energy `E_t` directly into `duet::apply_net` (`mem::Net` descending update) with native W32 physics (`upkeep = -1`, `REST` net `0`, `MOVE` net `-2`, good `GATHER` net `+uptake - 1`, spoiled `GATHER` net `-uptake - 1`, `uptake in [7, 10]` open-loop / `8` closed-loop) and balanced 50/50 initial polarity so constant actions cap at `0.500`:

1. **`repeated_consistent`** (`T = 48`, warmup `6`): consistent good (`dE > 0`) vs spoiled (`dE < 0`) native harvests.
2. **`single_contradiction`** (`T = 48`, glitch at random `g in [12, 30]`): one misleading spoiled harvest on a good patch or unspoiled harvest on a spoiled patch; resistance requires holding the base polarity across all ticks `[g+1, g+5]`.
3. **`sustained_contradiction`** (`T = 64`, switch at random `sw in [16, 28]`): permanent reversal; sustained reversal requires starting on `init_pol` at `sw`, flipping to `-init_pol` within `[sw+1, sw+12]`, and holding for at least `3` consecutive ticks.
4. **`costly_foraging`** (`T = 64`, closed-loop 8-site ring, `E_0 in [96, 128]`, glitch in `[8, 15]`, switch in `[18, 34]`, death at `E_t <= 0`): measures physical net energy relative to `REST` (`0.00`), survival, and profitable panel fraction.

Both readout layers are recorded independently: **`native_7action`** (actual 16-feature W32 policy + `mem::Net` motor offsets) and **`controller_offset`** (`sign(offsets[GATHER] - offsets[REST])`, isolating the `<= 6`-row circuit from linear policy features).

## Diagnostic-Only Native Baselines (`128` Panels, `CP95` = Exact Clopper-Pearson)

Every circuit below is **diagnostic only** (`evolved_through_selection = false`, `inside_evolving_population = false`):

| Baseline | Rows | `diag` | Req `j<=i` | Alleles | `repeated_consistent` acc (good / spoiled) | `single_contradiction` est. resist (CP95) | `bidir` glitch | `sustained_contradiction` rev (CP95) / lat / post | `costly_foraging` net E (good / spoiled) / alive / prof | Meets Criteria |
| --- | ---: | --- | --- | ---: | --- | --- | --- | --- | --- | --- |
| `native_2row_energy_diff` | 2 | `[0, 0]` | No | 5 | `1.000` (`1.000 / 1.000`) | `0/128` `[0.0000, 0.0284]` | No | `128/128` `[0.9716, 1.0000]` / `1.0` / `1.000` | `+29.85` (`+69.36 / -9.66`) / `128/128` / `64/128` | No |
| `native_1row_diag_accumulator` | 1 | `[+1]` | Yes | 4 | `0.500` (`1.000 / 0.000`, const) | `64/64` `[0.9440, 1.0000]` (`uncond=64/128`) | No | `0/128` `[0.0000, 0.0284]` / `None` / `0.500` | `-64.11` (`-14.34 / -113.88`) / `65/128` / `18/128` | No |
| `native_1row_diag_alternator` | 1 | `[-1]` | Yes | 4 | `0.750` (`1.000 / 0.500`) | `64/96` `[0.5631, 0.7596]` (`uncond=64/128`) | No | `0/128` `[0.0000, 0.0284]` / `None` / `0.509` | `-29.08` (`-12.05 / -46.11`) / `98/128` / `44/128` | No |
| `native_multi_row_hysteresis` | 6 | `[0,0,0,0,0,+1]` | Yes | 11 | `1.000` (`1.000 / 1.000`) | `128/128` `[0.9716, 1.0000]` | **Yes** | `128/128` `[0.9716, 1.0000]` / `3.0` / `1.000` | `+32.48` (`+93.94 / -28.97`) / `128/128` / `64/128` | **Yes (diagnostic only)** |

### Key Algebraic Mechanisms and Diagnostic Counterexamples

- **`native_2row_energy_diff` (`j < i`):** Computes `r1_t = E_t - E_{t-1} = dE_t`. Exact DC cancellation and `1.0`-tick reversal, but `0/128` glitch resistance — in `costly_foraging`, a single misleading glitch halts gathering for the rest of the good phase (`+69.36` vs `+93.94`).
- **`native_1row_diag_accumulator` (`j <= i, diag=+1`):** Because living energy satisfies `E_t > 0` always, `h0` saturates positively at `+1023` regardless of spoiled harvests. Its `64/64` resistance on established good panels is a **constant-positive DC saturation artifact** (`trivial_constant_artifact = true`), killing `63/128` organisms (`alive = 65/128`, `netE = -64.11`).
- **`native_1row_diag_alternator` (`j <= i, diag=-1`):** Computes the alternating sum `h0_t = E_t - E_{t-1} + E_{t-2} - ...`. On spoiled patches it oscillates between negative odd ticks and `+E_0`-dominated even ticks (`spoiled_acc = 0.500`), causing `0/128` sustained reversals (`lat = 1.76` reflects transient 1-tick flips only) and killing `30/128` organisms (`netE = -29.08`).
- **`native_multi_row_hysteresis` (`j <= i, 6 rows, diag=[0,0,0,0,0,+1]`):** A cascaded integrator-comb (CIC) sliding 3-tick energy-delta sum (`r0=E_t`, `r1=dE_t`, `r2=dE_{t-1}`, `r3=dE_{t-2}`, `r4=dE_{t-3}`, `r5=clip(r5_{t-1}+r1_{t-1}-r4_{t-1})`). Verified trace (`E_0=120`, `deltas=[7,7,7,7,-9,7,...]`): `r5 = [0, 127, 134, 141, 21, 5]` — startup `+E_0` cancels **exactly at step `t = 4`** (`peak |r5| = 141 < 1023`), yielding exact `r5_t = dE_{t-1} + dE_{t-2} + dE_{t-3}` thereafter. Two explicit limits:
  1. It requires unclipped startup at `t = 0..3` and resists equal-magnitude single contradictions (`2*good + 1*bad`), not arbitrarily large shock spikes.
  2. In closed-loop foraging, resting emits `dE = 0`, so `r5` decays to `0` after `3` Rest ticks and loses the memory of why gathering stopped (no cue-conditioned state); this produces the exact physical tradeoff `+24.58` gain on noisy good-init episodes (`+93.94` vs `+69.36`) against `-19.31` extra reversal loss on spoiled-init episodes (`-28.97` vs `-9.66`), net `+2.63` overall (`+32.48` vs `+29.85`).

## Evolved 1,024-Origin Descendants (`self_connections=True` vs `False`)

### 1. Cohort Accounting (`1,024` Paired Origins, `256` Random Protected)

Extinct origins are accounted for explicitly rather than dropped:

- **`self_connections=True`:** `156` surviving / `868` extinct origins at `T = 4,096`. Exported pool: `5,137` genomes (`surviving_top = 252`, `ordinary = 424`, `low_ranked = 259`, `extinct = 4,202`). Stratified `128`-panel evaluation (`max_per_bucket = 12`): **`177` genomes** (`surviving_top = 48`, `ordinary = 48`, `low_ranked = 48`, `extinct = 33`), `172/177` with nonzero `diag` (CP95 `[0.9353, 0.9908]`).
- **`self_connections=False`:** `75` surviving / `949` extinct origins at `T = 4,096`. Exported pool: `3,623` genomes (`surviving_top = 68`, `ordinary = 154`, `low_ranked = 68`, `extinct = 3,333`). Stratified `128`-panel evaluation (`max_per_bucket = 12`): **`128` genomes** (`surviving_top = 32`, `ordinary = 36`, `low_ranked = 32`, `extinct = 28`), `0/128` with nonzero `diag` (CP95 `[0.0000, 0.0284]`).

### 2. Full `128`-Panel Stratified Comparison

| Metric | Evolved `self_connections=True` (`n = 177`) | Evolved `self_connections=False` (`n = 128`) | Delta (`True - False`) |
| --- | ---: | ---: | ---: |
| Qualifying native confidence (`native_7action`) | **`0/177`** CP95 `[0.0000, 0.0206]` | **`0/128`** CP95 `[0.0000, 0.0284]` | `0` |
| Trivial constant artifact count | `75/177` (`42.4%`) | `98/128` (`76.6%`) | — |
| `repeated_consistent` mean acc (`native_7action` / `offset`) | `0.554` / `0.514` | `0.499` / `0.445` | `+0.055` |
| `single_contradiction` mean uncond / est. resist | `0.410` / `0.720` | `0.447` / `0.883` | `est -0.163` |
| `single_contradiction` bidir glitch (`native_7action` / `offset`) | `7/177` / **`0/177`** | `10/128` / **`0/128`** | — |
| `sustained_contradiction` bidir rev (`native_7action` / `offset`) | `0/177` / `1/177` | `7/128` / `7/128` | — |
| Both bidir glitch AND bidir rev (`native_7action`) | **`0/177`** | **`0/128`** | `0` |
| `sustained_contradiction` mean post-switch acc | `0.506` | `0.498` | `+0.008` |
| `costly_foraging` mean net E (`sd`) | `-67.53` (`22.82`) | `-62.19` (`28.30`) | `-5.34` |
| `costly_foraging` profitable agents (CP95) | `1/177` `[0.0001, 0.0311]` | `1/128` `[0.0002, 0.0428]` | — |
| `costly_foraging` range (`min` .. `max`) | `-112.09` .. `+10.37` | `-112.79` .. `+37.31` | — |

Per-stratum `self_connections=True` (`n=177`): `surviving_top` (`n=48`, `rc=0.539`, `cf=-72.57`, `qual=0`), `ordinary` (`n=48`, `rc=0.569`, `cf=-66.64`, `qual=0`), `low_ranked` (`n=48`, `rc=0.546`, `cf=-66.38`, `qual=0`), `extinct` (`n=33`, `rc=0.565`, `cf=-63.17`, `qual=0`).
Per-stratum `self_connections=False` (`n=128`): `surviving_top` (`n=32`, `rc=0.453`, `cf=-63.01`, `qual=0`), `ordinary` (`n=36`, `rc=0.546`, `cf=-62.66`, `qual=0`), `low_ranked` (`n=32`, `rc=0.476`, `cf=-62.39`, `qual=0`), `extinct` (`n=28`, `qual=0`).

Note on apparent `native_7action` glitch resistance: all `7/177` `True` and `10/128` `False` cases showing `bidirectional_glitch_resistance = true` on `native_7action` had **`controller_offset` `bidirectional_glitch_resistance = false` (`0/17`)** and **failed bidirectional reversal (`0/17`)**. Those arise from linear energy-level thresholding on `features[1] = energy // 8 - 16` or cumulative `diag = -1` drift, not `mem::Net` hysteresis.

Top profitable agents in the isolated neutral-corridor foraging assay:
- `self_connections=False`: `o820886912, t=4096, u=5910, surviving_top, rows=2, diag=[0,0]` (`cf = +37.31`, `rc = 1.000`, `sc_bidir = false`, `su_bidir = true` — an evolved 2-row energy-difference comparator with zero glitch resistance).
- `self_connections=True`: `o820449006, t=256, u=347, ordinary, rows=3, diag=[-1,0,0]` (`cf = +10.37`, `rc = 0.440`, `sc_bidir = false`, `su_bidir = false` — non-confidence).

### 3. Exhaustive Full-Population Screen (`ALL 8,760` Sampled Genomes)

To rule out sampling misses, every genome in the 1,024-origin handoff (`5,137` `True`, `3,623` `False`) was screened across all three open-loop regimes (`4`-panel exact screen on both `native_7action` and `controller_offset`, followed by `8`-panel decomposition on `native_7action`):

| Screen Category (`native_7action`, `8` panels) | `self_connections=True` (`5,137`) | `self_connections=False` (`3,623`) |
| --- | ---: | ---: |
| Empty `rows = 0` | `4` | `1` |
| Constant (`trivial_constant_artifact`) | `2,520` (`49.1%`) | `2,902` (`80.1%`) |
| Variable, `rc < 0.70` | `1,019` (`19.8%`) | `508` (`14.0%`) |
| Variable, `rc in [0.70, 0.85)` (`diag=-1` parity band) | **`1,580` (`30.8%`)** | `7` (`0.2%`) |
| Variable, `rc in [0.85, 0.99)` | `1` (`0.02%`) | `11` (`0.3%`) |
| Variable, `rc >= 0.99` (energy-diff / sign-drift band) | `13` (`0.25%`) | **`194` (`5.4%`)** |
| `rc >= 0.70` AND `bidirectional_glitch_resistance` | `18` (`0.35%`) | **`0` (`0.0%`)** |
| `rc >= 0.70` AND `bidirectional_reversal` | `5` (`0.10%`) | **`209` (`5.8%`)** |
| **`bidirectional_glitch_resistance` AND `bidirectional_reversal` (`native_7action` & `controller_offset`, `4`-panel)** | **`0 / 5,137`** | **`0 / 3,623`** |

### 4. Exact Mechanism Trace of Notable Evolved Genomes (`128` Panels)

| Genome | `sc` | Stratum / Tick | Rows / `diag` | `rc` acc | `sc` est. / `bidir` | `su` rev / lat / post | `cf` net E | Mechanism |
| --- | --- | --- | --- | ---: | --- | --- | ---: | --- |
| `o820075676, u5289` | `False` | `surviving_top / 4096` | `2 / [0, 0]` | `0.982` | `5/128` / No | `95/128` / `1.0` / `1.000` | `-43.30` | Exact evolved `j<i` 2-row `-dE_t` comparator (`sense=[-1,-1], e10=-1`); zero hysteresis. |
| `o820029262, u366` | `True` | `extinct / 512` | `2 / [0, 0]` | `0.981` | `0/128` / No | `124/128` / `1.96` / `0.984` | `-69.42` | Zero-diagonal 2-row `dE_t` comparator evolved inside `sc=True`; zero hysteresis. |
| `o820122090, u442` | `True` | `extinct / 512` | `2 / [-1, 0]` | `1.000` | `128/128` / Yes | `1/128` / `None` / `0.510` | `-38.59` | Cumulative `diag=-1` alternating sum (`h0` alternates `-9, +482, -18, +473...` on spoiled); fails reversal & foraging. |
| `o820126126, u8113` | `True` | `ordinary / 4096` | `4 / [-1,0,0,-1]` | `0.955` | `128/128` / Yes | `0/128` / `None` / `0.468` | `-32.37` | Cumulative `diag=-1` alternating sum; fails reversal & foraging. |
| `o820319854, u2005` | `True` | `extinct / 1024` | `5 / [-1,0,0,0,0]` | `1.000` | `128/128` / Yes | `0/128` / `None` / `0.510` | `-61.95` | Cumulative `diag=-1` alternating sum fanned to rows `1..4`; fails reversal & foraging. |
| `o820840498, u948` | `True` | `extinct / 1024` | `3 / [0,-1,-1]` | `0.829` | `74/108` / Yes | `0/128` / `None` / `0.524` | `-90.70` | Alternating parity; fails reversal and loses `-90.70` net E. |

**Exact mechanism diagnosis:** `self_connections=True` dramatically shifts evolved dynamics from `2`-row `dE_t` comparators (`209/3,623` in `False` vs `5/5,137` in `True`) to `diag = -1` alternating-energy / cumulative-sign oscillators (`1,580/5,137` in the `rc in [0.70, 0.85)` parity band, plus `18/5,137` that hold sign through a single glitch only because `h0` tracks cumulative energy drift since `t = 0` rather than a sliding window of recent evidence — failing reversal at `post_switch ≈ 0.47–0.57` and losing energy in foraging).

## Explicit Verdict

- **`diagnostic_potential_only = true`:** Strictly `<= 6`-row `native_energy` circuits **can** represent genuine bidirectional glitch resistance with sustained reversal (`native_multi_row_hysteresis`: `128/128` glitch resistance, `128/128` reversal in `3.0` ticks, `+32.48` net foraging energy vs `native_2row_energy_diff`'s `0/128` and `+29.85`), without external `cue*obs_fb` computation.
- **`evolved_capability_verdict = "not_demonstrated"` (`evolved_confidence_demonstrated = false`, `evolved_learning_or_intelligence_claimed = false`):** Across the stratified `128`-panel cohort (`0/177` `True`, `0/128` `False`) and the exhaustive `8,760`-genome screen (`0/5,137` `True`, `0/3,623` `False`), **no evolved organism demonstrated native confidence** (simultaneous bidirectional glitch resistance, sustained reversal, and physical foraging benefit).
- **Synthesis with Steps 1–4:** Enabling native `j <= i` self-connections caused substantial evolutionary survival and causal foraging gains (`156/1,024` vs `75/1,024`, `+96,188` net energy under diagonal ablation, `diag = -1` expanding to `72.6% -> 82.5%`), driven by cumulative/alternating energy-state feedback (`diag = -1`) inside the full W32 ecology — **not** by evolved confidence, hysteresis, learning, or intelligence.
