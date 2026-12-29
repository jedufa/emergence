# Ecology Calibration and W32 Reciprocal Invasion Fitness Metrics

**Date:** 2026-12-29  
**Scope:** P1 Ecology Calibration (`examples/research/duet/eimf/ecology_calibration.py`) and P1 W32 Reciprocal Invasion Fitness Metrics (`examples/research/delay/invasion/mechanism_audit.py`).  
**Safety / Provenance:** All historical files in `examples/research/delay/invasion/` (`competition.cpp`, `donors.py`, `run.py`, `score.py`, `RESULTS.md`), `examples/research/duet/shared/{controller.hpp,d2.py}`, and all Autopilot rankings are preserved untouched. Zero universal scalar fitness metric is substituted. No execution, qualification, or evolved-learning claim is implied.

---

## 1. Ecology Calibration: Simplified Return vs. Realized Exposure

### 1.1 Exact W32 Gather-Minus-Rest Differential and D4 Frozen `144/512` Design

In unmodified native W32 (`engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu`), every living agent pays `-1` base tick upkeep before action effects. `rest` (action 0) adds `+1` (net `0` before controller charge), `move` (actions 1–4) pays `-(1 + terrain + |trait_1| & 1)` (net `-2` to `-4`), and `gather` (action 5) adds `+u` when unspoiled and `-u` when spoiled (net `±u - 1`). Therefore the exact expected energy differential of gathering relative to resting at spoilage probability $p$ and uptake $u$ is:

$$E[\text{gather} - \text{rest}] = u(1 - 2p) - 1, \qquad p_{\text{break-even}}(u) = \frac{u - 1}{2u}.$$

In D4 (`examples/research/duet/shared/controller.hpp`), each 2×2 patch carries a frozen hidden rank in $[0, 1024)$. The coarse marker splits at `512` (`marker = -1` iff `rank < 512`). Under positive polarity, `bad` iff `rank < 144` (reversed: `rank >= 880`). Thus the **frozen design conditional spoilage probability** given a bad marker is `144/512 = 9/32 = 0.28125`, and the marginal probability is `144/1024 = 9/64 = 0.140625`.

| Uptake $u$ | $E[\text{gather}-\text{rest} \mid \text{bad marker}]$ (`144/512`) | $E[\text{gather}-\text{rest} \mid \text{good marker}]$ (`0`) | $E[\text{gather}-\text{rest}]$ (marginal `144/1024`) | Break-even $p$ | Bad marker net positive? |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 4 | +0.7500 | +3.0000 | +1.8750 | 0.375000 | Yes |
| 5 | +1.1875 | +4.0000 | +2.5938 | 0.400000 | Yes |
| 6 | +1.6250 | +5.0000 | +3.3125 | 0.416667 | Yes |
| 7 | +2.0625 | +6.0000 | +4.0313 | 0.428571 | Yes |

**Structural consequence:** Under D4's frozen `144/512` design, gathering even on the bad marker has strictly positive expected energy return for every native uptake value $u \in \{4, 5, 6, 7\}$. Distinguishing this simplified design probability from actual **realized organism exposure** requires tracking uptake capping (depletion), waste-penalized regrowth (`waste >> 5`), 2×2 spatial patch correlation, repeat visits, movement/exploration costs, controller charges, age/lifespan (`384 + (|trait_6| & 127)` in W32), health hazards, rest-gated balanced reproduction, density, and carrying capacity.

### 1.2 Bounded Calibration Sweep (6 paired origins, SHA-256 `1e3d50c754dc2474ffd0b4abb5514b1fcad405ae98b6996bfc88a6b66073ac6e`)

The bounded calibration harness preserves W32's exact site-to-agent density ratio (`width=16`, `256` sites, `64` founders, capacity `128`; `4` sites/founder, `2` sites/slot) over `horizon=380` ticks with `lifespan ∈ [200, 263]` so founders must reproduce to persist past tick 263. Seeds: `910000011 + 1009 * i` (`i = 0..5`).

All eight non-learning alternatives are benchmarked alongside an explicitly labeled **`diagnostic_reference_only`** `adaptive` strategy (which rests on predicted-bad cues with a 6% re-probe probability, so it cannot exploit movement-based spatial win-stay/lose-shift on uninformative cues). **Births, survival/persistence, and resource efficiency are reported separately** and never collapsed into one scalar.

#### Realized Exposure vs. Frozen Design (`always_gather` baseline across regimes)

| Regime | $p_{\text{bad}}$ (design) | Rel. | Dwell | Mode (blk) | Chg | Adv. bad | Adv. marg. | Realized bad\|bad | Realized uptake | Depl. rate | Repeat patch | Corr (same) | Corr (diff) | Move cost | Mean age at death | Multi-pol. exposure |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pos_d4_144_512` | 0.28125 | 1.0 | 64 | spatial (8) | 0.00 | +1.625 | +3.312 | 0.291 | 4.84 | 0.290 | 0.945 | +0.984 | −0.031 | 2,196 | 170.7 | 0.74 |
| `neutral_5_12` | 0.41667 | 1.0 | 64 | spatial (8) | 0.00 | 0.000 | +2.500 | 0.407 | 4.91 | 0.274 | 0.950 | +0.982 | −0.012 | 1,686 | 148.2 | 0.65 |
| `neg_070_spatial` | 0.70000 | 1.0 | 64 | spatial (8) | 0.00 | −3.400 | +0.800 | 0.632 | 5.02 | 0.246 | 0.954 | +0.980 | −0.068 | 1,037 | 102.6 | 0.47 |
| `neg_090_spatial` | 0.90000 | 1.0 | 64 | spatial (8) | 0.00 | −5.800 | −0.400 | 0.891 | 5.15 | 0.217 | 0.962 | +0.978 | −0.135 | 637 | 74.4 | 0.35 |
| `neg_080_rel_080` | 0.80000 | 0.8 | 64 | spatial (8) | 0.00 | −4.600 | +0.200 | 0.716 | 5.05 | 0.240 | 0.957 | +0.979 | −0.070 | 896 | 94.6 | 0.44 |
| `neg_080_rel_050` | 0.80000 | 0.5 | 64 | spatial (8) | 0.00 | −4.600 | +0.200 | 0.716 | 5.05 | 0.240 | 0.957 | +0.979 | −0.070 | 896 | 94.6 | 0.44 |
| `neg_080_uninf_temporal` | 0.80000 | 0.5 | 64 | temporal (8) | 0.00 | −4.600 | +0.200 | 0.801 | 5.12 | 0.222 | 0.960 | +0.843 | +0.023 | 702 | 84.0 | 0.43 |
| `neg_080_iid_uninf` | 0.80000 | 0.5 | 64 | temporal (1) | 0.00 | −4.600 | +0.200 | 0.803 | 4.92 | 0.272 | 0.955 | −0.001 | −0.002 | 1,368 | 125.3 | 0.72 |
| `neg_080_dwell_12` | 0.80000 | 1.0 | 12 | spatial (8) | 0.00 | −4.600 | +0.200 | 0.758 | 5.08 | 0.233 | 0.959 | +0.872 | −0.034 | 804 | 92.0 | 0.58 |
| `neg_080_dwell_128` | 0.80000 | 1.0 | 128 | spatial (8) | 0.00 | −4.600 | +0.200 | 0.696 | 5.08 | 0.235 | 0.958 | +0.993 | −0.102 | 871 | 92.1 | 0.33 |
| `neg_080_static` | 0.80000 | 1.0 | None | spatial (8) | 0.00 | −4.600 | +0.200 | 0.658 | 5.07 | 0.235 | 0.958 | +1.000 | −0.169 | 864 | 90.7 | 0.00 |
| `neg_080_temporal` | 0.80000 | 1.0 | 64 | temporal (8) | 0.00 | −4.600 | +0.200 | 0.801 | 5.12 | 0.222 | 0.960 | +0.843 | +0.023 | 702 | 84.0 | 0.43 |
| `neg_080_mixed` | 0.80000 | 1.0 | 64 | mixed (8) | 0.00 | −4.600 | +0.200 | 0.762 | 5.05 | 0.241 | 0.957 | +0.908 | −0.008 | 826 | 88.3 | 0.42 |
| `neg_080_charged` | 0.80000 | 1.0 | 64 | spatial (8) | 0.25 | −4.600 | +0.200 | 0.711 | 5.07 | 0.236 | 0.958 | +0.980 | −0.002 | 788 | 87.0 | 0.42 |

Notice the concrete gap between nominal design and realized exposure:
- Nominal uptake is `6`, whereas **realized uptake drops to `4.84–5.15`** because `22–29%` of gathers hit depleted or partially depleted sites.
- In `spatial` mode with `always_gather`, `realized bad|bad` falls **well below** nominal `p_bad` (e.g., `0.632` vs `0.700`, `0.658` vs `0.800` in static) because agents on bad patches die faster (survivorship bias), leaving surviving agents concentrated on good patches (`corr_same = +0.978 to +1.000`, `repeat_visit_rate = 0.945–0.962`).
- In `temporal` `block_ticks=1` (`neg_080_iid_uninf`), spatial correlation vanishes (`-0.001`) and `realized bad|bad` matches nominal `0.803`.

#### Adaptive Diagnostic Reference vs. Strongest Non-Learning Alternative (Separated Outcomes & 10 pp Target)

| Regime | Adaptive surv. / pers. / births / good / net·dec⁻¹ | Strongest non-learning (pers.) | Strongest non-learning (births) | Strongest non-learning (good) | Strongest non-learning (net/dec) | Surv. gap | Pers. gap (≥10 pp?) | Good gap (≥10 pp?) | Births gap | Net/dec gap |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `pos_d4_144_512` | 1.00 / 0.51 / 143.8 / 0.958 / +0.839 | `baseline` (0.155) | `baseline` (91.0) | `immediate_feedback` (0.988) | `always_gather` (+1.878) | +0.000 | +0.354 (Yes) | −0.029 (No) | +52.8 | −1.038 |
| `neutral_5_12` | 1.00 / 0.51 / 144.2 / 0.938 / +0.775 | `baseline` (0.169) | `baseline` (102.3) | `immediate_feedback` (0.982) | `always_gather` (+1.531) | +0.000 | +0.342 (Yes) | −0.044 (No) | +41.8 | −0.756 |
| `neg_070_spatial` | 1.00 / 0.58 / 141.8 / 0.896 / +0.661 | `timers` (0.034) | `baseline` (30.3) | `immediate_feedback` (0.966) | `immediate_feedback` (+0.696) | +0.500 | +0.551 (Yes) | −0.070 (No) | +111.5 | −0.034 |
| `neg_090_spatial` | 1.00 / 0.63 / 138.7 / 0.864 / +0.588 | `timers` (0.034) | `timers` (20.0) | `immediate_feedback` (0.944) | `immediate_feedback` (+0.351) | +0.833 | +0.594 (Yes) | −0.080 (No) | +118.7 | +0.237 |
| `neg_080_rel_080` | 1.00 / 0.53 / 135.3 / 0.858 / +0.561 | `timers` (0.023) | `baseline` (26.2) | `immediate_feedback` (0.962) | `immediate_feedback` (+0.587) | +0.667 | +0.504 (Yes) | −0.103 (No) | +109.2 | −0.026 |
| `neg_080_rel_050` | 1.00 / 0.51 / 130.2 / 0.851 / +0.555 | `immediate_feedback` (0.005) | `baseline` (26.2) | `immediate_feedback` (0.962) | `immediate_feedback` (+0.587) | +0.667 | +0.507 (Yes) | −0.111 (No) | +104.0 | −0.032 |
| `neg_080_uninf_temporal` | 1.00 / 0.28 / 68.2 / 0.770 / +0.381 | `baseline` (0.004) | `baseline` (7.2) | `immediate_feedback` (0.902) | `immediate_feedback` (+0.073) | +0.833 | +0.275 (Yes) | −0.132 (No) | +61.0 | +0.308 |
| `neg_080_iid_uninf` | 0.33 / 0.00 / 0.8 / 0.587 / −0.004 | `baseline` (0.000) | `baseline` (1.8) | `timers` (0.604) | `baseline` (−0.113) | +0.333 | +0.003 (No) | −0.018 (No) | −1.0 | +0.110 |
| `neg_080_dwell_12` | 1.00 / 0.33 / 81.5 / 0.817 / +0.461 | `timers` (0.081) | `timers` (25.8) | `immediate_feedback` (0.924) | `immediate_feedback` (+0.248) | +0.833 | +0.253 (Yes) | −0.107 (No) | +55.7 | +0.213 |
| `neg_080_dwell_128` | 1.00 / 0.51 / 116.7 / 0.875 / +0.584 | `timers` (0.020) | `baseline` (36.3) | `lose_shift` (0.969) | `immediate_feedback` (+0.755) | +0.500 | +0.488 (Yes) | −0.094 (No) | +80.3 | −0.171 |
| `neg_080_static` | 1.00 / 0.23 / 84.7 / 0.864 / +0.479 | `immediate_feedback` (0.031) | `baseline` (41.2) | `immediate_feedback` (0.976) | `immediate_feedback` (+0.975) | +0.167 | +0.201 (Yes) | −0.112 (No) | +43.5 | −0.496 |
| `neg_080_temporal` | 1.00 / 0.62 / 147.2 / 0.851 / +0.566 | `timers` (0.090) | `timers` (25.3) | `immediate_feedback` (0.902) | `immediate_feedback` (+0.073) | +0.833 | +0.527 (Yes) | −0.051 (No) | +121.8 | +0.494 |
| `neg_080_mixed` | 1.00 / 0.57 / 139.7 / 0.864 / +0.602 | `timers` (0.090) | `timers` (31.7) | `immediate_feedback` (0.938) | `immediate_feedback` (+0.306) | +0.667 | +0.475 (Yes) | −0.074 (No) | +108.0 | +0.296 |
| `neg_080_charged` | 1.00 / 0.32 / 99.8 / 0.886 / +0.506 | `timers` (0.035) | `inactive` (27.8) | `immediate_feedback` (0.962) | `immediate_feedback` (+0.376) | +0.667 | +0.284 (Yes) | −0.076 (No) | +72.0 | +0.130 |

**Key ecology calibration findings:**
1. **Non-learning baselines expose metric traps.** `immediate_feedback` and `lose_shift` achieve the highest `good_gather_rate` (`0.902–0.988`) in **every** persistent regime by halting/moving after a bad harvest—yet collapse to `0.00–0.14` population persistence and `1.3–28.7` births at `p_bad ≥ 0.70`. Conversely, `always_gather` achieves the highest `net_energy_per_decision` in `pos_d4_144_512` (`+1.878`) and `neutral_5_12` (`+1.531`) while producing **`0.0` births** and `0.00` survival because it never rests to mate.
2. **Spatial/block persistence leaks into `adaptive` even at `cue_reliability = 0.50`.** In `neg_080_rel_050` (spatial) and `neg_080_uninf_temporal` (`block_ticks=8`), `adaptive` still clears `+10 pp` persistence (`+0.507`, `+0.275`) solely because staying parked while resting/gathering exploits local site persistence and marginally positive `adv_marg = +0.200`. Under true memoryless i.i.d. uninformative cues (`neg_080_iid_uninf`, `block_ticks=1`), `adaptive` collapses to `pers=0.00`, `births=0.8` (below `baseline` `1.8`), and `good_gap=-0.018`.
3. **Controller charges reduce absolute headroom.** Adding `0.25` energy charge per tick (`neg_080_charged`) reduces `adaptive` persistence from `~0.58` to `0.32` (`7,340.5` total charge energy) and births from `~140` to `99.8`.

---

## 2. W32 Reciprocal Invasion Fitness Metrics & the −507.5 Anomaly

### 2.1 Reproduction on Fresh Origins (16 fresh origins, 384 trials, SHA-256 `a5b032d8af041a000d68170c1075f7e988e626a4b779a5e4234bbfb7e03d78e0`)

`examples/research/delay/invasion/mechanism_audit.py` wraps the unmodified `examples/research/delay/stream.hpp` engine in a temporary C++20 harness (single-threaded, `-O3 -fno-strict-aliasing`, cleaned up immediately) on **16 fresh seeds** `805000017 + 2029 * i` (`i = 0..15`), strictly disjoint from `competition.cpp` dev seed `800000001` and the historical 80-origin panel `800100011 + 2017 * i`.

Note on death-cause classification: because W32 may reuse a dead slot for a birth within the same tick, post-tick `energy/health/age` are exact only for unreused slots (`!alive(slot)`). For reused slots, age-limit mortality (`pre_age + 1 > pre_lifespan`) is classified exactly, and remaining reused-slot deaths are counted separately as `deaths_reused_non_age` so `deaths_energy + deaths_health + deaths_age + deaths_reused_non_age == deaths` identically in all 384 trials.

### 2.2 Exact Causal Mechanism of the 80/80 Dominance vs. −507.5 Fewer Breeding Children Anomaly

On the historical 80-origin panel (`RESULTS.md`), `minimal` beat `tag` in frequency in `80/80` worlds (`83.05%` vs `5.38%`), earned `+0.95` extra direct founder credits (`4.87` vs `3.92`), raised net intake (`482,725` vs `372,932`), cut spoilage (`5.06%` vs `12.50%`), and lowered breeding children by **`−507.5`** (`7,878` vs `8,386`, `0/0/80`).

On the 16 fresh origins (`core_viable`, `strength=256`, `decay=1`, `birth_cap=512`, `min_energy=30`, `hom32`, `horizon=1800`), `first == minimal` held **identically on every counter** in all 16/16 origins (`tag == cut` likewise), and the paired `minimal - tag` decomposition reproduces and explains the anomaly:

| Paired metric (`minimal - tag`, 16 fresh origins) | Mean delta | Wins / Ties / Losses | Mechanistic role |
| --- | ---: | ---: | --- |
| `frequency` | **+0.6333** | 16 / 0 / 0 | Sweeps within viable resident population |
| `parent_credits_per_founder` | **+0.8750** | 15 / 0 / 1 | Marked founders out-reproduce inert founders |
| `spoiled_rate` | **−0.0671** | 0 / 0 / 16 | Avoids spoiled harvests (`12.51%` → `5.81%`) |
| `net_intake` | **+93,870.5** | 16 / 0 / 0 | Higher food intake (`373,602` → `467,473`) |
| `deaths_energy` (unreused) | **−764.25** | 0 / 0 / 16 | Sharp drop in starvation deaths |
| `deaths_health` (unreused) | **+1,475.63** | 16 / 0 / 0 | Survivors shift from starvation to health attrition |
| `deaths_age` | **+0.81** | 10 / 0 / 6 | Slightly more agents reach age limit |
| `deaths_reused_non_age` | **−1,049.13** | 0 / 0 / 16 | Fewer simultaneous-tick slot replacements |
| `mean_lifespan` | **+2.9820 ticks** | 16 / 0 / 0 | Agents live longer (`86.92` → `89.90`) |
| `mean_age_first_repro` | **+1.7551 ticks** | 16 / 0 / 0 | Slower entry to first reproduction (`46.16` → `47.91`) |
| `population_turnover` (`deaths / mean_alive`) | **−0.6481** | 0 / 0 / 16 | Lower replacement rate at the 512 cap (`19.61` → `18.96`) |
| `births` | **−336.94** | 0 / 0 / 16 | Fewer total births at cap (`10,222.5` → `9,885.6`) |
| `deaths` | **−336.94** | 0 / 0 / 16 | Exact cap balance (`9,969.2` → `9,632.3`) |
| `breeders` (distinct breeding children) | **−392.13** | 0 / 0 / 16 | Fewer births + delayed first reproduction |
| `mean_offspring` (completed trial-born) | **−0.0007** | 7 / 0 / 9 | Virtually identical world-average lifetime offspring (`1.965`) |
| `mean_alive` | **−0.3953** | 2 / 0 / 14 | Essentially constant density (`0.496`) |
| `ticks_at_cap_fraction` | **+0.0013** | 14 / 1 / 1 | Both arms pinned at 512 cap ~52% of horizon |

**Resolution of the paradox:**
1. **Within-world selection (why `minimal` wins 16/16 and 80/80):** Inside the same `core_viable` world, `minimal` carriers out-reproduce pure blank residents (`inv_off = 2.105` vs `res_off = 1.828`, `+0.277` lifetime offspring per completed agent) and reproduce **2.94 ticks earlier** (`inv_afr = 46.49` vs `res_afr = 49.43`).
2. **Between-world cap/turnover artifact (why `breeders` drops −392 / −507.5):** Because both worlds sit at the 512-agent cap (`mean_alive ≈ 508`), reducing spoilage deaths extends population-wide lifespan (`+2.98` ticks), slashes population turnover (`−0.648`), and shifts `mean_age_first_repro` later (`+1.76` ticks), yielding `−336.9` fewer deaths, `−336.9` fewer births, and `−392.1` fewer distinct breeding children—even while per-agent lifetime offspring (`1.965`) is unchanged.

### 2.3 Full Separated Metrics Table (16 fresh origins)

| Experiment / Condition | Freq. | Surv. / Maj. / Fix. | Mean alive (dens.) | Cap frac. | Births | Breeders | Deaths | Turnover | Life | Off. | AFR | Credits/fdr | Spoiled | Net intake | Inv. life / off / AFR | Res. life / off / AFR |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `core_viable`: `blank` ← `tag` (`hom32`) | 0.077 | 1.00 / 0.00 / 0.00 | 508.3 (0.496) | 0.519 | 10,222.5 | 8,302.8 | 9,969.2 | 19.61 | 86.92 | 1.965 | 46.16 | 3.918 | 0.1251 | 373,602 | 88.8 / 1.92 / 47.5 | 87.0 / 1.96 / 46.1 |
| `core_viable`: `blank` ← `cut` (`hom32`) | 0.077 | 1.00 / 0.00 / 0.00 | 508.3 (0.496) | 0.519 | 10,222.5 | 8,302.8 | 9,969.2 | 19.61 | 86.92 | 1.965 | 46.16 | 3.918 | 0.1251 | 373,602 | 88.8 / 1.92 / 47.5 | 87.0 / 1.96 / 46.1 |
| `core_viable`: `blank` ← `noise` (`hom32`) | 0.114 | 1.00 / 0.00 / 0.00 | 508.1 (0.496) | 0.520 | 10,138.6 | 8,249.2 | 9,884.7 | 19.46 | 87.63 | 1.965 | 45.91 | 4.109 | 0.1250 | 392,176 | 91.1 / 1.95 / 44.9 | 87.3 / 1.96 / 46.2 |
| `core_viable`: `blank` ← `recent` (`hom32`) | 0.060 | 1.00 / 0.00 / 0.00 | 508.1 (0.496) | 0.519 | 10,167.5 | 8,273.7 | 9,913.6 | 19.51 | 87.38 | 1.965 | 45.85 | 4.137 | 0.1250 | 386,876 | 90.6 / 1.93 / 45.1 | 87.0 / 1.97 / 46.0 |
| `core_viable`: `blank` ← `minimal` (`hom32`) | 0.710 | 1.00 / 0.94 / 0.00 | 507.9 (0.496) | 0.520 | 9,885.6 | 7,910.7 | 9,632.3 | 18.96 | 89.90 | 1.965 | 47.91 | 4.793 | 0.0581 | 467,473 | 88.3 / 2.11 / 46.5 | 91.6 / 1.83 / 49.4 |
| `core_viable`: `blank` ← `first` (`hom32`) | 0.710 | 1.00 / 0.94 / 0.00 | 507.9 (0.496) | 0.520 | 9,885.6 | 7,910.7 | 9,632.3 | 18.96 | 89.90 | 1.965 | 47.91 | 4.793 | 0.0581 | 467,473 | 88.3 / 2.11 / 46.5 | 91.6 / 1.83 / 49.4 |
| `core_viable`: `blank` ← `second` (`hom32`) | 0.546 | 1.00 / 0.75 / 0.00 | 507.9 (0.496) | 0.520 | 9,831.2 | 7,671.3 | 9,579.6 | 18.86 | 90.39 | 1.964 | 48.61 | 4.871 | 0.0370 | 712,539 | 89.1 / 2.14 / 48.2 | 91.8 / 1.80 / 49.0 |
| `reciprocal`: `first` ← `second` (`hom32`) | 0.029 | 1.00 / 0.00 / 0.00 | 507.8 (0.496) | 0.523 | 9,482.7 | 7,181.9 | 9,231.8 | 18.18 | 93.12 | 1.947 | 49.24 | 4.613 | 0.0077 | 706,940 | 94.9 / 1.86 / 49.3 | 93.0 / 1.95 / 49.2 |
| `reciprocal`: `minimal` ← `second` (`hom32`) | 0.007 | 1.00 / 0.00 / 0.00 | 507.8 (0.496) | 0.523 | 9,480.4 | 7,170.9 | 9,226.9 | 18.17 | 93.17 | 1.947 | 49.30 | 4.539 | 0.0060 | 715,055 | 99.4 / 1.72 / 52.7 | 92.9 / 1.96 / 49.1 |
| `reciprocal`: `second` ← `first` (`hom32`) | **0.223** | 1.00 / 0.06 / 0.00 | 507.7 (0.496) | 0.522 | 9,448.4 | 6,989.4 | 9,196.7 | 18.11 | 93.42 | 1.944 | 47.50 | 4.625 | 0.0097 | 1,135,754 | 92.1 / 2.02 / 45.1 | 94.1 / 1.92 / 48.1 |
| `reciprocal`: `second` ← `minimal` (`hom32`) | **0.113** | 1.00 / 0.00 / 0.00 | 507.7 (0.496) | 0.522 | 9,433.4 | 6,975.2 | 9,184.2 | 18.09 | 93.56 | 1.943 | 47.41 | 4.523 | 0.0065 | 1,166,529 | 97.6 / 1.87 / 48.0 | 93.6 / 1.94 / 47.5 |
| `polarity_rev` (`map=-1`): `blank` ← `tag` | 0.082 | 1.00 / 0.00 / 0.00 | 508.3 (0.496) | 0.519 | 10,214.3 | 8,301.9 | 9,962.2 | 19.60 | 87.04 | 1.964 | 46.48 | 3.844 | 0.1249 | 371,629 | 86.8 / 1.98 / 46.7 | 87.1 / 1.96 / 46.5 |
| `polarity_rev` (`map=-1`): `blank` ← `minimal` | **0.0003** | 1.00 / 0.00 / 0.00 | 508.2 (0.496) | 0.519 | 10,218.3 | 8,314.3 | 9,966.9 | 19.61 | 86.94 | 1.965 | 46.01 | 3.480 | 0.1286 | 375,098 | 110.7 / 1.49 / 51.9 | 86.5 / 1.97 / 45.9 |
| `polarity_rev` (`map=-1`): `blank` ← `neg_minimal` | **0.687** | 1.00 / 0.94 / 0.00 | 507.9 (0.496) | 0.520 | 9,899.8 | 7,923.1 | 9,646.8 | 18.99 | 89.73 | 1.964 | 47.83 | 4.535 | 0.0616 | 462,901 | 88.4 / 2.11 / 46.3 | 91.1 / 1.84 / 49.2 |
| `polarity_rev` (`map=-1`): `blank` ← `neg_second` | **0.547** | 1.00 / 0.94 / 0.00 | 507.9 (0.496) | 0.520 | 9,844.4 | 7,669.2 | 9,593.1 | 18.89 | 90.28 | 1.964 | 48.33 | 4.691 | 0.0360 | 710,799 | 88.9 / 2.14 / 47.9 | 91.7 / 1.80 / 48.8 |
| `zygosity`: `blank` ← `minimal` (`het32`) | 0.667 | 1.00 / 0.88 / 0.00 | 508.0 (0.496) | 0.521 | 9,910.4 | 7,928.8 | 9,659.9 | 19.02 | 89.63 | 1.963 | 47.82 | 4.352 | 0.0642 | 456,553 | 88.3 / 2.11 / 46.3 | 90.9 / 1.84 / 49.1 |
| `zygosity`: `blank` ← `second` (`het32`) | 0.557 | 1.00 / 0.75 / 0.00 | 507.9 (0.496) | 0.520 | 9,815.4 | 7,629.9 | 9,562.8 | 18.83 | 90.50 | 1.962 | 48.57 | 4.754 | 0.0336 | 728,218 | 89.0 / 2.13 / 48.2 | 92.1 / 1.78 / 49.0 |
| `capacity_320`: `blank` ← `tag` (`cap=320`) | 0.096 | 1.00 / 0.00 / 0.00 | 333.2 (0.325) | 0.897 | 6,723.7 | 5,285.2 | 6,650.7 | 19.96 | 83.12 | 1.957 | 31.77 | 2.512 | 0.1252 | 269,502 | 88.0 / 1.85 / 34.4 | 83.1 / 1.96 / 31.8 |
| `capacity_320`: `blank` ← `minimal` (`cap=320`) | 0.241 | 1.00 / 0.00 / 0.00 | 334.2 (0.326) | 0.904 | 6,554.2 | 5,156.0 | 6,480.1 | 19.39 | 85.66 | 1.957 | 33.08 | 2.633 | 0.0906 | 306,832 | 90.8 / 2.05 / 34.2 | 84.6 / 1.92 / 32.9 |
| `crowding_me60`: `blank` ← `tag` (`me=60`) | 0.000 | 0.00 / 0.00 / 0.00 | 243.3 (0.238) | 0.068 | 309.5 | **153.5** | 565.5 | 2.33 | 204.26 | 0.494 | 21.47 | 1.812 | 0.1249 | 720 | 205.0 / 0.50 / 27.0 | 203.8 / 0.49 / 21.0 |
| `crowding_me60`: `blank` ← `minimal` (`me=60`) | 0.063 | 0.06 / 0.06 / 0.06 | 255.2 (0.249) | 0.087 | 784.3 | **564.8** | 1,008.7 | 3.34 | 196.30 | 0.610 | 23.90 | 2.078 | 0.0488 | 42,534 | 184.4 / 0.71 / 26.8 | 204.9 / 0.49 / 22.3 |
| `rescue_hard` (`s=1024`): `blank` ← `tag` | 0.000 | 0.00 / 0.00 / 0.00 | 225.9 (0.221) | 0.102 | 1,009.2 | 743.5 | 1,265.2 | 5.61 | 86.74 | 1.127 | 25.17 | 3.531 | 0.4986 | 69 | 87.1 / 1.13 / 25.0 | 86.9 / 1.13 / 25.2 |
| `rescue_hard` (`s=1024`): `blank` ← `minimal` | 0.875 | 0.88 / 0.88 / 0.88 | 361.0 (0.353) | 0.093 | 7,545.8 | 6,243.0 | 7,472.6 | 20.09 | 78.93 | 1.852 | 18.89 | 4.926 | 0.0801 | 359,578 | 81.2 / 2.01 / 15.8 | 70.9 / 1.26 / 31.9 |
| `rescue_hard` (`s=1024`): `blank` ← `second` | 0.813 | 0.81 / 0.81 / 0.81 | 329.1 (0.321) | 0.078 | 6,446.1 | 5,252.6 | 6,423.3 | 19.14 | 81.48 | 1.830 | 19.55 | 4.480 | 0.0668 | 365,816 | 85.9 / 2.01 / 16.0 | 71.0 / 1.24 / 32.0 |

### 2.4 Additional Discoveries from Reciprocal, Polarity, Zygosity, and Crowding Interventions

1. **Diploid epistasis breaks `first == minimal` in reciprocal competition against `second`.** Although `first` and `minimal` are byte-identical on every counter against `blank` residents, when paired directly against `second` in diploid `(invader, resident)` heterozygotes, **`first` invades `second` nearly twice as fast as `minimal`** (`22.3%`, `1/16` majority, `inv_off = 2.020` vs `res_off = 1.916`) compared with `minimal` (`11.3%`, `0/16` majority, `inv_off = 1.867` vs `res_off = 1.941`). Both strongly resist invasion by `second` (`2.9%` into `first`, `0.7%` into `minimal`). Meanwhile `second` + `first`/`minimal` cuts spoilage to `0.6–1.0%` and triples net intake (`1.14–1.17M` vs `374k` for `tag`), yet yields the **lowest** `breeders` count (`6,975–6,989`, `~−1,320` vs `tag`).
2. **Sign-reversal symmetry holds.** Under `mapping = -1`, uninverted `+minimal` collapses to `0.03%` (`inv_off = 1.494` vs `res_off = 1.974`), while `-minimal` and `-second` mirror their positive-polarity invasion trajectories (`68.7%` and `54.7%` mean frequency, `15/16` majorities, `−378.8` and `−632.7` breeders vs `tag`).
3. **Matched dose (`32` copies) separates zygosity.** `minimal` spreads slightly faster in 16 homozygotes (`71.0%`) than in 32 heterozygotes (`66.7%`), while `second` is slightly higher in 32 heterozygotes (`55.7%`) than in 16 homozygotes (`54.6%`).
4. **Capacity/crowding flips the sign of the breeder contrast.** Under `capacity_320` (`ticks_at_cap ≈ 0.90`, tick-entry `kBirth` gating yields mean alive `333–334`), `minimal` still lowers `breeders` (`5,156.0` vs `5,285.2`, `−129.2`) and raises lifespan (`85.66` vs `83.12`). When reproduction is pushed far below capacity via `crowding_me60` (`min_energy=60`, `ticks_at_cap = 0.07–0.09`), the breeder deficit **reverses completely** (`564.8` vs `153.5`, **`+411.3` more breeders** for `minimal`), confirming that the negative breeder contrast is a carrying-capacity turnover phenomenon.

---

## 3. Read-Only Audit of Breeding-Child Counts in Autopilot and Research Ranking

All historical rankings were inspected read-only and remain unmodified (`historical_rankings_modified = false`, `universal_scalar_fitness_substituted = false`).

| File | Uses `breeders`? | Verified role |
| --- | :---: | --- |
| `examples/research/duet/autopilot/coordinator/attention.py` | No | Review-queue ranking uses pre-challenge flags, carrier shares, and response ratios. |
| `examples/research/duet/autopilot/prospect/policy.py` | No | Adaptive wave ranking uses forecast errors, survival, boundary distance `|share - 1/3|`, and seed. |
| `examples/research/duet/autopilot/inquiry/policy.py` | No | Birth-case ranking uses cancellation/ID-control flip stability, repeats, pedigree absence, seed, and UID. |
| `examples/research/duet/autopilot/why_check/screen.py` | No | Birth nomination uses transmitted copies, population size at birth tick, and hash. |
| `examples/research/duet/autopilot/desk/discover.py` | No | Casebook ordering uses priority integers and card IDs. |
| `examples/research/duet/autopilot/finder/run.py` | Yes (feature) | Includes `window_mean/breeders` as a candidate survival-prediction feature in 5-fold CV. |
| `examples/research/duet/autopilot/lifetime/assay.py` | Guard | Explicitly prohibits using assessment scores as a breeding or selection signal. |
| `examples/research/delay/RESULTS.md` | Yes (endpoint) | Uses distinct window-born breeding children as primary population-level outcome contrast. |
| `examples/research/delay/portability/PLAN.md` | Yes (predictor) | Includes distinct breeding children among donor-level outcome predictors. |
| `examples/research/week/analyze.py` | Yes (endpoint) | Uses `breeders`/`test_breeders` alongside survival as primary comparison endpoints. |
| `examples/research/duet/compare.py` | Yes (endpoint) | Computes intact minus control breeding children across timing/cue/cut/reset contrasts. |
| `examples/research/delay/invasion/RESULTS.md` | Documented caveat | Documents `80/80` frequency dominance alongside `−507.5` fewer breeding children. |

**Recommendation (no replacement scalar):** Do **not** replace breeding-child counts with another universal scalar fitness metric. Historical Autopilot review queues do not rank by breeding children; where `delay/`, `week/`, and `duet/` research analyses report `breeders`, retain the historical count unchanged for comparability and always report **frequency, establishment, individual lifetime offspring, population turnover, age at first reproduction, lifespan, intake, persistence, rescue, and density** side-by-side.

---

## 4. Verification

```text
env -u PYTHONPATH /.../python -m pytest -q -ra -o addopts= \
  examples/research/duet/eimf/test_ecology_calibration.py \
  examples/research/delay/invasion/test_mechanism_audit.py
8 passed in 8.61s
```

Reproduce the full summaries directly:

```text
env -u PYTHONPATH /.../python -m examples.research.duet.eimf.ecology_calibration --origins 6
env -u PYTHONPATH /.../python -m examples.research.delay.invasion.mechanism_audit --origins 16
```
