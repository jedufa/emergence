# EIMF Self-Connection Evolutionary History (Step 2) and Functional Memory Investigation (Step 4)

- **Date:** 2026-12-29
- **Schema / Modules:** `eimf.selfloop-history.v1` (`examples/research/duet/eimf/selfloop_history.py`), `eimf.functional-memory.v1` (`examples/research/duet/eimf/functional_memory.py`)
- **Status:** `experimental_status="unqualified"`, `erg_commissioned=False`, `execution_authority=False`
- **Constraints Preserved:** strictly `<= 6` computational rows (`max_rows=6`), `input_mode="native_energy"` (`externally_supplied_computation=False`, `native_sensors_unchanged=True`, zero external `cue*obs_fb`), `growth_mode="silent_copy"`, pure CPU analysis, deterministic `scientific_sha256` separated from `execution_metadata`.
- **Source Handoff:** `eiel.sixrow_1024_handoff.v1` (`source_sha256=e9ee963e04ed66dcba91a709dd19479719a8d2cc7995b65e378fe601766a8ca4`, `scientific_sha256=30148a3242fac0fc9f510d8f26eebffa7b01d427f0673de0a0139aaf1ff46f71`, `source_handoff_sha256=ea94807c420ae5c9ffe86c1145b0472694d500b504e2e070bdc7cfdb83c9b971`).
- **Analysis Digests:**
  - Step 2 (`selfloop_history.py`): `scientific_sha256=dd20c7db7011222c998c7a403eff851d26b73fe3baf09fe4100eebcab710652a` (`14.06s` pure CPU, excluded from scientific digest).
  - Step 4 (`functional_memory.py`): `scientific_sha256=b4e3c407b34734108d67a0a469bfa52e68d851a973b40cfb88956c036d9b4c3a` (`74.67s` pure CPU, excluded from scientific digest).

---

## Executive Summary

1. **Step 2 (Evolutionary History):** Across **1,024 paired origins** (`0..4,096` ticks) plus **128 extended origins** (`0..8,192` ticks) and **8,760 sampled descendants** (`3,623` `False`, `5,137` `True`):
   - Self-connections are present as **standing random variation at `tick=0`** in `1,024/1,024` origins (`96.0%` agent prevalence; `50.04%` `+1` / `49.96%` `-1` because founders draw alleles uniformly in `{-2,-1,0,+1,+2}` across `init_rows=2`).
   - On **newly grown rows (`row >= 2`)**, `1,069/1,114` (`96.0%`) nonzero diagonal loci carry `silent_copy` provenance marks (`marks_a`/`marks_b`), while `45/1,114` (`4.0%`) are unmarked (point mutation or cleared mark).
   - **Sign shift under sustained selection:** `+1` edge share collapses from `50.0%` (`t=0`) and `52.5%` (`t=256`) to **`27.4%` (`72.6%` `diag=-1`) at `t=4,096`** (`156/1,024` `True` vs `75/1,024` `False` surviving) and **`17.5%` (`82.5%` `diag=-1`) at `t=8,192`** (`17/128` vs `5/128`).
   - **Benefit onset vs spoilage shift:** Positive `True - False` deltas emerge at `t=256` for births (`+52.0`) and net energy (`+7,358.5`), and at `t=512` for survival (`+0.1494`, `p=5.69e-28`). Spoiled gather rate (`True - False`) is *slightly higher* during `t=256..1,024` (`+0.0056` to `+0.0074`) and **flips negative (fewer spoiled gathers) only at `t=4,096` (`-0.00354 [-0.00551, -0.00157]`)**, coinciding with the sweep to `diag=-1`.
   - **Causal ablation by sign and motif (`n=740` forked worlds, `freeze_mutations=True`, 2,048 post-fork ticks):** `negative_only` worlds lose **`+127,906.6`** net energy and **`+0.1026`** survival when ablated (and **`+104,827.2`** when flipped), far exceeding `positive_only` (`+66,765.9`, survival `-0.0452`). `damped_1row_pos` (`n=13`) actually *gained* `+116,546.1` net energy when flipped (`+1 -> -1`). `no_diag_feedforward` controls (`n=14`) show CI straddling zero (`-16,967.4 [-57,560.3, +24,282.1]`). **237/740 (`32.0%`) counterexamples** are retained explicitly.
2. **Step 4 (Functional Memory):** Verdict = **`unresolved`** (NOT `demonstrated`).
   - **State strongly influences behavior:** `58/58` tested `self_connections=True` descendants (and `18/20` `False` controls) changed actions under state perturbations; clamping `h=0` every tick (`persistent_zero_ablation`) caused massive net-energy loss in **both** `True` (`+274.30 [+222.09, +325.49]`, survival `+0.2337`) and `False` (`+301.03 [+202.13, +397.34]`, survival `+0.0262`).
   - **Yet >2-tick retained memory did NOT beat unbiased fork-boundary controls cohort-wide:** Once an adversarial alternating `±16` `older_history_replaced` perturbation (which artificially injected `±480` drift into `diag=-1` rows and briefly caused a spurious preliminary `"demonstrated"` flag!) was replaced with **unbiased mean-flattened `older_history_replaced`** alongside **`recent_2_only`** and **mandatory `reset_hidden_state` gating**:
     - `reset_hidden_state`: `-7.53 [-25.11, +10.49]` net energy (`p=0.332`, `22/52`), survival `-0.0214 [-0.0379, -0.0056]`.
     - `older_history_replaced` (mean-flattened): **`-17.96 [-31.38, -4.64]`** (`p=0.00188`, `8/35`), survival `-0.0190 [-0.0328, -0.0064]`.
     - `recent_2_only`: **`-16.11 [-28.99, -2.10]`** (`p=0.00763`, `10/37`), survival `-0.0171 [-0.0302, -0.0036]`.
     - `scrambled_history`: `+50.28 [+31.52, +70.29]` (`p=0.000294`, `31/39`) — positive because permuting a rising warmup energy trace injects stale parity offsets.
     - `False` controls (`n=20`): exact **`0.00` (`0/0`)** on `older_history_replaced`, `recent_2_only`, and `scrambled_history` (confirming `<=2`-row `j<i` circuits cannot retain >2-tick history).
   - **Individual classifications (`n=58` `True`):** `3` `beneficial_functional_memory` (CP95 `[0.0108, 0.1438]`), `7` `harmful_state_effect` (CP95 `[0.0499, 0.2330]`), `48` `neutral_state_effect` (CP95 `[0.7057, 0.9141]`), `0` `no_state_effect` (CP95 `[0.0000, 0.0616]`). Individual candidate `o=820139243, u=7969` (`cascade_through_diag`, `diag=[-1,-1,-1]`) beat all 4 unbiased controls (`rst=+47.8 [+12.1,+81.8]`, `old=+31.0`, `scr=+24.4`, `rc2=+39.5`, `p0=+150.2`), while `7` organisms consistently performed better after stale warmup state was wiped (`o=820215927, u=2873`: `rst=-242.3`).
   - **Honest separation of claims:** `self_connections=True` with `diag=-1` clearly provides strong **causal evolutionary fitness advantage and dynamic closed-loop state control** in multi-agent W32, while **cohort-wide beneficial >2-tick functional memory retention remains `unresolved`** in isolated native-energy living counterfactuals.

---

## Step 2 — EIMF Evolutionary History of Self-Connections

### 2.1 First Appearance & Origin Mechanism (`silent_copy` vs Point Mutation)

- **Tick-0 standing variation (`init_rows=2`):** `1,024/1,024` origins carry nonzero `diag[i]` at `t=0` (`209,922` `+1` edges, `209,548` `-1` edges, `pos_frac=0.5004`, pooled agent prevalence `0.960`). Zero origins lacked diagonals at `t=0` and acquired them later.
- **First event horizons (`n=1,024`):** `diag_nonzero`, `diag_pos`, `diag_neg` all at `t=0` (`1,024/1,024`); `diag_copies > 0` first observed at `t=256` (`936`), `t=512` (`36`), `t=1,024` (`3`); `lag7_hidden_delta > 0` and `lag7_action_delta > 0` first observed at `t=256` (`1,024/1,024`).
- **Descendant provenance via `mem::Strand::tags` (`marks_a`/`marks_b`):**
  - All nonzero diagonal loci across sampled `True` descendants: `1,131` `silent_copy_marked` vs `8,186` `unmarked_point_or_founder` (`+1`: `499`/`3,920`; `-1`: `632`/`4,266`).
  - **Grown rows (`row >= init_rows = 2`, `1,114` nonzero loci):** **`1,069` `silent_copy_marked` (`96.0%`)** vs **`45` `unmarked_point_or_founder` (`4.0%`)**. By tick: `t=256` (`36/1`), `t=512` (`62/1`), `t=1,024` (`357/8`), `t=2,048` (`456/18`), `t=4,096` (`145/9`), `t=8,192` (`13/8`).
- **Age & generation-depth at first observed diagonal descendant (`n=1,019` origins):** median age `301.0` (`IQR 367.0`, range `0..415`), median depth `5.0` (`IQR 10.0`, range `0..64`); across all diagonal-carrying descendants, `-1` carriers (`n=3,580`) have median depth `14.0` (`IQR 27.0`, max `139.0`) vs `+1` carriers (`n=3,305`) median depth `12.0` (`IQR 23.0`, max `109.0`).

### 2.2 Longitudinal Alignment: When Benefit Begins vs Prevalence & Sign Shift

**Main 1,024-origin paired panel (`True - False`, bootstrap CI95 + exact sign test):**

| Tick | `n` | Survived (`T`/`F`) | `Δ surv` [CI95] (`p`) | `Δ births` [CI95] | `Δ net E` [CI95] | `Δ spoiled` [CI95] | Carrier worlds (agent prev) | Fix / Coex / Abs / Ext | `+1` frac | `diag_copies` | `lag7_act` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1024 | 1024 / 1024 | `0.0000` | `0.0` | `0.0` | `0.00000` | 1024 (0.960) | 3 / 1021 / 0 / 0 | 0.5004 | 0 | 0 |
| 256 | 1024 | 1024 / 1024 | `0.0000` | `+52.0` [`+46.7`,`+57.7`] | `+7,358.5` [`+6,681.2`,`+7,986.0`] | `+0.00561` [`+0.00366`,`+0.00749`] | 1024 (0.959) | 155 / 869 / 0 / 0 | 0.5250 | 4,429 | 190,038 |
| 512 | 1024 | 971 / 818 | `+0.1494` [`+0.1240`,`+0.1758`] (`5.69e-28`) | `+128.7` [`+112.5`,`+143.1`] | `+19,773.0` [`+17,705.1`,`+21,841.3`] | `+0.00739` [`+0.00533`,`+0.00954`] | 967 (0.965) | 622 / 345 / 4 / 53 | 0.4722 | 9,849 | 317,048 |
| 1024 | 1024 | 741 / 532 | `+0.2041` [`+0.1670`,`+0.2422`] (`2.35e-23`) | `+421.8` [`+372.6`,`+472.5`] | `+64,556.7` [`+57,233.9`,`+72,078.0`] | `+0.00577` [`+0.00349`,`+0.00794`] | 740 (0.962) | 467 / 273 / 1 / 283 | 0.4699 | 28,544 | 702,014 |
| 2048 | 1024 | 718 / 491 | `+0.2217` [`+0.1807`,`+0.2598`] (`1.66e-26`) | `+1,304.3` [`+1,147.3`,`+1,435.0`] | `+201,069.2` [`+179,105.1`,`+225,231.2`] | `-0.00080` [`-0.00280`,`+0.00120`] | 718 (0.963) | 470 / 248 / 0 / 306 | 0.4724 | 87,966 | 2,028,930 |
| 4096 | 1024 | 156 / 75 | `+0.0791` [`+0.0537`,`+0.1055`] (`4.19e-09`) | `+1,758.7` [`+1,552.7`,`+1,979.3`] | `+312,608.9` [`+277,195.6`,`+351,505.9`] | `-0.00354` [`-0.00551`,`-0.00157`] | 155 (0.974) | 137 / 18 / 1 / 868 | **0.2743** | 119,149 | 3,516,305 |

**Extended 128-origin paired panel (`0..8,192` ticks):**

| Tick | `n` | Survived (`T`/`F`) | `Δ surv` [CI95] (`p`) | `Δ births` [CI95] | `Δ net E` [CI95] | `Δ spoiled` [CI95] | Carrier worlds (prev) | Fix / Coex / Abs / Ext | `+1` frac |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 128 | 128 / 128 | `0.0000` | `0.0` | `0.0` | `0.00000` | 128 (0.961) | 0 / 128 / 0 / 0 | 0.5019 |
| 1024 | 128 | 101 / 52 | `+0.3828` [`+0.2656`,`+0.4922`] (`1.41e-08`) | `+566.7` [`+403.2`,`+716.9`] | `+88,043.9` [`+64,529.4`,`+109,330.2`] | `+0.00758` [`+0.00143`,`+0.01334`] | 101 (0.974) | 64 / 37 / 0 / 27 | 0.4560 |
| 2048 | 128 | 99 / 49 | `+0.3906` [`+0.2578`,`+0.5000`] (`8.58e-09`) | `+1,842.8` [`+1,388.2`,`+2,322.0`] | `+284,015.7` [`+211,832.5`,`+355,813.2`] | `+0.00260` [`-0.00267`,`+0.00738`] | 99 (0.973) | 67 / 32 / 0 / 29 | 0.4633 |
| 4096 | 128 | 22 / 7 | `+0.1172` [`+0.0469`,`+0.1953`] (`0.00408`) | `+2,585.4` [`+1,961.6`,`+3,180.8`] | `+457,023.1` [`+353,899.0`,`+558,677.9`] | `-0.00204` [`-0.00667`,`+0.00312`] | 22 (0.985) | 19 / 3 / 0 / 106 | **0.1373** |
| 8192 | 128 | 17 / 5 | `+0.0938` [`+0.0234`,`+0.1641`] (`0.0118`) | `+3,746.0` [`+2,630.7`,`+4,787.2`] | `+605,245.3` [`+447,182.3`,`+761,784.4`] | `-0.00203` [`-0.00733`,`+0.00283`] | 17 (0.983) | 13 / 4 / 0 / 111 | **0.1750** |

Sampled `True` descendant diagonal edge counts confirm the exact same shift: `t=0` (`457`/`442`, `50.8%`), `t=256` (`443`/`501`, `46.9%`), `t=512` (`665`/`678`, `49.5%`), `t=1,024` (`1,317`/`1,429`, `48.0%`), `t=2,048` (`1,284`/`1,343`, `48.9%`), `t=4,096` (`237`/`450`, `34.5%`), `t=8,192` (`16`/`55`, **`22.5%`**), while active circuit sizes grow from `{2}` (`t=0`) up to `1..5` rows (`t=4,096..8,192`, strictly `<= 6`).

### 2.3 Motif Taxonomy, Sign Stratification, Motor Structure, and Causal Ablation

In the `False` arm (`3,623` sampled descendants), `3,622` are `no_diag_feedforward` and `1` is `no_rows`. In the `True` arm (`5,137` sampled descendants):

| Motif Family | Total (`True`) | `surviving` | `ordinary` | `low_ranked` | `extinct` | Ablation `n` | `intact - ablated` net E [CI95] | `ab_surv` | `ab_spoil` | `intact - flipped` net E |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cascade_through_diag` | 2,584 | 145 | 206 | 130 | 2,103 | 457 | `+101,708.1` [`+85,733.8`,`+116,969.7`] | `+0.0394` | `-0.00671` | `+83,876.5` |
| `cascade_into_diag` | 551 | 14 | 39 | 32 | 466 | 61 | `+83,597.7` [`+41,912.0`,`+128,402.9`] | `+0.0820` | `+0.00176` | `+20,264.2` |
| `cascade_out_of_diag` | 550 | 21 | 39 | 31 | 459 | 68 | `+142,929.5` [`+95,217.8`,`+193,691.3`] | `-0.0147` | `-0.00862` | `+119,054.2` |
| `multi_diag_mixed` | 323 | 18 | 32 | 17 | 256 | 44 | `+74,306.6` [`+38,925.0`,`+114,632.2`] | `+0.0455` | `-0.00858` | `+4,315.7` |
| `multi_diag_same_sign_neg` | 278 | 15 | 40 | 5 | 218 | 36 | `+79,703.9` [`+50,979.0`,`+118,330.7`] | `0.0000` | `-0.01372` | `+42,422.6` |
| `alternating_1row_neg` | 222 | 16 | 32 | 8 | 166 | 29 | `+107,018.7` [`+64,879.8`,`+155,775.3`] | `-0.0690` | `-0.00952` | `+37,073.9` |
| `no_diag_feedforward` | 188 | 4 | 12 | 13 | 159 | 14 | `-16,967.4` [`-57,560.3`,`+24,282.1`] | `-0.0714` | `+0.00253` | `-132.4` |
| `dormant_diag_no_io` | 173 | 9 | 10 | 7 | 147 | 13 | `+30,975.3` [`+7,688.7`,`+57,805.2`] | `+0.0769` | `-0.00230` | `+9,743.8` |
| `damped_1row_pos` | 146 | 7 | 7 | 12 | 120 | 13 | `+42,858.8` [`+1,198.5`,`+86,695.4`] | `-0.0769` | `+0.00233` | **`-116,546.1`** |
| `multi_diag_same_sign_pos` | 118 | 3 | 6 | 4 | 105 | 5 | `-16,952.6` [`-95,274.0`,`+43,597.8`] | `0.0000` | `-0.00019` | **`-75,213.8`** |
| `no_rows` | 4 | 0 | 1 | 0 | 3 | — | — | — | — | — |

**Causal ablation impact by dominant sign profile (`n=740` forked worlds):**

| Dominant Sign | `n` | `intact - ablated` net E [CI95] | `ab_surv` | `intact - flipped` net E |
|---|---:|---:|---:|---:|
| `negative_only` | 234 | **`+127,906.6` [`+106,538.3`,`+149,238.5`]** | **`+0.1026`** | **`+104,827.2`** |
| `mixed` | 315 | `+93,937.1` [`+76,154.3`,`+112,366.9`] | `+0.0190` | `+43,834.2` |
| `positive_only` | 177 | `+66,765.9` [`+43,987.1`,`+91,784.6`] | `-0.0452` | `+58,320.8` |
| `none` (control) | 14 | `-11,336.4` [`-52,298.6`,`+23,496.5`] | `-0.0714` | `+2,082.9` |

**Sign by stratum (`True` sampled descendants):** `surviving` (`128` neg / `71` mixed / `49` pos / `4` none — `50.8%` `negative_only`), `ordinary` (`201`/`149`/`61`/`13` — `47.4%` `negative_only`), `low_ranked` (`49`/`115`/`82`/`13` — `18.9%` `negative_only`), `extinct` (`1,262`/`1,605`/`1,173`/`162` — `30.0%` `negative_only`).

**Motor weight structure:** Diagonal row `gather - rest` and `gather - mean(move)` medians are centered near `0` across all active motif families (e.g., `cascade_through_diag` `g-r` median `0.0`, IQR `[-4.0, 4.0]`; `alternating_1row_neg` `0.0`, `[-3.0, 3.0]`; `multi_diag_mixed` `-1.0`, `[-5.0, 4.0]`), showing bidirectional gather/rest polarity specialization rather than a single universal sign bias.

**Counterexamples retained:** `237/740` (`32.0%`) forked origins had non-positive ablation net-energy delta or lower intact survival (`162` `net_energy <= 0` only, `53` `survival < 0` only, `22` both) — e.g., `o=820004037` (`cascade_through_diag`, `mixed`, `ΔE=-500,653.0`), `o=820026235` (`damped_1row_pos`, `positive_only`, `ΔE=-71,103.0`, `flipped=-187,898.0`), `o=820043388` (`cascade_through_diag`, `mixed`, `ΔE=-50,962.0`, `Δsurv=-1`).

### 2.4 Symbolic Recurrence Extraction (`archive_investigator.py`)

Representative circuits across all 4 strata and motif families (`18` extracted; `lineage_audit` counts `exceptional=39, ordinary=78, low_ranked=39, extinct=868`, `protected_count=12`, `protected_sha256=e8eaa45054cde78d9050936466cf61e44ec5807dff171a69705829d44f488a90`):

- **`alternating_1row_neg` (`o=820459096, u=1054, t=1,024`, `ordinary`, `diag=[-1,0]`):** `h0(t) = clip(-E(t) - h0(t-1), -1023, 1023)` — **`exact_identity`**, closed form **`h(2k) = 9k - 16g`** (`delta_good=+7, delta_bad=-9`), wins rival comparison `alternating_parity` (`6/6` unseen exact, `0` counterexamples), zero clipping hit.
- **`cascade_through_diag` (`o=820393511, u=8051, t=4,096`, `surviving`, `diag=[-1,1,1]`):** row 0 recovers `clip(-E(t) - h(t-1))` (`exact_identity`, **`h(2k) = 9k - 16g`**, no clip).
- **`cascade_through_diag` (`o=820503492, u=7133, t=4,096`, `surviving`, `diag=[-1,-1,-1]`):** row 0 recovers `clip(-E(t) - h(t-1))` (`exact_identity`, **`h(2k) = 9k - 16g`**, no clip).
- **`multi_diag_same_sign_neg` (`o=820102919, u=293, t=256`, `surviving`, `diag=[-1,-1]`):** recovers `clip(E(t) - h(t-1))` (`exact_identity`, **`h(2k) = -9k + 16g`**, no clip).
- **`damped_1row_pos` (`o=820956533, u=1793, t=2,048`, `low_ranked`, `diag=[1,0,0]`):** recovers `clip(E(t) + h(t-1))` (`exact_identity`, **`clipping_stress_hit_bound=True`**, `factual_winners_differ=False` — saturates at `±1023`!).
- **Multi-row counterexample — `cascade_into_diag` (`o=820216936, u=949, t=1,024`, `low_ranked`, `diag=[0,-1]`):** exact circuit is `h0(t)=clip(E(t)); h1(t)=clip(E(t) - h1(t-1) - h0(t-1))` (an evolved 2-row energy-difference alternator!). Single-row OLS fit returns **`falsified_hypothesis`** (`36` train counterexamples, `8+` unseen counterexamples) because the hidden cascade row `h0(t-1)=E(t-1)` cannot be reduced to 1-row `(E(t), h1(t-1))`.
- **Dormant counterexample — `dormant_diag_no_io` (`o=820033298, u=257, t=256`, `extinct`, `diag=[-1,0]`):** `non_identifiable_1row` (disconnected oscillator `h0(t)=clip(-h0(t-1))`, collinear with `E(t)`).

---

## Step 4 — Functional Memory Investigation (`input_mode="native_energy"`)

### 4.1 Protocol & Methodological Correction

Isolated W32-equivalent single-agent toroidal (`32x32`) copies matching campaign ecology (`p_bad=0.55`, `uptake_base=8`, `movement_cost=1`, `carrying_base=80±15`, `growth_base=4±2`, `controller_cost=1`, `dwell_range=[16,32]`) ran `episodes=20`, `warmup_ticks=32`, `living_horizon=128` using exact Philox4x32-10 RNG, unchanged native `features[0..15]`, and native end-of-tick energy ONLY.

- **Critical audit catch (eliminated confound):** An initial draft used an alternating `±16` `older_history_replaced` perturbation, which injected `±480` artificial drift into `diag=-1` alternators and produced an inflated preliminary `"demonstrated"` verdict (`16/58`) even though `reset_hidden_state` was `-7.53 [-25.11, +10.49]` (`p=0.332`)! Replacing that adversarial perturbation with **unbiased mean-flattened `older_history_replaced`** (holding the last 2 ticks identical and preserving mean earlier energy), adding **`recent_2_only`** (replaying only the last 2 ticks from `h=0` to isolate `>2`-tick retention from `<=2`-tick feedback), and requiring **`reset_hidden_state`** to agree before classifying `beneficial_functional_memory` removed the artifact cleanly.

### 4.2 Controlled Disposable-State Counterfactuals (1-Tick)

| Arm (`True`, `n=58` / `False`, `n=20`) | `hid>0` (`T`/`F`) | Mean `hid` rate (`T`/`F`) | `act>0` (`T`/`F`) | Mean `act` rate (`T`/`F`) | `1-tick ΔE` (`T`) | `1-tick Δspoil_avoid` (`T`) |
|---|---:|---:|---:|---:|---:|---:|
| `lag7_substitution` | `44/58` / `0/20` | `0.759` / `0.000` | `17/58` / `0/20` | `0.074` / `0.000` | `+0.2647` | `-0.0162` |
| `lag3_substitution` | `44/58` / `1/20` | `0.759` / `0.050` | `17/58` / `0/20` | `0.064` / `0.000` | `+0.3336` | `-0.0085` |
| `hidden_state_reset` | `58/58` / `19/20` | `0.988` / `0.950` | `54/58` / `18/20` | `0.803` / `0.839` | `+2.2273` | `-0.1176` |
| `scrambled_earlier_history` | `44/58` / `1/20` | `0.746` / `0.046` | `40/58` / `0/20` | `0.390` / `0.000` | `+0.8781` | `-0.0227` |
| Shuffled-regime negative control (`True`) | — | — | `364` total action Δ | — | **`-0.2326`** | — |

### 4.3 Living Multi-Tick Counterfactual Continuation (`128` ticks, `intact - arm`)

| Counterfactual Arm | `True` (`n=58`) `Δ net E` [CI95] (`p`, pos/nontied) | `True` `Δ spoil_avoid` [CI95] | `True` `Δ surv` [CI95] | `False` (`n=20`) `Δ net E` [CI95] |
|---|---:|---:|---:|---:|
| `reset_hidden_state` (at fork) | `-7.53` [`-25.11`,`+10.49`] (`0.332`, `22/52`) | `+0.00493` [`-0.01044`,`+0.02065`] | `-0.0214` [`-0.0379`,`-0.0056`] | `+14.97` [`-4.40`,`+37.79`] (`7/15`) |
| `older_history_replaced` (mean-flat) | **`-17.96`** [`-31.38`,`-4.64`] (`0.00188`, `8/35`) | `-0.01412` [`-0.02496`,`-0.00343`] | `-0.0190` [`-0.0328`,`-0.0064`] | **`0.00`** (`0/0`) |
| `recent_2_only` (`<=2`-tick replay) | **`-16.11`** [`-28.99`,`-2.10`] (`0.00763`, `10/37`) | `-0.01066` [`-0.02355`,`+0.00221`] | `-0.0171` [`-0.0302`,`-0.0036`] | **`0.00`** (`0/0`) |
| `scrambled_history` (prefix permute) | `+50.28` [`+31.52`,`+70.29`] (`0.000294`, `31/39`) | `+0.03045` [`+0.01646`,`+0.04722`] | `+0.0093` [`-0.0117`,`+0.0295`] | **`0.00`** (`0/0`) |
| `persistent_zero_ablation` (`h=0` clamped) | **`+274.30`** [`+222.09`,`+325.49`] (`1.82e-09`, `49/55`) | `-0.07333` [`-0.11783`,`-0.03029`] | **`+0.2337`** [`+0.1521`,`+0.3248`] | **`+301.03`** [`+202.13`,`+397.34`] (`17/18`) |

### 4.4 Per-Organism Classifications, Strata & Counterexamples

- **`True` (`n=58`, `state_influences_behavior=58/58`):**
  - `beneficial_functional_memory`: `3` (CP95 `[0.0108, 0.1438]`) — `surviving: 2`, `low_ranked: 1`, `ordinary: 0`, `extinct: 0`.
  - `harmful_state_effect`: `7` (CP95 `[0.0499, 0.2330]`) — `surviving: 1`, `ordinary: 1`, `low_ranked: 3`, `extinct: 2`.
  - `neutral_state_effect`: `48` (CP95 `[0.7057, 0.9141]`) — `surviving: 10`, `ordinary: 12`, `low_ranked: 8`, `extinct: 18`.
  - `no_state_effect`: `0` (CP95 `[0.0000, 0.0616]`).
- **`False` controls (`n=20`, `state_influences_behavior=18/20`):** `0` `beneficial_functional_memory` (CP95 `[0.0000, 0.1684]`), `0` `harmful_state_effect`, `18` `neutral_state_effect`, `2` `no_state_effect`.
- **Notable beneficial candidate:** `o=820139243, u=7969, t=4,096` (`surviving`, `cascade_through_diag`, `diag=[-1,-1,-1]`): `rst=+47.8 [+12.1,+81.8]`, `old=+31.0`, `scr=+24.4`, `rc2=+39.5`, `p0=+150.2`. (By contrast, `o=820102919, u=15972` passed via survival/spoilage on `old`/`rc2` despite negative net-energy deltas `old=-28.6`, `rc2=-28.6`, `scr=-80.5`; `o=820198774, u=4925` had `rst=+120.6 [-29.1,+285.9]`, `old=+43.6`, `scr=+186.4`, `rc2=+43.6`.)
- **Notable counterexamples (`harmful_state_effect`):** `o=820215927, u=2873` (`extinct`, `alternating_1row_neg`, `diag=[-1]`, `rst=-242.3 [-390.8,-96.7]`, `old=-184.6`, `rc2=-184.6`), `o=820215927, u=2957` (`low_ranked`, `alternating_1row_neg`, `rst=-146.4 [-204.9,-79.7]`, `old=-100.5`, `rc2=-100.5`), `o=820233080, u=9113` (`surviving`, `cascade_through_diag`, `rst=-79.7 [-169.5,-18.1]`, `old=-85.9`, `rc2=-82.4`), `o=820139243, u=22256` (`ordinary`, `cascade_through_diag`, `rst=-79.2 [-128.2,-35.0]`, `old=-73.6`, `rc2=-63.0`).
- **Interpretation caveat:** Step 4 probes isolated single-agent W32-equivalent foraging (`20` episodes, `128` ticks), whereas Step 3's `n=740` causal ablation runs inside full multi-agent W32 CUDA. Both show strong ongoing closed-loop state dependence and `diag=-1` superiority, while >2-tick episodic retention benefit over `reset_hidden_state` remains **`unresolved`** cohort-wide.

---

## Verification

- `pytest -q -o addopts='' examples/research/duet/eimf/test_selfloop_history.py examples/research/duet/eimf/test_functional_memory.py`: **`7 passed in 1.81s`**.
- `privacy_guard.content_findings`: **`[]`** on all 5 owned files.
- Deterministic `scientific_sha256` verified byte-identical across repeated runs while `execution_metadata_sha256` varies with runtime timings.
