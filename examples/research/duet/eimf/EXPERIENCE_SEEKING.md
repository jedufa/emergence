# Experience, Autonomous Information Seeking, and Functional Confidence (Week 2)

29–30 December 2026 · EIMF Week 2 · `examples/research/duet/eimf/experience_seeking.py` (`eimf.experience-seeking.v2`)

**Sealed receipt:** `<private-outputs>/week2/experience_seeking.json` (`sha256`: `481152410d74e6f991900ea1f1434b346a57859e4900be0d09f0355d2237e265`).

## Purpose

Separate **passive adaptation after informative exposure** from **autonomous acquisition of information**, strictly using native inputs, the legal 60-bit D2 controller family, and the de-leaked V2 randomized signed-marker schedule (`signed_schedule.py`). Every diagnostic controller is tagged `classification="diagnostic_only"` and `inside_evolving_population=False`. Zero target reward or engineered controller enters evolving populations.

## 1. V2 Schedule Anti-Leakage & Matched Aggregate Profitability

All 5 V2 modes (`irregular`, `blanks_no_reversal`, `reversals_no_blank`, `steady`, `unseen_irregular`) pass `audit_leakage` with zero leaked features across `age`, `uid`, `tick_parity`, `blank_parity`, `stock`, and `location`. The V1 regression fixture (`(3, 5, 2, 11)`) fails (`215/215` = `100.0%` non-blank toggle-on-blank accuracy; leaked `['blank_parity', 'prev_blank']`). Informative and uninformative episodes preserve matched ~50/50 aggregate profitability.

## 2. Stage A, B, and C — Diagnostic Positive Controls vs Shortcuts (`64` paired V2 episodes)

Every controller was tested with separate **memory-reset sham** (`memory_sham_reset_divergences`) and **controller-integrity silent-bit twin** (`controller_sham_divergences`), plus **both** natural-cost forced exposure (`P_nat`) and non-lethal matched-energy forced exposure (`P_nl`, clamped above death on `[0, sw2)` and reset to `energy=96` at `sw2` before autonomous evaluation).

| Controller | Role | Pass | Mem/Ctrl Sham Div | `P(elig)` | `P(adapt)` Auto | `P_nat` (pre-sw2 dead) | `P_nl` (non-lethal) |
| --- | --- | --- | --- | ---: | ---: | --- | ---: |
| `adaptive_wsls` | positive | **True** | `0 / 0` | `1.000` | `1.000` | `0.297` (`43/64`) | **`1.000`** |
| `adaptive_taster` | positive | **True** | `0 / 0` | `1.000` | `1.000` | `0.297` (`43/64`) | **`1.000`** |
| `adaptive_tracker` | positive | **True** | `0 / 0` | `1.000` | `0.984` | `0.281` (`43/64`) | **`0.984`** |
| `shortcut_always_a` | shortcut | False | `0 / 0` | `0.109` | `0.109` | `0.125` (`43/64`) | `0.500` |
| `shortcut_blank_counter` | shortcut | False | `0 / 0` | `0.219` | `0.109` | `0.031` (`43/64`) | `0.203` |
| `shortcut_const_gather` | shortcut | False | `0 / 0` | `0.094` | `0.000` | `0.000` (`46/64`) | `0.016` |
| `shortcut_const_rest` | shortcut | False | `0 / 0` | `0.000` | `0.000` | `0.000` (`43/64`) | `0.000` |
| `shortcut_fixed_timer` | shortcut | False | `0 / 0` | `0.188` | `0.000` | `0.000` (`43/64`) | `0.000` |
| `shortcut_prosperity_threshold` | shortcut | False | `0 / 0` | `0.141` | `0.000` | `0.000` (`43/64`) | `0.016` |

**Real evolved D2 pairs on V2 Stage B/C** (first `32` eligible donor-recipient pairs from sealed `fresh.json`, `sha256: 199230911e6de64b3a7c1a27b79ac33cd37d706513e47e764a8188bace610354`, `32` episodes/word):
- Evolved tracker children: **`32/32` passed** (`mean_inf_acc = 0.895`, `P_auto = 0.988`, `P_nl = 0.988`).
- Immediate natural parents: **`29/32` passed** (`mean_inf_acc = 0.865`, `P_auto = 0.893`, `P_nl = 0.928`).

**Key scientific finding (Stage C):** Natural-cost forced exposure kills **`43–46/64`** subjects before `sw2`, collapsing `P_nat` to `0.281–0.297`. Removing pre-probe mortality (`P_nl`) restores positive controls to **`0.984–1.000`** while shortcuts remain `0.000–0.500`. **Feedback exposure, mortality risk, and autonomous sampling are cleanly decoupled.**

## 3. Stage D — Native `<=6`-Row Functional Confidence (`native_energy` only, `32` panels/regime)

Reuses Wave 3 `examples/research/duet/eimf/native_confidence.py` verbatim (`externally_supplied_computation=False`):

| Baseline (`diagnostic_only`) | Rows | `rc` (good / spoiled / abstention) | Est. Glitch Resist | Reversal Latency | Pass |
| --- | ---: | --- | ---: | ---: | --- |
| `native_1row_diag_accumulator` | 1 | `0.500` (`1.000 / 0.000 / 0.000`) | `1.000` (const) | `None` | False |
| `native_1row_diag_alternator` | 1 | `0.750` (`1.000 / 0.500 / 0.000`) | `0.667` | `3.33` | False |
| `native_2row_energy_diff` | 2 | `1.000` (`1.000 / 1.000 / 0.000`) | `0.000` | `1.00` | False |
| `native_multi_row_hysteresis` | 6 | `1.000` (`1.000 / 1.000 / 0.000`) | **`1.000`** | **`3.00`** | **True** |

Consistent with Wave 3's exhaustive `8,760`-genome screen (`0/5,137` `self_connections=True`, `0/3,623` `False`), representability is demonstrated diagnostically while evolved native confidence remains **`not_demonstrated`**.

## 4. Stage E — Three-Regime Discovery Ladder & Pattern-7 Follow-Up

1. **Constructive feasibility:** Solved (`adaptive_wsls`, `adaptive_taster`, `adaptive_tracker`, and `native_multi_row_hysteresis` all pass).
2. **Detached neutral-walk accessibility:** `0` 1-edit neighbors and `0/64` 16-step walks reach `taster` or `tracker` from `always_a` or `wsls`.
3. **Natural V2 evolution (`128` origins, `1,024` ticks, `pop=64`, zero reward):** `31/128` surviving, `33/128` ever adaptive, `26/128` random terminal survivors passing Stage B, `2/128` exact `WSLS`, **`0/128` `taster`**, **`0/128` `tracker`**.
4. **Week 3 controlled reversible follow-up (`ecology_followup.py`, `pattern7_1edit_access`):** Relaxing the illegal pattern-`5` mutation barrier increased pattern-`7` carrying edits from `206/3,552` (`5.8%`) to `245/2,728` (**`9.0%`**), yet still produced **`0/128` `taster`** — falsifying mutational barrier alone as the sole cause and implicating **probing energy cost (`-1` blank, `-9` bad meal)** under unrewarded V2 irregular schedules.
