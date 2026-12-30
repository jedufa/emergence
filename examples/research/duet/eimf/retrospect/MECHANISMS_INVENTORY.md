# Multi-Domain Mechanisms Inventory (Week 3)

29–30 December 2026 · Machine-readable source: [`mechanisms_inventory_v1.json`](mechanisms_inventory_v1.json) (`schema`: `eimf.retrospect.discover-scale.v2`, `sha256`: `cbd555e92db799df826214defbedad394a2c78ff05eeb84d2e6c4c2fdb937402`).

**Data-driven synthesis.** All counts below are parsed directly from live sealed JSON receipts (never hardcoded over stale files). Candidates are ranked independently along **causal utility**, **mutation accessibility**, and **uncertainty (lowest SE first)**, with an unranked random audit sample and explicit false-positive controls.

## Supported vs Unsupported Domains

| Domain | Replay Status | Scope |
| --- | --- | --- |
| `d2_four_row` | `EXACT_REPLAY_SUPPORTED` | Pinned `sim.cpp`, 60-bit 4-row Mealy table |
| `d2_eight_row` | `EXACT_REPLAY_SUPPORTED` | Pinned `original0.cpp`, 68 reference languages (`9300204` + `9300249` replayed live) |
| `sixrow_selfloop` | `EXACT_REPLAY_SUPPORTED_NATIVE_ENERGY` | `sixrow_engine.hpp`, `<=6` rows, native integer `E_t` only |
| `w32_detached` | `EXACT_REPLAY_SUPPORTED_DETACHED` | `probe.cpp`, 6-row recurrent snapshot |
| `d4_cpu_ecology` | `EXACT_REPLAY_AND_EVIDENCE_SUPPORTED` | Expansion/pressure/feedback audits verified + exact CPU pilot replay (`1130115396`: `1,817` ticks, `67,719` decisions); full 4,096-world raw dumps not shipped in Git |
| `gpu_vector4_native` | `UNSUPPORTED` | No active ERG GPU grant (`grants: []`, `native_grants: []`); R4–R6 open; CPU never substituted for GPU |

## Catalogued Mechanisms (`M1`–`M9`)

| ID | Domain | Class | States | Independent Origins | Status |
| --- | --- | --- | ---: | ---: | --- |
| `M1_d2_four_row_tracker` | `d2_four_row` | evolved | 4 | `452` (`245 + 207`) | **CONFIRMED_IN_SCOPE** (`+8.60`/`+8.24 pp` vs parent; `+24.97 pp` vs `freeze_v`; `+36.81 pp` vs `freeze_p`) |
| `M2_d2_three_state_lost_rule` | `d2_four_row` | evolved (extinct) | 3 | `381` | **HIGH_RECURRENCE_NEGATIVE_UTILITY** (`5 vs 188 / 12,192` parent retentions) |
| `M3_d2_two_row_switch_parent` | `d2_four_row` | evolved | 2 | `381` | **INFERIOR_TO_TRACKER_CONFIRMED** (`-24.98 pp` normal / `-29.94 pp` held vs tracker) |
| `M4_d2_eight_row_refusal_update` | `d2_eight_row` | evolved (sparse) | 8 | `11` | **UNDERPOWERED_SELECTED_LEAD** (`9300204`: `281` gains, `74` changed, `2` retained; `9300249`: `0` clean / `164` unreliable) |
| `M5_w32_payment_in_sign_delayed` | `w32_detached` | detached probe | 2 | `107` | **DETACHED_ONLY_NO_LIVING_BENEFIT** (`388/27,264` delayed 14–16 offers) |
| `M6_sixrow_diag_neg_alternator` | `sixrow_selfloop` | evolved (Wave 3) | 1 | `1,024` | **SURVIVAL_CAUSAL_CONFIDENCE_ABSENT** (`156 vs 75`, `+96,188 E`, `0/8,760` confidence) |
| `M7_sixrow_cic_hysteresis_diag` | `sixrow_selfloop` | `diagnostic_only` | 6 | `0` | **REPRESENTABLE_NOT_EVOLVED** (`128/128` glitch & reversal; never evolved) |
| `M8_d4_moving_narrow_feedback` | `d4_cpu_ecology` | evolved (sparse) | 4 | `2,048` | **TRANSFER_NOT_DEMONSTRATED** (`4/2,048` moving survivors vs `730/2,048` static, `-35.45 pp`) |
| `M9_d2_taster_info_seeking` | `d2_four_row` | diagnostic + V2 test | 3 | `768` (`128 + 640`) | **PROBING_COST_DOMINATES_IN_D2** (`-18.04 pp` normal / `-19.67 pp` held vs tracker; `0/768` evolved even with 1-edit pattern-7 bridge) |

## Week 3 Independent 5-Regime Follow-Up (`ecology_followup.py`)

Sealed receipt: `ecology_followup.json` (`sha256`: `e3c372989aaeba24dc1793267d507bca2f50034ede2928e6e7866a07f37edb14`, `640` fresh disjoint `v2_unseen_irregular` origins, zero target reward):

| Regime | Surviving | Ever Adaptive | Terminal Adaptive | Exact WSLS | Pattern-7 Edits / Total | Tracker / Taster |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `baseline_slow` | `40/128` | `33` | `20` | `4` | `206 / 3,552` (`5.8%`) | `0 / 0` |
| `baseline_low_mut` (`1/16`) | `31/128` | `19` | `17` | `2` | `32 / 713` (`4.5%`) | `0 / 0` |
| `crowded_sparse_pause` (`pop=128`) | `83/128` | `63` | `46` | `8` | `895 / 16,219` (`5.5%`) | `0 / 0` |
| `fast_volatile_cost2` (`cost=2`) | `15/128` | `10` | `8` | `0` | `14 / 352` (`4.0%`) | `0 / 0` |
| `pattern7_1edit_access` | `33/128` | `25` | `16` | `3` | `245 / 2,728` (**`9.0%`**) | `0 / 0` |

## Autopilot Offline Deterministic Verification

- **Lifetime Investigator (`assist investigate lifetime --demo`):** pin `29eb93f9bae29cdeaedf0e9d9886db854021822b2aa2f07213713edcccb630c1`, verdict **`INSUFFICIENT_EXPOSURE`**. Both `lab.py investigate lifetime --audit` and `assist investigate lifetime --audit` matched byte-for-byte.
- **Consult supervisor (`consult run` / `status` / `audit`, adviser disabled):** `base0000-survey` (`32,495,912` agent decisions) and `base0000-mechanism` (`16` probes) audited cleanly offline (`All studies and claims verified.`).

## Audit Controls

- **Unranked random sample:** `M2_d2_three_state_lost_rule`, `M8_d4_moving_narrow_feedback`, `M5_w32_payment_in_sign_delayed`.
- **False-positive controls:** `M7` (`diagnostic_only`), `M2` (recurrence ≠ utility), `M4` (`1,723` gains collapse to `11` origins).
