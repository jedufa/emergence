# P3 Confidence and Generalization Within Six Computational Rows (2026-12-29)

## Scope and Safety Boundary

This report documents the **diagnostic-only** P3 study implemented in `examples/research/duet/eimf/confidence_sixrow.py` (`SCHEMA = "eimf.confidence-sixrow.v1"`, canonical `scientific_sha256 = c7d8ef26e2fee79964e0a2418b3f62104f6050dd4382c42907415783929a87a7`, strictly excluding `execution_metadata` timings which carry a separate `execution_metadata_sha256`) and tested in `examples/research/duet/eimf/test_confidence_sixrow.py`.

Explicit classification and promotion gate (stamped on the study output, every circuit spec, and every regime/strategy summary):
- `classification = "diagnostic_only"`
- `status = "diagnostic"`
- `evolved_through_selection = false`
- `living_benefit_demonstrated = false`
- `promotion_gate = "Requires emergence via natural evolution and demonstrated benefit in living organisms"`
- `input_mode = "external_signed_evidence"` (`externally_supplied_computation = true`, `external_computation = "x = 127 * cue * obs_fb"` — externally supplied preprocessing NOT present in native W32 / `mem::Net` controller inputs).

Hard constraints satisfied across every circuit and regime:
- Strictly `1 <= rows <= 6` in the exact W32 lower-triangular diploid recurrence (`sixrow_accessibility.step_hidden`, `OFFSETS = (0, 10, 22, 36, 52, 70, 90)`, `STATE_CLIP = 1023`, `ALLELE_MIN/MAX = -3/+3`). Note topology split: `hysteresis` (`hyst6_35`) and `hyst6_35_t1` are strictly `j < i` (finite windows), whereas `fixed_counter`, `timer`, `hyst2_iir`, and `hyst6_anc_t2` use `j <= i` diagonal self-connections.
- Zero hidden layers, zero external lookup tables, and `execution_authority = False`.
- Every constructed circuit is strictly **diagnostic/analytical** (`diagnostic_reference_only = True`, `inside_evolving_population = False`). No confidence update formula is programmed into evolving organisms, and these results make **no claim** that natural evolution discovers these circuits or that they confer benefit in living organisms.
- All five regimes use decoupled `eimf.signed-marker-schedule.v2` schedules verified clean by `signed_schedule.audit_leakage`. Existing V1 files (`controller.hpp`, `d2.py`, `full_evolution_v2.cu`) remain untouched.

## Diagnostic Reference Families (`<= 6` Rows)

| Family | Rows | Nonzero Alleles | Recurrence (`step_hidden`) | Vote Readout / Threshold | Initial State |
| --- | ---: | ---: | --- | --- | --- |
| `last_outcome` | 1 | 2 | `h0' = clip(x)` | `sign(h0)`, `|vote| >= 1` | `[0]` |
| `fixed_counter` | 1 | 3 | `h0' = clip(h0 + x)` | `sign(h0)`, `|vote| >= 1` | `[0]` |
| `timer` | 1 | 2 | `h0' = clip(-h0)` (ignores `x`) | `sign(h0)`, `|vote| >= 1` | `[127]` (blind seed) |
| `hysteresis` (`hyst6_35`) | 6 | 14 | `r0=x; r1=r0; r2=r1; r3=r2; r4=x+r0+r1; r5=x+r0+r1+r2+r3` | `sign(r4) + sign(r5)`, `|vote| >= 2` | `[0,0,0,0,0,0]` |

Three secondary algebraic variants are separated under `algebraic_variants`:
- `hyst2_iir` (`rows = 2`, 5 nonzero alleles): `r0 = x`, `r1 = clip(x + r0 + r1)`, `|vote| >= 1` (exact 1-tick contradiction cancellation `x + r0 = 0`, even at `t = 1`).
- `hyst6_35_t1` (`rows = 6`, 14 nonzero alleles): identical 6-row dual-window circuit with permissive threshold `|vote| >= 1`.
- `hyst6_anc_t2` (`rows = 6`, 15 nonzero alleles): adds self-loop `l55 = +1` on `r5` for indefinite `r5` blank retention (while `r4` still drops the consensus vote to `|vote| = 1 < 2` after 3 blank ticks).

## Decoupled V2 Leakage Audits (`128` Panels × `120` Ticks per Regime)

| Regime | Schedule Mode | `n_samples` | `prev_blank->switched` `r` | `blank_parity->polarity` `r` | Audit Passed |
| --- | --- | ---: | ---: | ---: | --- |
| `imperfect_noisy` | `unseen_irregular` (`rel=0.78`, `blank=0.08`, dwell `18..36`) | 15,360 | `-0.0075` | `+0.0062` | `true` |
| `repeated_consistent` | `blanks_no_reversal` (`rel=1.00`, `blank=0.08`) | 15,360 | `0.0000` | `-0.0236` | `true` |
| `single_contradiction` | `blanks_no_reversal` (`blank=0.00`, glitches at `1,15,30,45,60,75,90,105`) | 15,360 | `0.0000` | `0.0000` | `true` |
| `sustained_contradiction` | `unseen_irregular` (`rel=0.95`, `blank=0.05`, dwell `22..34`) | 15,360 | `+0.0073` | `+0.0062` | `true` |
| `costly_information` | `unseen_irregular` (`rel=0.85`, `blank=0.05`, dwell `20..36`) | 15,360 | `-0.0058` | `+0.0017` | `true` |

## Primary Strategy × Regime Results (`128` Independent Held-Out Panels)

Primary binary uncertainty bounds use exact fixed-sample Clopper-Pearson intervals (`yield_bounds.interval`, `assigned = 128`); event-level pooled counts (`896` established glitches, `128` early `t = 1` glitches, `527–547` switches) are reported alongside as descriptive pooled statistics (`signed_schedule.clopper_pearson_ci`).

### (a) `imperfect_noisy` (`rel = 0.78`, `blank = 0.08`, dwell `18..36`)

| Family | Accuracy (mean ± sd) | Active Accuracy | Abstention | Panels `acc >= 0.80` | Reversal Sens (pooled, CP95) | Panel All Switches (CP95) | Latency (mean ticks) |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `last_outcome` | `0.694 ± 0.039` | `0.761` | `0.088` | `2/128` | `537/547` `[0.9666, 0.9912]` | `118/128` `[0.8610, 0.9619]` | `1.10` |
| `fixed_counter` | `0.564 ± 0.072` | `0.581` | `0.030` | `0/128` | `471/547` `[0.8292, 0.8889]` | `67/128` `[0.4334, 0.6124]` | `11.06` |
| `timer` | `0.499 ± 0.008` | `0.499` | `0.000` | `0/128` | `542/547` `[0.9788, 0.9970]` | `123/128` `[0.9112, 0.9872]` | `0.52` |
| `hysteresis` | `0.711 ± 0.062` | `0.874` | `0.187` | `13/128` | `529/547` `[0.9485, 0.9804]` | `110/128` `[0.7869, 0.9145]` | `3.30` |

Variants on `imperfect_noisy`: `hyst2_iir` `acc=0.669`, `act_acc=0.676`, `abs=0.010`, `lat=8.57`; `hyst6_35_t1` `acc=0.770`, `act_acc=0.855`, `abs=0.100`, `lat=2.84`; `hyst6_anc_t2` `acc=0.622`, `act_acc=0.881`, `abs=0.295`, `lat=6.92`.

### (b) `repeated_consistent` (`rel = 1.00`, `blank = 0.08`)

| Family | Accuracy (mean ± sd) | Active Accuracy | Abstention | Panels `acc >= 0.80` |
| --- | ---: | ---: | ---: | ---: |
| `last_outcome` | `0.911 ± 0.027` | `1.000` | `0.089` | `128/128` |
| `fixed_counter` | `0.991 ± 0.003` | `1.000` | `0.009` | `128/128` |
| `timer` | `0.500 ± 0.000` | `0.500` | `0.000` | `0/128` |
| `hysteresis` | `0.990 ± 0.004` | `1.000` | `0.010` | `128/128` |

### (c) `single_contradiction` (isolated 1-tick glitches at `1, 15, 30, 45, 60, 75, 90, 105`)

| Family | Accuracy | Active Accuracy | Abstention | Established Glitch Resistance (`t >= 2`) | Panel All Established (CP95) | Early Glitch (`t = 1`) | Panel All Early (CP95) |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| `last_outcome` | `0.925` | `0.933` | `0.008` | `0/896` | `0/128` `[0.0000, 0.0284]` | `0/128` | `0/128` `[0.0000, 0.0284]` |
| `fixed_counter` | `0.983` | `1.000` | `0.017` | `896/896` | `128/128` `[0.9716, 1.0000]` | `0/128` | `0/128` `[0.0000, 0.0284]` |
| `timer` | `0.500` | `0.500` | `0.000` | `445/896` | `0/128` `[0.0000, 0.0284]` | `61/128` | `61/128` `[0.3876, 0.5666]` |
| `hysteresis` | `0.983` | `1.000` | `0.017` | `896/896` | `128/128` `[0.9716, 1.0000]` | `0/128` | `0/128` `[0.0000, 0.0284]` |

Key diagnostic distinctions:
- **Early `t = 1` glitch:** Only `hyst2_iir` resists an immediate contradiction after a single observation (`128/128` early and `896/896` established, `acc = 0.992`), because `x + r0 = -127 + 127 = 0` leaves `r1 = +127` unchanged.
- **2-consecutive-glitch probe:** After 8 positive ticks followed by 2 consecutive `-127` glitches, `last_outcome` flips wrong (`-1`), `fixed_counter` and `hyst2_iir` hold `+1`, and `hysteresis` (`hyst6_35`) holds `+1` after glitch 1 and **abstains safely (`0`)** after glitch 2 (`r4` flips to `-127`, `r5` stays `+127`, so consensus `vote = 0`).

### (d) `sustained_contradiction` (`rel = 0.95`, `blank = 0.05`, dwell `22..34`)

| Family | Accuracy (mean ± sd) | Active Accuracy | Abstention | Panels `acc >= 0.80` | Reversal Sens (pooled, CP95) | Panel All Switches (CP95) | Latency (mean ticks) |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `last_outcome` | `0.867 ± 0.026` | `0.919` | `0.057` | `127/128` | `524/527` `[0.9835, 0.9988]` | `125/128` `[0.9330, 0.9951]` | `1.06` |
| `fixed_counter` | `0.655 ± 0.040` | `0.663` | `0.012` | `0/128` | `481/527` `[0.8853, 0.9354]` | `82/128` `[0.5511, 0.7235]` | `10.05` |
| `timer` | `0.500 ± 0.008` | `0.500` | `0.000` | `0/128` | `527/527` `[0.9930, 1.0000]` | `128/128` `[0.9716, 1.0000]` | `0.49` |
| `hysteresis` | `0.868 ± 0.026` | `0.930` | `0.067` | `125/128` | `515/527` `[0.9606, 0.9882]` | `116/128` `[0.8420, 0.9506]` | `3.11` |

`timer`'s apparent reversal sensitivity (`527/527`, `lat = 0.49`) is an artifact of blind period-2 alternation (accuracy remains `0.500`).

### (e) `costly_information` (`rel = 0.85`, `blank = 0.05`, `r_good = +2`, `r_bad = -2`, `c_sample = 0.4`)

Two explicit protocols separate sampling cost from saturation drag:
- **`always_sample`:** pays `c_sample` every tick to read `x` before deciding; abstains when `|vote| < vth`.
- **`confidence_gated`:** abstains and pays `c_sample` when `|vote| < vth`; when confident, skips `c_sample`, acts, and receives silent success (`x = 0`) or negative surprise (`x = -127 * pred`) on mismatch.

| Family | `always_sample` Net E (mean ± sd) | `always` Abs | `always` Active Acc | `always` Profitable | `gated` Net E (mean ± sd) | `gated` Sample Rate | `gated` Active Acc | `gated` Profitable (CP95) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `last_outcome` | `100.75 ± 15.48` | `0.055` | `0.828` | `128/128` | `52.98 ± 8.92` | `0.427` | `0.768` | `128/128` `[0.9716, 1.0000]` |
| `fixed_counter` | `6.06 ± 26.96` | `0.016` | `0.614` | `80/128` | `159.79 ± 15.94` | `0.176` | `0.924` | `128/128` `[0.9716, 1.0000]` |
| `timer` | `-47.59 ± 4.25` | `0.000` | `0.501` | `0/128` | `0.41 ± 4.25` | `0.000` | `0.501` | `44/128` `[0.2621, 0.4328]` |
| `hysteresis` | `126.27 ± 15.31` | `0.120` | `0.912` | `128/128` | `98.67 ± 14.54` | `0.399` | `0.908` | `128/128` `[0.9716, 1.0000]` |

**Sampling-cost sweep (`c_sample` -> `gated` / `always_sample` mean net energy):**

| `c_sample` | `last_outcome` | `fixed_counter` | `timer` | `hysteresis` |
| ---: | ---: | ---: | ---: | ---: |
| `0.0` | `73.48 / 148.75` | `168.22 / 54.06` | `0.41 / 0.41` | `117.83 / 174.27` |
| `0.2` | `63.23 / 124.75` | `164.01 / 30.06` | `0.41 / -23.59` | `108.25 / 150.27` |
| `0.4` | `52.98 / 100.75` | `159.79 / 6.06` | `0.41 / -47.59` | `98.67 / 126.27` |
| `0.8` | `32.48 / 52.75` | `151.37 / -41.94` | `0.41 / -95.59` | `79.51 / 78.27` |
| `1.2` | `11.98 / 4.75` | `142.94 / -89.94` | `0.41 / -143.59` | `60.35 / 30.27` |

**Silent-success desaturation finding:** Under `always_sample`, `hysteresis` decisively beats `fixed_counter` (`126.27` vs `6.06`) because constant sampling drives `fixed_counter` to `±1023`. Under `confidence_gated`, silent success feeds `x = 0`, halting `fixed_counter`'s ramp near `±127` so negative surprises flip it in `1–2` ticks; meanwhile `hysteresis`'s finite shift register drains after 3 silent ticks (`sample_rate = 0.399` vs `0.176`). Consequently `fixed_counter` leads under `gated` (`159.79` vs `98.67` for `hysteresis`), while `hysteresis` crosses over from `always_sample` to `gated` dominance near `c_sample = 0.78` (`79.51 > 78.27` at `0.8`).

## Exact Algebraic Conditions and Mutational Accessibility

1. **Lower-triangular autonomous period theorem (`verified`):** Every 2-row lower-triangular W32 recurrent matrix over `{-1, 0, +1}` has real diagonal eigenvalues in `{-1, 0, +1}`. Exhaustive check of all `27` matrices (`(l00, l10, l11) in {-1, 0, 1}^3`, initial state `[127, 0]`, `x = 0`) yields `14` period-1 and `13` period-2 orbits (`max_autonomous_period = 2`). Longer blind phase timers cannot arise autonomously inside lower-triangular W32 sign recurrence.
2. **Saturation lag vs finite-window reset:**

| Circuit | Peak `|state|` | Saturates at `1023` | Reversal Latency from Saturation | Linear Vote Levels | Blank Ticks to Abstention |
| --- | ---: | --- | ---: | ---: | --- |
| `last_outcome` | `127` | `false` | `1` | `3` | `1` |
| `fixed_counter` | `1023` | `true` | `9` | `3` | `null` (indefinite) |
| `hyst2_iir` | `1023` | `true` | `6` | `3` | `null` (indefinite) |
| `hysteresis` (`hyst6_35`, `vth=2`) | `635` | `false` | `3` | `5` | `3` |
| `hyst6_35_t1` (`vth=1`) | `635` | `false` | `3` | `5` | `5` |
| `hyst6_anc_t2` (`vth=2`) | `1023` | `true` | `5` | `5` | `3` |

3. **Mutational distances and single-edit neighborhoods (exact W32 diploid coordinates):**

| Circuit | Rows | Edits from Zero | L1 from `last_outcome` | Proposals (`4 * width`) | Neutral Exact | Preserves Hysteresis | Gains Glitch (Slower Rev) | Deleterious | Non-Deleterious Rate | Joint Exact-Sign Product `(1 / (2*expr))^k` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `last_outcome` | 1 | `2` | `0` | `40` | `32` | `0` | `2` | `6` | `0.850` | `3.09e-3` |
| `fixed_counter` | 1 | `3` | `1` | `40` | `34` | `0` | `0` | `6` | `0.850` | `1.71e-4` |
| `hyst2_iir` | 2 | `5` | `5` | `88` | `72` | `4` | `0` | `12` | `0.864` | `1.26e-8` |
| `hysteresis` (`hyst6_35`) | 6 | `14` | `14` | `360` | `288` | `28` | `0` | `44` | `0.878` | `1.10e-30` |

- `last_outcome -> fixed_counter` is a **single edit** (`l00: 0 -> +1`, appearing as the `2` diploid proposals in `gains_glitch_resistance_slower_reversal`).
- A neutral-dominant bridge `last_outcome -> hyst2_over_last_outcome` retains row 0 `(s0=+1, m0=+1)` and adds row 1 `(s1=+1, l10=+1, l11=+1, m1=+2)` in `5` edits (`+1` row), resisting even the early `t = 1` glitch.
- Representability is sharply separated from blind de novo discovery: `hysteresis` (`hyst6_35`) requires `14` coordinated alleles (`(1/138)^14 = 1.10e-30` simultaneous exact-sign benchmark), whereas `last_outcome` requires `2` (`3.09e-3`), `fixed_counter` requires `3` (`1.71e-4`), and minimal `hyst2_iir` requires `5` (`1.26e-8`). Once reached, all four circuits show `85.0%–87.8%` single-edit non-deleterious robustness across their diploid encodings.

## Status and Limitations

- **Classification / Status:** `classification = "diagnostic_only"`, `status = "diagnostic"`, `evolved_through_selection = false`, `living_benefit_demonstrated = false`.
- **Promotion gate:** `Requires emergence via natural evolution and demonstrated benefit in living organisms`.
- **Deterministic hash separation:** `scientific_sha256` (`c7d8ef26e2fee79964e0a2418b3f62104f6050dd4382c42907415783929a87a7`, aliased as `sha256`) covers only deterministic scientific outputs; `execution_metadata` (`elapsed_seconds`) is sealed separately under `execution_metadata_sha256`.
- **Explicit non-claims:** Detached scalar externally supplied signed-evidence evaluation (`x = 127 * cue * obs_fb`) does not establish native-input accessibility, embodied foraging benefit, natural evolutionary accessibility without intermediate selection, or discovery rate in live populations. Results apply strictly to the four named diagnostic families and three separated algebraic variants; no external state table or pre-programmed confidence formula enters any evolving population.
- **Reproducibility:** run `env -u PYTHONPATH <venv-python> -B -m pytest -q -o addopts='' examples/research/duet/eimf/test_confidence_sixrow.py`.
