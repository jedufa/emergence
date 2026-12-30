# Causal Decomposition of the Four-Row D2 Tracker (Week 1)

29 December 2026 · EIMF Retrospect · `examples/research/duet/eimf/retrospect/d2/decompose.{py,cpp}` (`eimf.retrospect.d2.decompose.v1`)

**Question:** Which individual computation gives the naturally evolved four-row D2 tracker its established living-family advantage (+8.60 pp normal / +9.07 pp held inheritance in Fresh1024)?

**Answer:** The advantage requires the **coupled `(p, v)` tracker mechanism**. Across **207 eligible independent donor-recipient pairs** (`768` assigned fresh disjoint pairs, `6,624` matched trials per arm at 4,096 ticks), removing the punishment preference update (`freeze_p`) drops family presence from **37.0% to 0.2%** (**+36.81 pp**, Bonferroni 95% CI `[+34.43, +39.18]`, `207–0–0`), and removing the punishment pause-expectation update (`freeze_v`) drops presence to **12.0%** (**+24.97 pp**, Bonferroni 95% CI `[+23.39, +26.55]`, `206–0–1`). Both primary contrasts clear the preregistered 2.0 pp threshold (`ABOVE_TARGET`) under both normal mutation and frozen-family (`held`) inheritance.

## 1. Exact Algebraic Structure & 282-Gain Edit Taxonomy

Sealed receipt: `<private-outputs>/week1/decompose_algebra.json` (`sha256`: `321d8e74633487a43c31c1fabfbfe8af07292f8516535f786f68d8b3c905bc85`).

- **Exact `(p, v)` round-trip:** `282 / 282` natural fresh tracker gains decode and re-encode byte-for-byte with `p` = preferred sign (`A`=0, `B`=1) and `v` = pause-reversal expectation (`steady`=0, `flip`=1).
- **Exact block-grammar equivalences across all `tracker:0..3`:**
  - `always_flip` == `always_flip_freeze_v` (fixed once-per-pause toggle + WSLS).
  - `never_flip` == `never_flip_freeze_v` (pure 2-state WSLS without pause flip).
  - `freeze_v` collapses to `never_flip` when `v0=0` (`tracker:0,1`) and to `always_flip` when `v0=1` (`tracker:2,3`).
- **Identical 1-bit neighbor profiles (`282 / 282` genomes):** `16` `silent_free`, `0` `silent_block_only`, `40` `behavior_altering`.
- **Why silent edits stay hidden for 1 step:** Flipping a refused symbol's action bit on a pure A/B row (`1`=`0b001` or `4`=`0b100`) yields illegal pattern `5` (`0b101`). Exposing unreachable `rose=1` bit `14` in `tracker:3` causes **`0`** divergences across all 1-bit neighbors, whereas **2 successive legal edits** (`bits [2, 0]`, pattern `4 → 0 → 1`) expose it (`witness = "A.aa"`).
- **Semantic classification of the 282 natural parent→child tracker gains:**
  - `harm → dp=0, dv=1`: **`131`** (`46.5%`) — parent lacked pause-expectation update on harm.
  - `harm → dp=1, dv=0`: **`38`** (`13.5%`) — parent lacked preference flip on harm.
  - `blank → dp=0, dv=1`: **`30`** (`10.6%`).
  - `refuse → dp=0, dv=1`: **`30`** (`10.6%`).
  - `gain → dp=0, dv=1`: **`27`** (`9.6%`).
  - `harm → dp=1, dv=1`: **`7`**; `blank → dp=1, dv=1`: **`6`**; `action`: **`6`**; `refuse → dp=1, dv=0`: **`3`**; `gain → dp=1, dv=0`: **`2`**; `blank → dp=1, dv=0`: **`1`**; `gain → dp=1, dv=1`: **`1`**.

Zero of the 282 natural parents directly match any simplified ablation rule (`always_flip`, `never_flip`, `freeze_v`, `freeze_p`, `no_harm_update`).

## 2. Pilot64 Calibration (Historical Discovery, Excluded from Confirmation)

Sealed receipt: `<private-outputs>/week1/decompose_pilot64.json` (`sha256`: `802626c671e0683185cfeb0fe54aa9927c3ce78ad389cc46094c4320a0af9643`). Donors `6000256..6000319`, recipients `6000000..6000063`, `22` gains, **`21` eligible pairs** (`672` paired trials/arm).

- `normal` inheritance: `intact` `221/672` (`32.9%`) vs `parent` `170/672` (`+7.59 pp`), `taster` `113/672` (`+16.07 pp`), `never_flip` `79/672` (`+21.13 pp`), `freeze_v` `72/672` (`+22.17 pp`), `always_flip` `63/672` (`+23.51 pp`), `freeze_p` `0/672` (`+32.89 pp`), `no_harm_update` `0/672` (`+32.89 pp`). Note `parent_silent_sham` (`171/672`) diverged by 1 trial from `parent_copy` (`170/672`) under normal mutations, confirming silent bits can be exposed by subsequent edits.
- `held` inheritance: `intact` `255/672` (`37.9%`) vs `parent` == `parent_silent_sham` `212/672` (**exact parity**; `+6.40 pp`), `taster` `150/672` (`+15.62 pp`), `never_flip` `84/672` (`+25.45 pp`), `freeze_v` `80/672` (`+26.04 pp`), `always_flip` `73/672` (`+27.08 pp`), `freeze_p` `0/672` (`+37.95 pp`), `no_harm_update` `0/672` (`+37.95 pp`).

## 3. Preregistered Fresh768 Confirmation (Disjoint Origins)

Sealed receipt: `<private-outputs>/week1/decompose_fresh768.json` (`sha256`: `d260c9e164e7fd116163d6f0607ccfed464080ce6feb9b9068d68190ab230658`).
Donors `19075024..19075791`, recipients `19074000..19074767` (disjoint from `6000000..6000511`, `7000000..7001023`, and `18074000..18076047`). `239` gains, `32` unavailable backgrounds, **`207` eligible pairs**, `16` fresh streams × `2` recipient ages = **`6,624` matched trials/arm**.

### Primary Contrasts (Bonferroni 95% Simultaneous CI, FWER = 0.05, MDE = 2.0 pp)

| Inheritance | Contrast | Intact / Arm (of 6,624) | Mean Δ | SE | Bonferroni 95% CI | Pair W–L–T | Decision |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| `normal` | `intact − freeze_p` | `2,449 / 11` | **`+36.81 pp`** | `1.06 pp` | `[+34.43, +39.18]` | `207–0–0` | **`ABOVE_TARGET`** |
| `normal` | `intact − freeze_v` | `2,449 / 795` | **`+24.97 pp`** | `0.71 pp` | `[+23.39, +26.55]` | `206–0–1` | **`ABOVE_TARGET`** |
| `held` | `intact − freeze_p` | `2,870 / 1` | **`+43.31 pp`** | `1.01 pp` | `[+41.04, +45.58]` | `207–0–0` | **`ABOVE_TARGET`** |
| `held` | `intact − freeze_v` | `2,870 / 888` | **`+29.92 pp`** | `0.72 pp` | `[+28.32, +31.53]` | `207–0–0` | **`ABOVE_TARGET`** |

### Complete 9-Arm Hierarchy at 4,096 Ticks (Pointwise 95% CI)

| Arm (`intact − arm`) | Normal Δ (`[95% CI]`, R/6624, W–L–T) | Held Δ (`[95% CI]`, R/6624, W–L–T) |
| --- | --- | --- |
| `parent_copy` | `+8.24 pp` `[+6.99, +9.49]`, `1,903`, `158–29–20` | `+8.64 pp` `[+7.28, +9.99]`, `2,298`, `154–25–28` |
| `parent_silent_sham` | `+8.24 pp` `[+6.99, +9.49]`, `1,903`, `158–29–20` | `+8.64 pp` `[+7.28, +9.99]`, `2,298`, `154–25–28` |
| `taster_control` | `+18.04 pp` `[+16.78, +19.31]`, `1,254`, `204–0–3` | `+19.67 pp` `[+18.41, +20.93]`, `1,567`, `206–0–1` |
| `never_flip` | `+24.97 pp` `[+23.54, +26.39]`, `795`, `206–0–1` | `+29.82 pp` `[+28.36, +31.27]`, `895`, `207–0–0` |
| `freeze_v` | `+24.97 pp` `[+23.59, +26.35]`, `795`, `206–0–1` | `+29.92 pp` `[+28.52, +31.33]`, `888`, `207–0–0` |
| `always_flip` | `+24.98 pp` `[+23.55, +26.42]`, `794`, `206–1–0` | `+29.94 pp` `[+28.51, +31.36]`, `887`, `207–0–0` |
| `no_harm_update` | `+36.76 pp` `[+34.69, +38.83]`, `14`, `207–0–0` | `+43.25 pp` `[+41.28, +45.23]`, `5`, `207–0–0` |
| `freeze_p` | `+36.81 pp` `[+34.73, +38.88]`, `11`, `207–0–0` | `+43.31 pp` `[+41.33, +45.30]`, `1`, `207–0–0` |

*Independent replication note:* `intact − parent_copy` (`+8.24 pp` normal, `+8.64 pp` held) closely replicates the prior Fresh1024 study (`+8.60 pp` normal, `+9.07 pp` held).

### Stratification by Natural Parent→Child Edit Category

| Category (`n` pairs) | Normal vs Parent / `freeze_v` / `freeze_p` | Held vs Parent / `freeze_v` / `freeze_p` |
| --- | --- | --- |
| `harm_dv1` (`104`) | `+4.57` / `+25.09` / `+36.93 pp` | `+4.09` / `+29.42` / `+42.85 pp` |
| `harm_dp1` (`13`) | `+9.86` / `+25.96` / `+38.22 pp` | `+7.93` / `+28.61` / `+42.55 pp` |
| `refuse_edit` (`25`) | `+11.25` / `+25.50` / `+37.00 pp` | `+11.25` / `+30.13` / `+44.37 pp` |
| `gain_edit` (`24`) | `+12.24` / `+24.35` / `+36.98 pp` | `+14.06` / `+30.73` / `+43.75 pp` |
| `blank_edit` (`35`) | `+12.68` / `+25.09` / `+35.98 pp` | `+15.18` / `+30.89` / `+43.48 pp` |

The invariance of `vs_freeze_v` (~`+25 pp` normal, ~`+30 pp` held) and `vs_freeze_p` (~`+37 pp` normal, ~`+43 pp` held) across every edit category proves the benefit resides in the **complete coupled `(p, v)` update rule**, while the parent gap depends on how close the parent already was (smallest for `harm_dv1` parents, largest for `blank_edit` parents).

## 4. Detached 512-Step Encounter-Tape Causal Chain

Traces cover tape index `0` across all `207` eligible independent pairs. Non-tracker arms (`parent_copy`, `parent_silent_sham`, `taster_control`) do not carry `(p, v)` semantic edges, so `ev`/`ep`/`eb` are recorded as `N/A` (`null` in JSON) rather than `0.0`.

| Arm | Mean Steps Alive | Gathers | Harms | Blanks | `ev` (`v` harm) | `ep` (`p` harm) | `eb` (`p` blank) | Diverged | `ΔE(intact − arm)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `intact_child` | `512.0` | `212.7` | `6.6` | `85.4` | `6.6` | `6.6` | `43.0` | `0/207` | `0.0` |
| `parent_copy` | `505.2` | `209.3` | `14.1` | `84.3` | `N/A` | `N/A` | `N/A` | `187/207` | `+140.1` |
| `parent_silent_sham` | `505.2` | `209.3` | `14.1` | `84.3` | `N/A` | `N/A` | `N/A` | `187/207` | `+140.1` |
| `taster_control` | `512.0` | `255.1` | `42.8` | `85.4` | `N/A` | `N/A` | `N/A` | `207/207` | `+282.6` |
| `never_flip` | `483.7` | `201.1` | `30.2` | `80.6` | `30.1` | `30.1` | `39.0` | `206/207` | `+430.0` |
| `always_flip` | `473.3` | `196.6` | `28.6` | `79.0` | `28.5` | `28.5` | `38.5` | `207/207` | `+426.2` |
| `freeze_v` | `467.2` | `194.1` | `29.3` | `77.9` | `0.0` | `29.2` | `33.8` | `206/207` | `+448.7` |
| `freeze_p` | `84.7` | `35.4` | `13.6` | `13.9` | `12.7` | `0.0` | `6.6` | `206/207` | `+924.7` |
| `no_harm_update` | `119.1` | `49.8` | `15.6` | `19.6` | `0.0` | `0.0` | `8.0` | `206/207` | `+891.9` |

Every ablated arm fails at an identifiable mechanism locus: `freeze_p`/`no_harm_update` starve rapidly (`85–119` ticks, `+892..+925` energy deficit); `never_flip`/`always_flip`/`freeze_v` suffer `4.3–4.6×` more harmful meals (`28.6–30.2` vs `6.6`, `+426..+449` deficit); `taster_control` stays alive (`512.0` ticks) but pays `6.5×` more harmful meals (`42.8` vs `6.6`, `+282.6` deficit) from probing after every pause.

## 5. Reproduction & Limitations

```sh
python3 -BS -m examples.research.duet.eimf retrospect decompose-algebra --fresh-receipt "$E/receipts/fresh.json"
python3 -BS -m examples.research.duet.eimf retrospect decompose --mode pilot --count 64 --reps 16 --jobs 8 --inheritance both
python3 -BS -m examples.research.duet.eimf retrospect decompose --mode fresh --count 768 --reps 16 --jobs 8 --inheritance both
python3 -BS -m unittest examples.research.duet.eimf.retrospect.d2.test_decompose
```

**Limitations:** All results are conditional on the standalone slow-change four-row D2 CPU ecology (`sim.cpp`) with conditional introduction after a natural gain. They do not measure spontaneous establishment probability from scratch, general lifetime learning, or GPU vector4 behavior.
