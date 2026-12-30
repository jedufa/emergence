# Emergence EIMF Three-Week Campaign — Final Scientific Report

29–30 December 2026 · Branch: `research/eimf-3week-20261229` (local verified; public bases `github/main` `c76f6a93c` + `github/research/eimf-retrospect` `03db892aa`)

## Executive Summary

Over Weeks 1–3 we integrated EIMF Retrospect with current `github/main`, verified the baseline 13-record evidence archive, engine defect boundaries, and live ERG state (read-only), and completed all planned CPU experiments, replays, Autopilot offline audits, and a data-driven multi-domain synthesis. **Zero GPU dispatch or backend substitution occurred.** We claim no general intelligence, sentience, lifetime learning milestone, or formal qualification.

## 1. What We Demonstrated (Strictly Conditional on Tested CPU Domains)

1. **The D2 four-row tracker advantage requires the coupled `(p, v)` update rule ([DECOMPOSITION.md](d2/DECOMPOSITION.md)).**
   - Across `207` eligible fresh disjoint donor-recipient pairs (`768` assigned, `6,624` matched trials/arm at 4,096 ticks; `--verify` replay check passed on pilot4):
     - Removing punishment preference updates (`freeze_p`) collapses presence from **`37.0%` to `0.2%`** (`+36.81 pp`, Bonferroni 95% CI `[+34.43, +39.18]`, `207–0–0` normal; `+43.31 pp` `[+41.04, +45.58]` held).
     - Removing punishment pause-expectation updates (`freeze_v`) collapses presence to **`12.0%`** (`+24.97 pp`, Bonferroni 95% CI `[+23.39, +26.55]`, `206–0–1` normal; `+29.92 pp` `[+28.32, +31.53]` held).
     - `intact − parent_copy` (`+8.24 pp` normal / `+8.64 pp` held) replicates Fresh1024 (`+8.60 pp` / `+9.07 pp`), with exact `parent_copy == parent_silent_sham` parity in Fresh768.
   - Stratifying by natural single-bit edit category shows `vs_freeze_v` (`~+25/+30 pp`) and `vs_freeze_p` (`~+37/+43 pp`) are invariant across all 5 categories, while the parent gap scales with precursor distance (`+4.57 pp` for `harm_dv1` vs `+12.68 pp` for `blank_edit`).
   - Detached 512-step encounter tapes (tape `0` across all `207` pairs; semantic edge counts marked `N/A` for non-tracker arms) localize failure to rapid starvation (`freeze_p`: `84.7` ticks, `+924.7` ΔE), excess harms (`freeze_v`/`always_flip`/`never_flip`: `28.6–30.2` vs `6.6`), and costly post-pause probing (`taster`: `42.8` harms, `+282.6` ΔE).
2. **Illegal action pattern `5` (`0b101`) explains silent-bit hiding and blocks 1-edit access to gather-both (`7`).**
   - All `282/282` fresh natural tracker genomes have exactly `16` `silent_free`, `0` `silent_block_only`, and `40` `behavior_altering` legal 1-bit neighbors; exposing silent `rose=1` bit `14` takes 2 legal edits (`4 → 0 → 1`, witness `A.aa`).
3. **Experiencing, remembering, using, mortality risk, and autonomous sampling are separable ([EXPERIENCE_SEEKING.md](../EXPERIENCE_SEEKING.md)).**
   - All 5 V2 modes pass anti-leakage (`[]`); V1 leaks `100%` (`215/215`).
   - All 3 constructed `diagnostic_only` positive controls pass Stage A/B with `0` memory-sham divergences and `0` controller-sham (silent-bit twin) divergences, zero pre-switch anticipation across all 4 second-switch forks; all 6 shortcuts fail.
   - Natural-cost forced exposure kills `43–46/64` pre-`sw2` (`P_nat = 0.281–0.297`); non-lethal equal-cost exposure restores `P_nl` to `0.984–1.000` (shortcuts `0.000–0.500`).
   - Real evolved D2 tracker children (`32` eligible pairs from `fresh.json`) pass **`32/32`** (`P_auto = 0.988`, `P_nl = 0.988`, `inf_acc = 0.895`) vs immediate natural parents **`29/32`** (`P_auto = 0.893`, `P_nl = 0.928`, `inf_acc = 0.865`).
4. **Testing the pattern-`7` barrier directly falsifies reachability-alone as the blocker for `taster` info-seeking ([MECHANISMS_INVENTORY.md](MECHANISMS_INVENTORY.md)).**
   - Source-controlled `ecology_followup.py` (`640` fresh `v2_unseen_irregular` origins across 5 regimes, zero target reward): `pattern7_1edit_access` raised pattern-`7` edits from `206/3,552` (`5.8%`) to `245/2,728` (`9.0%`), yet still yielded **`0/128` `taster`** (total **`0/640` `taster`, `0/640` `tracker`**; `17` exact `WSLS`, `140/640` ever adaptive).
   - `crowded_sparse_pause` (`pop=128`) raised survival to `83/128` (`63` adaptive); `fast_volatile_cost2` (`cost=2`) dropped survival to `15/128` (`10` adaptive).
5. **Real D4, eight-row, and Autopilot offline replays verified end-to-end.**
   - D4 expansion/pressure/feedback audits verified offline (`2,048` matched founders: `4/2,048` rotating vs `730/2,048` static, `-35.45 pp`); pilot founder `1130115396` replayed exactly on CPU (`1,817` ticks, `67,719` decisions, `ok=true`).
   - Eight-row replays verified live (`9300204`: `281` gains, `74` changed, `2` retained, `32,093` decisions; `9300249`: `0` clean / `164` unreliable gains).
   - Autopilot lifetime demo (`29eb93f9...`, verdict `INSUFFICIENT_EXPOSURE`) passed dual byte-for-byte audit (`lab.py` == `assist`), and offline `consult` supervisor audited `base0000-survey` (`32,495,912` decisions) and `base0000-mechanism` (`16` probes) with adviser disabled.

## 2. What We Ruled Out & What Remains Open

- **Ruled out:** generic pause-flipping (`always_flip`), pure WSLS (`never_flip`), mutation-dependent tracker advantage (`held` matches/exceeds `normal`), wider brains as the immediate blocker, high recurrence implying causal utility (`M2`: `381` origins, negative utility), and pattern-`5` mutation inaccessibility as the sole blocker of `taster` in unrewarded V2 irregular worlds.
- **Open:** probing-cost sensitivity of active info-seeking, long-horizon evolved native `<=6`-row confidence (`0/8,760` evolved in Wave 3) + blinded living replays of the 3 beneficial `cascade_through_diag` candidates, more independent eight-row origins (`n=11`), D4 intermediate-pressure transfer, and GPU vector4 parity (blocked on R1–R10 repairs and active ERG grants — live ERG read-only check showed `grants: []`, `native_grants: []`, `pause_reason: "review_requested"`).

## 3. Next Decision

See [`INGREDIENTS_LEDGER.md`](INGREDIENTS_LEDGER.md): **do NOT widen brains yet.** Test (a) reduced/non-lethal probing cost at equal pattern-`7` access, (b) blinded living replays of the 3 Wave 3 beneficial `cascade_through_diag` candidates, and (c) D4 intermediate-pressure transfer once R1–R10 and GPU grants are addressed.
