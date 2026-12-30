# Emergence Simulation Engine — Consolidated Independent Multi-Agent Defect Discovery Audit Report (2026-12-30)

- **Audited Internal Revision (HEAD):** `97b923bcf71c51f7d0d5f4ff5d3c23de432c6aa6` (`codex/report-only-run-retention-20261011`, committed `2026-12-29 20:21:20 +0100`)
- **Comparison Revision (for the 7 user-supplied claims only):** `fe51c95cc37908717d29297491d56cba49c10463` (parent of audited HEAD; read-only comparison)
- **Public Publication Base:** `github/main` (`c76f6a93c289eddd3efb2302fde87df9827e9253`) — note that line references, internal artifact paths, and commit hashes below correspond to the audited internal revision `97b923bcf71c51f7d0d5f4ff5d3c23de432c6aa6`, which contains files not present in the curated public source tree.
- **Audit Date:** `2026-12-30`
- **Scope & Integrity Statement:** Discovery and evidence-gathering campaign **only**. Zero production code, test files, specifications, qualification records, or live services were modified. External storage tiers and unrelated local incoming drafts were not accessed.
- **Important Disclaimer:** This campaign does **not** declare the Emergence simulation engine defect-free. See Section 7 for explicitly unreviewed execution paths, external visibility blind spots, probable defects, and open specification ambiguities.

### Campaign Totals at a Glance

| Metric | Count |
| --- | ---: |
| Blind Phase 1 discovery reports (`A01`–`A12`, unaltered in local archive) | 12 |
| Raw Phase 1 discovery entries (incl. independent convergences & minority findings) | 213 |
| Isolated claim-verification reports (`V01`–`V02`) / atomic sub-claims tested | 2 / 53 |
| Sub-claim verdicts: `Real Confirmed Bug` / `Partially True` / `Intentional` / `Refuted` / `Fixed in 97b923bcf` | 31 / 15 / 5 / 2 / 0 |
| Independent Phase 2 cross-validation verdicts (`XV01`–`XV04`) | 74 (`61 CONFIRMED`, `11 PARTIALLY_CONFIRMED`, `2 INTENTIONAL_DESIGN`, `0 REFUTED`) |
| Historical archaeology reports (`H01`, `H02`) | 2 (`10` CUDA/science clusters + `28` CPU/brain/checkpoint rows) |
| Consolidated register groups (`DEF-001`–`DEF-059`) | 59 (7 Critical, 29 High, 23 Medium/Low groups) |
| Preserved reproduction scripts & captured output files (local audit archive) | 185 |

## Table of Contents

1. [Executive Summary (Plain English)](#1-executive-summary-plain-english)
2. [Complete Verification of the 7 User-Supplied Bug Claims](#2-complete-verification-of-the-7-user-supplied-bug-claims)
3. [Consolidated Defect Register (`DEF-001`–`DEF-059`)](#3-consolidated-defect-register-def-001def-059)
4. [Independent Cross-Validation & Multi-Defect Interaction Matrix](#4-independent-cross-validation--multi-defect-interaction-matrix)
5. [CPU, CUDA & CPU/GPU Equivalence Assessment](#5-cpu-cuda--cpugpu-equivalence-assessment)
6. [Historical Scientific Impact Assessment](#6-historical-scientific-impact-assessment)
7. [Engine Component Coverage & Unresolved Uncertainties](#7-engine-component-coverage--unresolved-uncertainties)
8. [Prioritized Non-Implementing Correction Roadmap](#8-prioritized-non-implementing-correction-roadmap)
9. [Appendix: Campaign Methodology & Team Archive Summary](#9-appendix-campaign-methodology--team-archive-summary)

---

## 1. Executive Summary (Plain English)

### Bottom Line for the Owner

This audit found **real, reproducible, high-impact defects across the active Emergence engine** — including **six Critical defects** and **a wide set of High-severity bugs** — that have already left **direct mathematical fingerprints inside published September 2026 B1024 artifacts** and **earlier July–August 2026 WDL/EED campaigns**.

At the same time, the audit also **prevented unnecessary panic** on several fronts:
- **Workhorse V2** has severe bugs (a dead WDL hazard, 87.5% frozen genome at default mutation rate, and scratch-stored controls wiped during overflow recovery), **but** historical archaeology found **zero evidence that any scientific campaign in `docs/500_*` or September 2026 B1024 ran on Workhorse V2**. Those bugs threaten *future* Workhorse V2 science runs, not the September 2026 B1024 corpus.
- Several claims in the 7-item list turned out to be **overstated, narrowed, intentional design choices, or outright false positives** (details below).
- **Qualitative directional signals** in several historical studies (e.g., `action-polarity` returning `GATE-H` `INDETERMINATE`, `locus112` phenotypic midpoint contrast, `EED-B1` `0/72` mutation absence, `cpu-retain-6d` with WDL off) are **not automatically erased** — though **statistical replicate counts, resource-level labels, selection-pressure interpretations, and haplotype-1 tracked-genotype IDs must not be taken at face value until repaired, reanalyzed, or replayed**.

---

### The 6 Most Urgent Confirmed Problems

#### 1. Replicate Pseudo-Replication in Main CUDA V2 (`A05-003` — High, Critical historical impact)
In the September 2026 B1024 pipeline, varying only `seeds.intervention` (or clonal `seed_founder`) does not give independent GPU trajectories because `seed_intervention` is dropped before the GPU control row and `kScienceSeedFounder` is never read by the CUDA kernel. **Empirical proof inside `_artifacts/`:**
- `locus112-compatibility`: **288/288** `R0` vs `R1` pairs produced **bit-identical funnels** (effective `N = 512`, not `1,024`).
- `locus112-causal-background`: **30/30** reported counts are exact multiples of **4** ($p = 8.7 \times 10^{-19}$); only **160 unique world tuples** exist across 1,024 worlds.
- `RI atlas`: **24/24** `E0–E3` sums are exact multiples of **7** and **6/6** `E4` sums are exact multiples of **4** ($p = 1.3 \times 10^{-24}$).
- `locus112-mate-compat v1`: **16/16** founder-pair birth counts are exact multiples of **6** ($p = 3.5 \times 10^{-13}$).

#### 2. `selection.pressure: 0.0` Collapsed the Reproduction Energy Threshold from `100` to `1` (`A10-012` + `A08-003` — Critical)
Multiplying `reproduction.energy_threshold = 100` by `selection.pressure = 0.0` and clamping to `1` effectively turned off the energy gate and allowed parents at `energy = 1` to reproduce and survive the tick at `energy = -29`.
- **14 of 15** repo-local B1024 science requests set `selection.pressure = 0.0` (including one that labeled `0.0` `"no_pressure_control"`!).
- The **15th** (`trait-block`) swept `0.0..0.25` — meaning **all 8 levels** had `effective_threshold (1..25) < energy_cost (30)`!
- `pre_gate_analysis.json` shows **98.77%** of `action==0` candidates passed the energy gate (`1,219,006,668 / 1,234,128,192`), directly confounding its `"Energy/survival contribution: false"` conclusion.

#### 3. Corrupted Diploid Trait Hashing — 100% of Haplotype 1 Ignored (`A02-001` / `A04-001` / `A10-001` / `A11-002` — Critical)
Native genomes store 64 bytes of `int16` diploid trait alleles (2 haplotypes × 16 loci × 2 bytes), yet **both** the C++ compact reducer and Python `exact_natural_source_state.py` index them as 32 single unsigned bytes. Parity tests passed only because both languages share the exact same bug.
- **14/14** repo-local `source_state_bank` JSONs store buggy tracked-genotype hashes (`0%` match to true `<224b32h` IDs).
- Confirmed real hash collisions in **`focal-inheritance-v2`** (`3 -> 2`), **`locus112-compatibility`** (**`16 -> 8`** — every Haplotype-1 `unit1` edit collides with its pair, and all 8 colliding hashes appear in the certificate/capsule), and **`action-polarity`** (`retry2`).

#### 4. Fixed-Point `>> 16` Truncation Silently Turned `-20%` Resource Cuts into `-50%` or `-100%` (`A08-006` — High)
Both CUDA V2 and Workhorse V2 multiply integer resource growth by `q16` and right-shift by 16 (flooring toward zero). Any `resource_multiplier < 1.0` collapses unit growth `1 -> 0`!
- **All 15/15** repo-local B1024 science requests set `resource.multiplier = 0.8` with `growth_base = 2` — giving effective regrowth **`1` (-50%, not -20%)**! A checked-in example uses `growth_base = 1`, collapsing regrowth to **`0` (-100%)**.

#### 5. Report-Only Closeout Strips Measurements Before Deleting Raw Data (`A10-002` — Critical, plus `A12-005` — High)
- On the current `eiel science run` path (introduced `2026-10-11`, commit `fb00e803e`), `science_run_report.py:_summary()` strips `world_results`, `strategy_attribution_result.world_results`, and any list longer than 64 items right before irreversible deletion of the run root.
- Worse, `closeout_report_only_run_v1` hardcodes `terminal_status="completed"`, `unresolved_rx_bytes=0`, `live_reference_count=0`, and all deletion predicates to `True` **without reading `artifact_disposition_manifest.json`** — deleting even failed/held/`RX` mock roots!
- **Good news for older runs:** September 2026 B1024 reports predate `2026-10-11` and were not stripped by this code. **Action needed:** inspect any post-`2026-10-11` finalized runs stored outside repo-local `_artifacts/`.

#### 6. Workhorse V2 Compounding Critical Bugs + Checkpoint Bundle v2 `pickle.loads` (`A01-001`, `A01-002`, `A09-002`, `A09-003` — Critical)
- **Workhorse V2** (not yet used in historical scientific campaigns, but unsafe to launch):
  - `wdl_delayed_hazard` is mathematically dead (`active[site] / 8 == 0` always, while `kWdlCounter` still ticks up; `force_causal_fixture_v2` masks it).
  - At default `mutation_threshold = 8192`, reusing one `mutation_draw` word locks out **28 of 32 loci (87.5%)**, including expressed WDL locus `3` and EED locus `31`; changing the threshold by ±1 (`8191`/`8193`) suddenly unlocks all 32 loci (~8× drop on locus 0).
  - Custom science controls live in `scratch` memory and are permanently wiped back to defaults mid-run during sparse event-page overflow recovery (re-triggering the frozen-locus bug while receipts still report controls applied).
  - On multi-birth conflict ticks (`status=4`), `phase_graph_v2` drops a committed birth event that the other two backends emit (`A04-008`).
- **Checkpoint Bundle v2 (`A09-003` — Critical):** Embeds raw Python `pickle` inside `rng_snapshot_v2.json` and calls `pickle.loads` with no trust gate or restricted unpickler, contradicting its documented no-pickle contract (narrowed: Architecture B early-return bundles skip it).

#### Major Newly Discovered Historical Bug Outside the 7 Claims
- **`A01-011` + Pre-`v1.15` WDL-1 (`timer = delay` instead of `delay + active_duration`):** Truncated delayed-consequence active windows from **6 ticks to 2 ticks (3× shorter!)** across **30/30** enabled rows of `delayed_resource_waste_substrate_validation` (`active_cell_count / cue_cell_count = 0.5`, expected `1.5`), plus `WDL-COG-M1` (160 runs), `WDL-COG-M1R` (160 runs), `MEMORY-ROBUSTNESS-A` (336 runs), `memory_generalization_bridge` (80 runs), and `EIEL-DOC-000503` (80 runs). Commit `6b4f699c2c11` (`v1.15`, `2026-08-06`) fixed WDL-1 only and missed `_memory_family_state_step` in `patch_world.py`.

---

### Plain-English Verdict on All 7 User-Supplied Bug Claims

None of the confirmed defects in Claims 1–7 were fixed between `fe51c95cc` and `97b923bcf`. However, skeptical verification caught **important caveats, intentional design choices, and 2 false positives**:

| Claim | Overall Verdict | What Is Truly a Bug | What Is Overstated, Intentional, or Refuted |
| --- | --- | --- | --- |
| **1. Workhorse V2 PRNG bit-reuse (87.5% frozen)** | **Mostly Confirmed (Critical)** | Bit-reuse at `8192` freezing 28/32 loci (incl. active loci 3 & 31) and the ±1 discontinuity at `8191`/`8193` are real Critical bugs in Workhorse V2 (NOT main `full_evolution_v2.cu`). | `genome_a`-only `^0x80` mutation and stateless random-walk movement are **intentional design choices** in `workhorse/contract.py`. Mating pairs by compacted **biological-UID order**, not raw array ordinal (and is intentional). No evidence of historical science-campaign use. |
| **2. Corrupted diploid trait hashing (Haplotype 1 unread)** | **Confirmed (Critical)** | Both C++ `compact_reducer_state_v1.cpp` and Python `emergence_contracts/exact_natural_source_state.py` read 32 single bytes instead of 64 bytes (`int16[2,16]`). Verified on real compiled `.so` and confirmed causing collisions in `focal-v2` and `locus112-compat` (`16 -> 8`). | File is `emergence_contracts/exact_natural_source_state.py` (not `eiel_composition/exact_natural_source_state_v1.py`). There is **no dedicated heterozygote tracker** in `compact_reducer_state_v1.cpp`. Snapshot histograms *do* read `int16_le` correctly. |
| **3. Workhorse V2 scratch controls zeroed on restore/overflow** | **Confirmed w/ Caveat (Critical)** | Storing controls in scratch (`kWorldControlOffset`), `clear_derived_v2` wiping them to `[8192, 65536, 0]`, and **sparse event-page overflow recovery** permanently reverting them mid-run are all real Critical bugs (live GPU verified). | **Selected-world checkpoint continuation** (`continuation.py:728`) *does* re-apply controls once *after* `restore_derived`, so initial resume is not wiped — only bare `restore_derived` and mid-run overflow recovery are. No evidence of historical science-campaign use. |
| **4. Unconsumed seeds & pseudo-replication** | **Confirmed (Critical/High)** | `seed_intervention` is dropped, `kScienceSeedFounder` is unread on GPU, clonal shuffles are no-ops, and WDL dropout omits tick/agent producing static horizontal row blind spots across **5** layers. Empirically caused 2×/4×/6×/7× exact pseudo-replication in Sept 2026 B1024 studies. | ≥2-profile founder compositions *do* shuffle slot assignment via Python `seed_founder`. `kWorldUid` omission is compatible with paired-arm CRN. WDL dropout's static formula is documented in `wdl_native_manifest_v1.json` (even though it breaks spatial independence). |
| **5. Smoke-test fixtures, biases, & accounting in `full_evolution_v2.cu`** | **Mostly Confirmed (High/Critical)** | `health[0]=2`, `energy[2,3]=300`, `position[34]=256` (confirmed in 1,024/1,024 worlds!), top-row packing, `+100` bias (`+3200`), `apply_founders_to_state` dup-ID crash for `live < 256` (plus new CUDA `UInt16` `index_put` crash!), `features[11..14]` leakage, origin-vs-dest movement metric mismatch, and `+20` free energy/birth are all real. | East-only attack is an **intentional injective-write design**; NW birth placement inverts to S/E on toroidal edge wrap; Action 0 gives **0-net-energy-cost (not immortality)**; post-mortality birth deduction hits `<=0` only when `cost >= threshold` (triggered by `A10-012`!); atlas tracks living agents separately via `active_lifetime_metric_totals`; snapshot `lineage_depth=0/1` is an intentional binary founder marker. |
| **6. Report-only closeout strips `world_results`** | **Confirmed (Critical)** | `_summary()` strips `world_results`, `strategy_attribution_result.world_results`, and lists `>64` before permanent deletion on `eiel science run` (`2026-10-11`+). | Optional `strategy_attribution_result.classification_counts` survives in single-batch runs. September 2026 B1024 runs predate `2026-10-11`. |
| **7. CPU/GPU equivalence, recurrent brains, GridWorld, Checkpoint V2** | **Mixed (2 False Positives!)** | Confirmed: CPU `mate_required=True` skips ticks & hardcodes `0`/`0.0`; `hash_f32` distinguishes `-0.0f`/`+0.0f`; SplitMix64 prototype Gumbel omits `cell`; `_batched_actions_k` skips masks/identity gate/RNG; failed-birth refund missing & `enable_rest_charge` on wrong config (in runner, not `gridworld_pkg`); Checkpoint V2 skips `weights/*.bin` SHA-256, swallows several load errors, and omits spatial droughts. | **2 FALSE POSITIVES:** (1) `modular_recurrent_v1.cpp` `module_execution_order` is a per-slot rank (not unremapped — though *separate* function `prune_module` does reverse it!); (2) GridWorld **slot-handle vs `agent_id` confusion is already fixed** (though opt-in `runnercore32` flag still has it!). Also: `GRU K>1` skip, hard walls, and ascending-ID order are **intentional**; CPU oracle and CUDA *both* clamp-each-then-sum; `tw_rngv2_cuda.cu` has **0** memcheck errors on valid inputs. |

---

### Decision Framework for the Owner

1. **Must fix before any further science runs (P0):** See `engine_audit_20261229/09_correction_recommendations.md` — specifically `A10-002`/`A12-005` (before running another report-only `eiel science run`), `A02-001` (trait hashing), `A10-012`/`A08-003` (`selection.pressure` semantics), `A08-006` (Q16 truncation), `A05-003` (seed plumbing), `A01-003`/`live<256` CUDA crash, `A09-003` (`pickle.loads`), and all three Critical Workhorse V2 bugs (`A01-001`, `A01-002`, `A09-002`) before promoting Workhorse V2.
2. **Historical results requiring targeted reanalysis or replay (do NOT blindly discard everything):** See `engine_audit_20261229/07_historical_research_impact.md` for the exact per-campaign defensibility matrix (`trait-block`, `selection-window`, `pre-gate`, `locus112-*`, `RI atlas`, `focal-v2`, `action-polarity`, `WDL-COG-M1/M1R`, `MEMORY-ROBUSTNESS-A`, `EIEL-DOC-002445`).
3. **Unreviewed areas and open questions:** See `engine_audit_20261229/05_engine_component_coverage.md` and `engine_audit_20261229/08_unresolved_uncertainties.md` — notably post-`2026-10-11` finalized reports stored outside repo-local `_artifacts/`, runtime files on external storage tier, and several secondary CUDA/C++ kernels inspected statically only.
4. **No corrective work has been initiated.** Awaiting explicit owner authorization before touching any production code.

---

## 2. Complete Verification of the 7 User-Supplied Bug Claims

- **Reference Commit:** `fe51c95cc37908717d29297491d56cba49c10463` (read-only)
- **Pinned HEAD:** `97b923bcf71c51f7d0d5f4ff5d3c23de432c6aa6` (live checkout + reproductions)
- **Isolated Verification Reports:** `engine_audit_20261229/claim_verification/V01_claims_1_to_4.md` (17 sub-claims), `engine_audit_20261229/claim_verification/V02_claims_5_to_7.md` (36 sub-claims), plus live GPU follow-ups in `engine_audit_20261229/cross_validation/XV01_cuda_v2_and_workhorse.md`–`engine_audit_20261229/cross_validation/XV04_checkpoints_evolution_and_interactions.md`.

### Diff Check (`fe51c95cc..97b923bcf`)

**Zero** of the defects in Claims 1–7 were fixed between `fe51c95cc` and `97b923bcf`. Only three implicated files changed (unrelated additions causing line shifts only):
- `engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu` (`+1,241` lines; e.g., `kScienceSeedFounder`: `139 → 153`, `initial_site`: `1722 → 1901`)
- `engine/perf/cuda_full_evolution_v2/direct_sparse_runtime.py` (`+1,816` lines)
- `emergence_evidence/science_compact_world_atlas_v1.py` (`+141` lines; `_GENOME_ROW_STRUCT`: `815 → 818`)

All other implicated files are **byte-identical** between `fe51c95cc` and `97b923bcf`.

---

### Aggregate Verdict Summary (53 Atomic Sub-Claims)

| Verdict | V01 (Claims 1–4, 17) | V02 (Claims 5–7, 36) | Total (53) |
| --- | :---: | :---: | :---: |
| `Real Confirmed Bug` | 12 | 19 | **31** |
| `Real Bug — Fixed in HEAD 97b923bcf` | 0 | 0 | **0** |
| `Partially True / Overstated` | 3 | 12 | **15** |
| `Intentional Design Choice (Not a Bug)` | 2 | 3 | **5** |
| `Dead / Unreachable Code Path` | 0 | 0 | **0** |
| `False Positive / Refuted` | 0 | 2 | **2** |

---

### Claim-by-Claim Adjudication & Blind Discovery Convergence

#### Claim 1 — Workhorse V2 PRNG Bit-Reuse (87.5% Frozen Loci)
- **Blind Discovery Convergence:** Independently rediscovered by **8** blind agents (`A01-002`, `A03-006`, `A04-002`, `A05-001`, `A06-001`, `A10-003`, `A11-001`, `A12-003`).
- **Sub-claims:**
  - `1a` (`8192` locks 28/32 loci, incl. active expressed loci `3` [WDL] & `31` [EED]): **`Real Confirmed Bug` (`Critical`)** — workhorse V2 only (**not** main `full_evolution_v2.cu`). Exact enumeration + live GPU (`XV01`: `385` hits strictly on `[0, 8, 16, 24]`). Nuance: `workhorse/contract.py:135-140` explicitly codifies `draw&7==0; draw%32` for legacy hash preservation.
  - `1b` (`8191`/`8193` discontinuity + locus-0 ~8× drop + `<32` truncation): **`Real Confirmed Bug` (`Critical`)** — exact enumeration (`8.000×`/`7.969×`) + live GPU (`XV01`: `8191` & `8193` hit all `32/32` loci; `threshold=31` hits only `< 31`). Uncontracted in `workhorse/contract.py`.
  - `1c` (`genome_a`-only `^0x80` mutation): **`Intentional Design Choice (Not a Bug)`** (`workhorse/contract.py:135-140`).
  - `1d` (stateless random-walk movement): **`Intentional Design Choice (Not a Bug)`** (`workhorse/contract.py:130-139`).
  - `1e` (global survivor mating "by array ordinal"): **`Partially True / Overstated`** — intentional contract choice, and pairs by compacted **biological-UID order**, not raw array ordinal.
- **Historical Impact (`H01`):** **Zero evidence** of historical scientific-campaign use of Workhorse V2.

#### Claim 2 — Corrupted Diploid Trait Genotype Hashing (Haplotype 1 Unread)
- **Blind Discovery Convergence:** Independently rediscovered by **4** blind agents (`A02-001`, `A04-001`, `A10-001`, `A11-002`) + test tautology (`A11-012`).
- **Sub-claims:**
  - `2a` (C++ `tracked_genotype_state_digest` single-byte indexing): **`Real Confirmed Bug` (`Critical`)** — verified on real compiled `libeiel_native_compact_reducer_v1.so` (`V01`, `XV02`). Note `compact_reducer_state_v1.cpp:2158-2161` reads `int16_le` correctly for histograms!
  - `2b` (Python mirror with false `"32-byte trait region"` comment): **`Real Confirmed Bug` (`Critical`)** — path correction: `emergence_contracts/exact_natural_source_state.py:213-220` (not `eiel_composition/exact_natural_source_state_v1.py`).
  - `2c` (bytes 32..63 unread; `locus=0` hashes low bytes of H0[0]/H0[8] unsigned; `locus=1` hashes high bytes): **`Real Confirmed Bug` (`Critical`)** — verified (`g1(-1,10,h0[8]=0) == g2(255,-32000,0) == g4(-1,999,0)`, while `g3(-1,10,h0[8]=42)` splits!).
  - `2d` ("scrambles focal genotype attribution and heterozygote tracking"): **`Partially True / Overstated`** — focal attribution IS scrambled; there is **no dedicated heterozygote tracker** in `compact_reducer_state_v1.cpp`.
- **Historical Impact (`H01`):** **14/14** repo-local `source_state_bank` JSONs hold buggy hashes (`0%` match to true `<224b32h`), with real collisions in `focal-v2` (`3 -> 2`), `locus112-compat` (`16 -> 8`), and `action-polarity` (`retry2`).

#### Claim 3 — Science Controls Stored in Scratch Memory Zeroed on Restore / Overflow
- **Blind Discovery Convergence:** Independently rediscovered by **3** blind agents (`A04-007`, `A08-007`, `A09-002`).
- **Sub-claims:**
  - `3a` (controls stored in scratch `kWorldControlOffset[16..18]`): **`Real Confirmed Bug` (`Critical`)**.
  - `3b` (`restore_derived`/`clear_derived_v2` wipes controls to `[8192, 65536, 0]`): **`Real Confirmed Bug` (`Critical`)** — verified live on GTX 1660 Ti (`V01`, `A09`, `XV04`), also bypasses once-only guard `status == 3`.
  - `3c` (checkpoint continuation silently reverts controls): **`Partially True / Overstated`** — **selected-world continuation** (`continuation.py:728`) re-applies controls once *after* `restore_derived` (`:680`). Bare `restore_derived` callers (e.g., `science_demo.py:733`) do revert.
  - `3d` (sparse event-page overflow recovery reverts controls mid-run while receipts show pre-loop readback): **`Real Confirmed Bug` (`Critical`)** — verified dynamically (`XV04`: `controls_during_split_segment_advances = [8192, 65536, 0]`, re-triggering Claim 1's frozen-locus bug!).
- **Historical Impact (`H01`):** **Zero evidence** of historical scientific-campaign use of Workhorse V2.

#### Claim 4 — Unconsumed Seeds & Pseudo-Replication
- **Blind Discovery Convergence:** Independently rediscovered by **4** blind agents (`A01-014`, `A01-018`, `A05-002`, `A05-003`, `A07-011`, `A10-017`).
- **Sub-claims:**
  - `4a` (`EIEL_SCIENCE_REQUEST_V1` varies `seeds.intervention`, dropped before 6-seed native row): **`Real Confirmed Bug` (`Critical`)** — shipped `EIEL_SCIENCE_REQUEST_V1_template_w32.json` collapses 4 distinct `world_id`s to 1 native control row.
  - `4b` (`kScienceSeedFounder` `:153` unread by kernel): **`Real Confirmed Bug` (`High`)** — zero reads in `full_evolution_v2.cu` (note: used in Python founder shuffling for ≥2-profile compositions, `XV01`).
  - `4c` (clonal shuffles are no-ops + hardcoded placements -> identical trajectories): **`Real Confirmed Bug` (`Critical` for clonal `intervention`/`founder`-only replicates)** — GPU verified 0 differing state-body bytes (`A05-003`, `XV01`).
  - `4d` (WDL dropout omits `tick` & `agent_id`, horizontal bands): **`Real Confirmed Bug` (`High`)** — reproduced across all **5** layers (`patch_world.py`, `wdl_native_contract.cpp`, `cuda_architecture_b_persistent_wdl_v1.cuh`, `cxxbackbone10_resident_state_owner.cpp`, `tensor_world/c3_native.py`), `0` diffs across seeds `0..1,000,000` on `80x128` (`XV04`). Static formula is documented in `wdl_native_manifest_v1.json:80-86`.
- **Historical Impact (`H01`, `H02`):** **Catastrophic exact pseudo-replication proved** in `locus112-compatibility` (`288/288` identical `R0`/`R1`), `locus112-causal-background` (`30/30` counts divisible by 4, $p=8.7\times10^{-19}$), `RI atlas` (`24/24` divisible by 7, `6/6` by 4, $p=1.3\times10^{-24}$), `locus112-mate-compat v1` (`16/16` divisible by 6, $p=3.5\times10^{-13}$), and `MEMORY-ROBUSTNESS-A` (`48/336` runs at `dropout=0.35`).

#### Claim 5 — Smoke-Test Fixtures, Biases & Accounting in `full_evolution_v2.cu`
- **Blind Discovery Convergence:** Independently rediscovered by `A01-003`, `A01-005`, `A04-006`, `A06-004`, `A06-007`, `A07-018`, `A08-001..004`, `A10-004..008`, `A12-004`. **All GPU-only items re-verified live on sm_75 by `XV01`.**
- **Summary of 16 atomic sub-claims (`V02` + `XV01`):**
  - **9 `Real Confirmed Bug`:** `5.1` `health[0]=2`; `5.2` `energy[2,3]=300` & forced action `0`; `5.3` `position[34]=256` (recorded in 1,024/1,024 worlds!); `5.4` top-row packing; `5.6` `apply_founders_to_state` (`science_native_world_runtime_v1.py:599-799`) leaving pos/energy/health/trailing `ids[live:256]` untouched → live GPU dup-ID snapshot crash at tick 2 (**plus new `XV01` CUDA `UInt16` `index_put` `NotImplementedError` crash at `live < 256`!**); `5.7` `features[11..12]` N/E-only; `5.8` `features[13..14]` `ids&1`/`tick&1` leak; `5.12` origin-vs-dest movement metric mismatch (`5.59%` of moves, `+0.034%` net); `5.13` `+20` free energy/birth (`80 - 2*30`).
  - **7 `Partially True / Overstated`:** `5.5` `+3200` score math exact, overwritten on science worlds (extreme int8 saturation reaches `3840`); `5.9` East-only attack is documented intentional bijection; `5.10` min linear index pushes interior NW, toroidal edge wraps S/E; `5.11` Action 0 gives 0-net-energy-cost, **not immortality** (lifespan `384..511`, hazards); `5.14` post-mortality deduction hits `<=0` only when `cost >= threshold` (actively triggered by **`A10-012`!**); `5.15` atlas also tracks `active_lifetime_metric_totals` separately; `5.16` snapshot `lineage_depth=0/1` is treated as a binary founder flag by the atlas reducer.

#### Claim 6 — Report-Only Closeout Strips Measurement Payloads
- **Blind Discovery Convergence:** `A10-002` + compounded by `A12-005` (disposition-manifest bypass) & `A12-001` (`RX` drift).
- **Sub-claims:** `6.1` (`_summary()` strips `worlds`, `world_results`, `world_rows`, `events`, `records`, `artifacts`, `snapshots`, and lists `>64` before deletion) and `6.2` (arm-level measurements live exclusively in `world_results`): **BOTH `Real Confirmed Bug` (`Critical` per `XV02`).** Caveat: pooled `strategy_attribution_result.classification_counts` survives in single-batch runs.
- **Historical Impact (`H01`):** Zero repo-local pre-Oct-11 reports affected; post-`2026-10-11` `eiel science run` reports outside repo-local `_artifacts/` were exposed.

#### Claim 7 — CPU/GPU Equivalence, Recurrent Brains, GridWorld & Checkpoint V2
- **Summary of 18 atomic sub-claims (`V02`, `XV03`, `XV04`):**
  - **7a (CPU dipole / parity):** `7a.1` omits `"eed"` (not `"eed_execution"`) — `Real Confirmed Bug` (`Medium`); `7a.2` `mate_required=True` skips ticks & calls asexual birth — `Real Confirmed Bug` (`High`); `7a.3` hardcodes `0`/`0.0` (discards real computed values!) — `Real Confirmed Bug` (`High`; note `XV03` narrowed `mate_required=False` runs WDL internally); `7a.4` CUDA V2 GPU-vs-GPU — `Partially True / Overstated` (explicitly declared differential equivalence, no CPU oracle exists).
  - **7b (Recurrent / modular brains):** `7b.1` `hash_f32` `-0.0f != +0.0f` — `Real Confirmed Bug` (`Low/Medium`); `7b.2` `module_execution_order` not remapped — **`False Positive / Refuted`** in `canonicalize_checkpoint:404` (per-slot rank; separate `prune_module:744-763` *does* reverse it, `A11-011`!); `7b.3` sum-then-clamp vs clamp-each-then-sum — `Partially True / Overstated` (production CPU oracle & CUDA *both* clamp-each-then-sum; standalone `modular_recurrent_v1.cpp` differs); `7b.4` `GRU K>1` skip — **`Intentional Design Choice`**; `7b.5` Gumbel correlation — `Partially True / Overstated` (`splitmix64` prototype omits `cell`, exact PCG64 is per-cell); `7b.6` `_batched_actions_k` skips masks/ESCAP-4/identity gate — `Real Confirmed Bug` (`High`).
  - **7c (GridWorld):** `7c.1` hard walls — **`Intentional Design Choice`**; `7c.2` ascending-ID order — **`Intentional Design Choice`** (still creates lower-ID bias, `A01-010`); `7c.3` slot-handle vs `agent_id` — **`False Positive / Refuted`** (already fixed in `gridworld_pkg`; opt-in `runnercore32` flag still has it, `A08-016`!); `7c.4` failed-birth refund & `7c.5` `enable_rest_charge` on `EnvConfig` — **`Real Confirmed Bug`** (both live in `runner_*`/`tick_loop.py`, not `gridworld_pkg`).
  - **7d (Checkpoint V2):** `7d.1` skips `weights/agent_*.bin` SHA-256 — `Real Confirmed Bug` (`High`); `7d.2` swallows errors — `Partially True / Overstated` (weights/RNG/`events_hash.txt` swallowed; strict JSON payload hashes DO raise); `7d.3` omits spatial droughts — `Partially True / Overstated` (spatial droughts omitted; `repro_cooldown` & `_shock_cooldown_rem` *are* serialized).

---

## 3. Consolidated Defect Register (`DEF-001`–`DEF-059`)

### Tier 1 — Cross-Validated Critical Defects (`DEF-001` to `DEF-007`)

| DEF ID | Title & Short Description | Original Agent IDs (Independent Convergence) | Engine / Key Files & Lines | Classification | Final Severity | XV Verdict | Repro Script(s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **DEF-001** | **Workhorse V2 `wdl_delayed_hazard` mathematically dead** (`active[site] / 8 == 0` for `active <= 4`, yet `kWdlCounter` increments; masked by `force_causal_fixture_v2`) | `A01-001` *(single-agent!)* | Workhorse V2 — `full_evolution_workhorse_v2.cu:629-632,813-835,1740` | `Confirmed defect` | **Critical** | `CONFIRMED` (`XV01`) | `repros/A01/repro_workhorse_v2_gpu.py`, `repros/cross_validation/xv01_workhorse_gpu_repro.py` |
| **DEF-002** | **Workhorse V2 `mutation_draw` bit-reuse** freezes 28/32 loci (87.5%, incl. expressed loci 3 & 31) at default `8192`; ±1 discontinuity at `8191`/`8193`; `<32` truncates loci `>= threshold` | `A01-002`, `A03-006`, `A04-002`, `A05-001`, `A06-001`, `A10-003`, `A11-001`, `A12-003` *(8 agents + V01!)* | Workhorse V2 — `full_evolution_workhorse_v2.cu:51,100,1253-1267,1317-1340`; `workhorse/contract.py:135-140` | `Confirmed defect` *(default branch contract-locked)* | **Critical** | `CONFIRMED` (`XV01`) | `repros/A05/repro_workhorse_mutation_locus_bias.py`, `repros/claims/v01_claim1_workhorse_mutation_prng.py`, `repros/cross_validation/xv01_workhorse_gpu_repro.py` |
| **DEF-003** | **Workhorse V2 scratch-resident science controls wiped on restore / overflow recovery** (`kWorldControlOffset[16..18]` cleared by `clear_derived_v2`; sparse `K>1` overflow recovery permanently reverts controls mid-run & re-triggers `DEF-002`; selected-world initial resume *does* re-apply once at `continuation.py:728`) | `A09-002`, `A04-007`, `A08-007` *(+ V01 Claim 3)* | Workhorse V2 — `full_evolution_workhorse_v2.cu:96-101,1922-1931,2663-2864`; `workhorse/probe.py:374,880-895,942,1058-1067`; `workhorse/continuation.py:218-221,680,728,735` | `Confirmed defect` | **Critical** | `CONFIRMED` (`XV04`) | `repros/A09/`, `repros/cross_validation/xv04_workhorse_controls_gpu.py` |
| **DEF-004** | **Corrupted diploid trait genotype hashing — 100% of Haplotype 1 unread** (64-byte `int16[2,16]` region indexed as 32 unsigned bytes `224+locus`, `240+locus` in both C++ & Python; collides `-1` vs `255` and splits on unrelated locus `8`) | `A02-001`, `A04-001`, `A10-001`, `A11-002` *(4 agents + V01!)* | Compact Reducer + Python — `compact_reducer_state_v1.cpp:705-749`; `emergence_contracts/exact_natural_source_state.py:213-220` | `Confirmed defect` | **Critical** | `CONFIRMED` (`XV02`) | `repros/A02/repro_compact_reducer_trait_digest.cpp`, `repros/claims/v01_claim2_*`, `repros/cross_validation/xv02_cpp_probe.cpp`, `xv02_cpu_repro.py` |
| **DEF-005** | **CUDA V2 `selection.pressure: 0.0` collapses `reproduction.energy_threshold` (`100 -> 1`)**, permitting negative-energy reproduction (`1 - 30 = -29`) across 14/15 B1024 requests (15th sweeps `0.0..0.25`, all `<= 25 < 30`) | `A10-012` *(single-agent!)* + `A08-003` | CUDA V2 — `full_evolution_v2.cu:2261-2266,3198-3203` | `Confirmed defect` | **Critical** | `CONFIRMED` (`XV01`) | `repros/A10/repro_cuda_v2_gpu.py`, `repros/cross_validation/xv01_cuda_v2_gpu_repro.py`, `xv01_static_and_gf2_check.py` |
| **DEF-006** | **Report-only closeout `_summary()` strips `world_results`, `strategy_attribution_result.world_results`, and lists `>64` before irreversible deletion** (`eiel science run` route; pooled `classification_counts` survives single-batch runs) | `A10-002` *(+ V02 Claim 6)* | Science Report — `eiel_composition/science_run_report.py:78-87,99-106,221-224`; `science_instrument_cli.py:344-358` | `Confirmed defect` | **Critical** | `CONFIRMED` (`XV02`) | `repros/A10/repro_cpu_and_contracts.py`, `repros/claims/v02_claim6_repro.py` |
| **DEF-007** | **Checkpoint Bundle v2 embeds raw Python `pickle` inside `rng_snapshot_v2.json` and calls `pickle.loads` with no trust gate** (bypasses `_reject_pickle_artifacts`; narrowed: skipped on Arch-B early return `:6549`) | `A09-003` *(single-agent!)* | Checkpoint V2 — `engine/simulation/checkpoint_bundle_v2.py:4909-4910,6549,7641-7648,11085-11095,11547-11555` | `Confirmed defect` | **Critical** | `CONFIRMED` (`XV04`) | `repros/A09/`, `repros/cross_validation/xv04_checkpoint_bundle_v2.py` |

*(Note: `DEF-001`–`DEF-007` total **7 Critical defects**: 3 in Workhorse V2, 1 in Compact Reducer/Python, 1 in CUDA V2, 1 in Report-Only Closeout, and 1 in Checkpoint Bundle v2. `DEF-008` below also reaches Critical severity when `initial_live_count < 256`.)*

---

### Tier 2 — Cross-Validated High-Severity Defects (`DEF-008` to `DEF-032`)

| DEF ID | Title & Short Description | Original Agent IDs | Engine / Key Files & Lines | Classification | Final Severity | XV Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| **DEF-008** | **`initialize_kernel` fixture anomalies persist past `apply_founders_to_state`** (`health[0]=2`, `energy[2,3]=300`, `position[34]=256`, top-row packing, `wdl_due[site%97==0]`, `+100` bias on unprojected runs); **for `live < 256`**: PyTorch CUDA `UInt16` `index_put` crash (`science_native_world_runtime_v1.py:796`) AND duplicate-ID snapshot crash (`ValueError: duplicate agent identity 18`) | `A01-003`, `A06-004`, `A10-006` *(+ V02 Claim 5 + new XV01 CUDA UInt16 crash!)* | CUDA V2 + `science_native_world_runtime_v1.py:599-799`; `full_evolution_v2.cu:1900-1940`; `cuda_v2_science_capture_v1.py:799-808` | `Confirmed defect` | **High** (**Critical** for `live < 256`) | `CONFIRMED` (`XV01`) |
| **DEF-009** | **Q16 `>> 16` truncation collapses unit resource growth to `0` for any `resource_multiplier < 1.0`** (cuts `growth_base=2, mult=0.8` from `2` to `1` — **-50% instead of -20%** across 15/15 B1024 requests; `growth_base=1 -> 0`) | `A08-006` *(single-agent!)* | CUDA V2 & Workhorse V2 — `full_evolution_v2.cu`, `full_evolution_workhorse_v2.cu` | `Confirmed defect` | **High** | `CONFIRMED` (`XV01`) |
| **DEF-010** | **CUDA V2 negative-energy reproduction when `energy_cost > effective_threshold`** (parents remain alive until next tick; actively hit at default `cost=30` via `DEF-005`) | `A08-003` *(+ V02 5.14)* | CUDA V2 — `full_evolution_v2.cu:971,2511,3198-3203` | `Confirmed defect` | **High** *(Critical w/ `DEF-005`)* | `CONFIRMED` (`XV01`) |
| **DEF-011** | **Unconsumed seeds & pseudo-replication in CUDA V2 science mode** (`seed_intervention` silently dropped, `kScienceSeedFounder` unread on GPU, clonal shuffles are no-ops; `rng_tick_key_values` omits `world_uid`/`seed_initialization` on `advance_optimized_kernel`) | `A05-003`, `A01-018` *(+ V01 Claim 4)* | CUDA V2 + Compiler — `full_evolution_v2.cu:153,1831-1854,2346-2367`; `science_native_world_runtime_v1.py:704-708` | `Confirmed defect` | **High** *(empirical Critical N_eff impact in `H01`)* | `PARTIALLY_CONFIRMED` (`XV01` — `seed_founder` used in Python shuffle; `world_uid` consistent w/ CRN) |
| **DEF-012** | **WDL delayed-consequence observation dropout non-mixing linear sum across 5 runtime layers** (`32/32` uniform horizontal rows; identical masks across seeds `0..1,000,000`; `sum(ord)` anagram collision) | `A01-014`, `A05-002`, `A07-011` *(+ V01 4d)* | `patch_world.py:2107-2129`, `wdl_native_contract.cpp:255-268`, `cuda_architecture_b_persistent_wdl_v1.cuh:289-313`, `cxxbackbone10_resident_state_owner.cpp:15432-15443`, `tensor_world/c3_native.py:508-521` | `Confirmed defect` / `Scientific validity risk` | **High** | `CONFIRMED` (`XV04`) |
| **DEF-013** | **`pre_gate_projection` + non-native `gate_intervention_modes` mixes native `G0–G5` with intervened `G6–G9`**, leaks across slot reuse, and retains stale `last_*` fields (`impl_v4` retains `gi_last_action=2` after death; `impl_v3` clears it) | `A01-004`, `A03-002`, `A10-009`, `A12-008` | CUDA V2 (`impl_v4` HEAD) — `full_evolution_v2.cu`, `direct_sparse_runtime.py:1647-1735` | `Confirmed defect` | **High** | `CONFIRMED` (`XV02`) |
| **DEF-014** | **`closeout_report_only_run_v1` hardcodes `completed`, `unresolved_rx_bytes=0`, `live_reference_count=0`, and all `REQUIRED_PREDICATES=True`** without reading `artifact_disposition_manifest.json` (none of its 3 callers or `root_retirement.py` check either) | `A12-005` *(single-agent!)* | Lifecycle Closeout — `eiel_composition/report_only_closeout.py:188-195`; `science_run_report.py:211-225` | `Confirmed defect` | **High** | `CONFIRMED` (`XV02`) |
| **DEF-015** | **`artifact_lifecycle.py` leaves 9 newer compact-science outputs as `RX`** (3 `unknown` omitted from `bytes_by_zone`, 6 `checkpoints`) and routes 2 frontier files to `durable` | `A12-001` *(single-agent!)* | Lifecycle — `engine/campaigns/artifact_lifecycle.py` | `Confirmed defect` | **High** | `CONFIRMED` (`XV02`) |
| **DEF-016** | **`expand_packed_birth_provenance_v1` checks `if packed & 0xF0:` before splitting nibbles**, rejecting every valid packed birth with an odd-indexed locus mutation (`1, 3, ..., 127`) | `A09-001` *(single-agent!)* | Python Recovery — `eiel_composition/exact_natural_source_state_recovery_v1.py:146-153` | `Confirmed defect` | **High** | `CONFIRMED` (`XV02`) |
| **DEF-017** | **`compact_reducer_state_v1.cpp:2538` hardcodes `world_index=0` in hereditary sink** (drops births for worlds `1..N-1` on `_decode_hereditary_binary_record_v1` → atlas read path!), plus JSON parser gaps & empty-world init `st=9` | `A11-022` *(escalated from Medium by XV02!)* | Compact Reducer — `emergence_evidence/native/compact_reducer_state_v1.cpp:2538`; `science_compact_world_atlas_v1.py:585` | `Confirmed defect` | **High** *(world_index=0)* / Medium *(others)* | `CONFIRMED` (`XV02`) |
| **DEF-018** | **Parity/unit test tautologies masking `DEF-004`** (`test_eiel_exact_natural_source_state_v1.py` & `test_eiel_science_compact_world_atlas_v1.py` mirror broken trait-hash logic; zero hap-1/high-byte tests; Workhorse test literally asserts `"(mutation_draw & 7u) == 0u"`) | `A11-012`, `A05-011`, `A04-010`, `A09-012` | Tests — `tests/test_eiel_exact_natural_source_state_v1.py`, `tests/test_eiel_science_compact_world_atlas_v1.py`, `tests/test_eiel_cuda_full_evolution_v2_workhorse_indexed_checkpoint.py:325-326` | `Test coverage gap` | **High** | `CONFIRMED` (`XV02`, `XV03`) |
| **DEF-019** | **Checkpoint Bundle v2 `strict=True` integrity bypasses** (unhashed `weights/agent_*.bin`, omitted `control_plane_hash`/`metrics_state_hash` on non-Arch-B, skipped empty/unreadable `events_hash.txt`, unverified `wal_hash`, `unknown`/empty versions, `bool` ints, non-finite JSON) | `A09-004`, `A11-010` *(+ V02 7d.1)* | Checkpoint V2 — `checkpoint_bundle_v2.py:5074-5192,7477-7495` | `Confirmed defect` | **High** | `CONFIRMED` (`XV04`) |
| **DEF-020** | **Silent exception swallowing on checkpoint & RNG restore under `EIEL_STRICT_DETERMINISM=1`** (`_apply_bank_state` swallows own `_Hmem` SHA-256 mismatch, `_apply_rng_snapshot`, `TrackedTorchRNG._set_state_hex`, empty `schema_version`, malformed `pickle_hex`) | `A09-005`, `A05-005` *(+ V02 7d.2)* | Checkpoint V2 & RNG — `checkpoint_bundle_v2.py:6868-6871,10612-11095`; `rng_manager.py` | `Confirmed defect` | **High** | `CONFIRMED` (`XV04`) |
| **DEF-021** | **Checkpoint Bundle v2 omits all spatial drought maps and drought cooldown timers** (zero occurrences of `drought` in 11,769 lines; `repro_cooldown` and `_shock_cooldown_rem` *are* serialized) | `V02 7d.3` *(cross-referenced with `A09`)* | Checkpoint V2 — `checkpoint_bundle_v2.py`, `spatial_droughts.py:167-177` | `Confirmed defect` | **High** *(when droughts enabled)* | Verified `V02` |
| **DEF-022** | **CPU-native WDL+Jungle/EED adapter skips Patch ticks when `mate_required=True` (calls asexual birth), discards `wdl_jungle_context`/`blocker`, and hardcodes `wdl.lethal_exposure_total=0` & `wdl.damage_total=0.0`** (`mate_required=False` *does* run WDL internally, still dropping metrics) | `A04-004` *(+ V02 7a.1–7a.3)* | CPU Bindings — `production_engine_native_bindings.py:795-819,1112-1174,1344-1345,1385-1391` | `Confirmed defect` | **High** | `PARTIALLY_CONFIRMED` (`XV03`) |
| **DEF-023** | **`cxxbackbone10` omits `scar_gate` (`scar_repro_block`) in BOTH `execute_population_asexual_resident_birth_commit_cpu` and `viable_parent`**, permanently emitting `birth_fail_scar_gate = 0` | `A06-005` *(single-agent!)* | CPU Native — `cxxbackbone10_resident_state_owner.cpp:5488-5496,5694-5705,6335,6446-6451,7650` | `Confirmed defect` | **High** | `CONFIRMED` (`XV04`) |
| **DEF-024** | **`patch_world.py:_memory_family_state_step` sets `timer = delay` instead of `delay + active_duration`** (truncates active window from 6 ticks to 2 ticks; `done_mask` never fires; stuck `prior_cue`/`event_id`). *Pre-`v1.15` WDL-1 had the exact same bug until `6b4f699c2c11`!* | `A01-011` *(single-agent + H02 WDL-1 discovery!)* | Patch World — `engine/env/gridworld_pkg/patch_world.py:3271` | `Confirmed defect` | **High** | `CONFIRMED` (`XV03`) |
| **DEF-025** | **`_batched_actions_k` (default `policy_tick_stride=2`) drops `apply_perception_masks`, `identity_gate_enable`, ESCAP-4 routing, and switches RNG from `torch_rng("policy")` to `policy_np`** | `A07-001` *(+ V02 7b.6)* | Python Runner — `runner_config.py:302`, `runner_policy.py:1122,1239,1545,2229,2659` | `Confirmed defect` | **High** | `CONFIRMED` (`XV03`) |
| **DEF-026** | **`perception.py:apply_perception_masks` silently no-ops whenever Patch World local channels `!= 8`** (9-channel Patch+WDL leaves even `energy_norm`/`health_norm` unmasked) | `A07-002` *(single-agent!)* | Perception — `engine/agents/perception.py:632-638` | `Confirmed defect` | **High** | `CONFIRMED` (`XV03`) |
| **DEF-027** | **`runner_bank.py:_grow_mlp_bank` omits `self._gru_pack` when resizing initialized GRU banks** (`_Wih`/`_Hmem` grow `[4->16]`, `_gru_pack` stays `[4,175]`) | `A07-004` *(single-agent!)* | Runner Bank — `engine/simulation/runner_pkg/runner_bank.py:664-674` | `Confirmed defect` | **High** | `CONFIRMED` (`XV03`) |
| **DEF-028** | **`runner_ticks_recovery.py` & `tick_loop.py` & `cxxbackbone10.py` check `env_cfg.enable_rest_charge` instead of `sim_cfg.enable_rest_charge`** (silently disables rest charges; forced-on has `O(T^2)` accounting & formula mismatch vs `runner_rest.py`) | `A08-009`, `A01-013`, `A02-005` *(+ V02 7c.5)* | Runner — `runner_config.py:1026`, `runner_rest.py:26-38`, `runner_ticks_recovery.py:42`, `tick_loop.py:2935-2951` | `Confirmed defect` | **High** | `CONFIRMED` (`XV03`) |
| **DEF-029** | **GridWorld defects (4 High bugs):** (a) dead attacker (`health<=0`) strikes in `_combat_kernel` (`A01-009`/`A08-012`/`A11-004`); (b) `NaN` energy/health immortality & `injury_max=inf` (`A11-003`); (c) duplicate `agent_ids` ghost occupancy (`A11-005`); (d) unvalidated array lengths -> Numba `@njit` silent OOB read (`A11-006`) and Tier 3 `ValueError` partial grid desync (`A11-007`) | `A01-009`, `A08-012`, `A11-003..007` | GridWorld — `engine/env/gridworld_pkg/stepping.py`, `energy.py` | `Confirmed defect` | **High** | `CONFIRMED` (`XV03`) |
| **DEF-030** | **GridWorld `tier3_movement_cost_map` lacks `>= 0.0` lower clamp** (free energy `+1.0`/move when `base*(1-dest_mult) > move_cost`) & **unconditional `spawn_food()` injects phantom `FOOD` under `eed_ecology_frozen_enable=True`** | `A08-010`, `A08-014` | GridWorld — `stepping.py:847-858`, `food.py` | `Confirmed defect` | **High** | `CONFIRMED` (`XV03`) |
| **DEF-031** | **Cross-backend EED `phenotype_fixed` divergence** (CUDA Arch B reads raw `genome_resource_handling_axis` for `handling_capacity` while applying `phenotype_fixed` to `impact`; 3-way `symmetric_mix` parity disagreement: `slot%2`, `slot_index%2`, `index%2`) | `A08-008` *(single-agent!)* | CUDA Arch B / Python / Native EED — `flattened_wdl_controller_v2_kernels.cu:15334-15416`, `patch_world.py:358-375,846-855` | `Confirmed defect` | **High** | `CONFIRMED` (`XV03`, source verified) |
| **DEF-032** | **`runner_ticks_reproduction.py` missing refund on `env.add_agent` `ValueError`** (`A08-015`, `A01-012`, `A06-009`, `V02 7c.4`) + **`runnercore32_full_birth_inline_grid_scan_enable` slot-vs-UID tele-mating** (`A08-016`, Medium opt-in / High if enabled) | `A08-015`, `A08-016`, `A01-012`, `A06-009` | Runner — `runner_ticks_reproduction.py:960-972,2087-2285`; `tick_loop.py:4862-4867` | `Confirmed defect` | **High** (`A08-015`) / Medium opt-in (`A08-016`) | `CONFIRMED` (`XV03`) |
| **DEF-033** | **Native CPU/CUDA brain & RNG High defects:** `cxxbackbone1`/`cxxgen0` mask `h_next` before head (`A02-002`); `cxxbackbone8r` omits `/ density_denom` (`A02-003`); `modular_recurrent_cpu_oracle_c_api_v1.cpp` ASan heap-OOB & NULL SEGV (`A02-004`); `runner_ticks_chemistry.py` RNG double-consumption (`A02-006`); `mutate_descendant_parameter_v1` hardcodes `receipt[20]=1` on no-op (`A07-015`); `cuda_architecture_b_fixed_mlp.cu` PCG64 early return drops RNG state writeback + prototype `splitmix64` omits `cell` (`A07-017`) | `A02-002`, `A02-003`, `A02-004`, `A02-006`, `A07-015`, `A07-017` | Native C++/CUDA & Runner (see `XV03`) | `Confirmed defect` | **High** | `CONFIRMED` (`XV03`) |
| **DEF-034** | **Evolution High defects:** `diploid_linkage_v1` + `memory_dim` crashes `spawn.py` on `0 <-> 8` crossing (`A06-003`); `population_pkg/core.py` hangs indefinitely on 1-parent `corridor_cp0` & resets `next_id=1` on extinction (`A06-011`) | `A06-003`, `A06-011` | `spawn.py:143-166,831`; `population_pkg/core.py:785-807` | `Confirmed defect` | **High** | `CONFIRMED` (`XV04`) |
| **DEF-035** | **Directional, action, & lower-UID selection biases in `full_evolution_v2.cu`** (`features[11..12]` N/E-only, `features[13..14]` `ids&1`/`tick&1` leakage, `trait[0]` sign coupled to `ids&1`, NW birth-site bias inverting on toroidal wrap, pervasive lower-UID wins, Action 0 net-0 energy) | `A10-004`, `A10-005`, `A10-007` *(+ V02 5.7–5.11)* | CUDA V2 — `full_evolution_v2.cu:663-696,1065-1182,1936` | `Confirmed defect` / `Scientific validity risk` | **High** (validity) / **Medium** (`XV01` for `A10-004` alone) | `CONFIRMED` (`XV01`) |
| **DEF-036** | **`SlabPool::copy_tensor_chunks` async CUDA DMA exception-safety hazard & `int64_t` overflow** (probable defect) | `A02-019`, `A09-008` | `engine/native_runtime/native/acs_native_streamed_checkpoint_v1.cpp` | `Probable defect requiring further investigation` | **High** (`A02`) / Medium (`A09`) | Not dynamically reproduced |

---

### Tier 3 — Cross-Validated / Phase 1 Medium & Low Findings (Complete Index, Nothing Dropped)

| DEF Group | Original Agent IDs | Summary | Final Severity / Status |
| --- | --- | --- | --- |
| **DEF-037** | `A01-005`, `A04-006`, `A08-004`, `A10-008`, `A12-004` | CUDA V2 `kScienceMovementCostTotal` logs origin terrain while `apply_agent_effects` charges destination terrain (5.59% of moves mismatch ±3; net +0.034%); both charge blocked moves | **Medium** — `CONFIRMED` (`XV01`) |
| **DEF-038** | `A08-001` *(+ V02 5.13)* | CUDA V2 hardcodes `energy[child] = 80` vs default cost `30` (+20 free energy/birth; +2.72B created in `trait-block` alone) | **Medium** — `CONFIRMED` (`XV01`) |
| **DEF-039** | `A03-001` | Unchecked `focal_group` (`uint8`) OOB global `atomicAdd` into `world_science_population_eligible_counts` (raw ABI only; blocked by 3 Python guards) | **Medium** — `CONFIRMED` (`XV01`, downgraded from High) |
| **DEF-040** | `A03-003`, `A01-006`, `A11-009`, `A04-009` | Unvalidated `science_world_control` values bypassed by `_runtime_row` & raw ABI (`% 0u` UB, `-1` shift UB, `mutation.step=0` phantom count, `int16_t` energy wraparound); blocked on canonical validator | **Medium** (`High` raw ABI) — `PARTIALLY_CONFIRMED` (`XV01`) |
| **DEF-041** | `A01-008`, `A04-008`, `A03-007` | Workhorse V2: `construct_child` mutates before `atomicCAS` (`status=4`); `phase_graph_v2` drops rank-1 committed birth event on `status=4`; `restore_derived` accepts `kNextAgentId=1` & raw ABI wraps `UINT64_MAX` tick | **Medium** — `CONFIRMED` (`XV01`) |
| **DEF-042** | `A05-007`, `A11-013` | Linear pre-ARX key folding rank-deficient over GF(2): `rng_tick_key_values` rank `63/192` (50% unreachable), `rng_address_counter` rank `126/256` (75% unreachable); live GPU identical-init collision verified | **Medium** — `CONFIRMED` (`XV01`) |
| **DEF-043** | `A12-002` | Scheduler `resource_ids_conflict_v1` reports 0 conflicts across 8 disjoint GPU lanes (12.00 GiB on 6 GiB GPU); ERM `_evaluate_cuda_admission` *does* block observed peak — TOCTOU race remains; `variant_aliases.py` misses `b1024_candidate_gpuv2_shared` | **Medium** — `PARTIALLY_CONFIRMED` (`XV02`, downgraded from High) |
| **DEF-044** | `A01-007` | `CudaFullEvolutionDirectSparseOwnerV3.advance_and_drain_v3()` skips compact science tensors when `compact_science_capture=True` (zero active callers mix calls) | **Medium** — `PARTIALLY_CONFIRMED` (`XV02`, downgraded from High) |
| **DEF-045** | `A11-021`, `A10-010`, `A10-015`, `A12-006`, `A12-007` | Science pipeline issues: report `NaN`/symlink/read-before-check/heading-injection (`A11-021`), clamped no-op mutations counted as `MUTATION_ORIGIN` (`A10-010`), unconditional `genotype_identity_mode` compat shim (`A10-015`), `_trait0_polarity_v1` vs `midpoint_i16` at sum `-1` (`A12-006`), `resource_multiplier` alias silent overwrite (`A12-007`) | **Medium** — `CONFIRMED` / `PARTIALLY_CONFIRMED` (`XV02`) |
| **DEF-046** | `A03-009` | `tw_rngv2_cuda.cu`, `hapb_rngv2_cuda.cu`, `tensor_world_c5_rngv2_mutation.cu`: missing `TORCH_CHECK`/stream/`CUDAGuard`/launch checks (**0 memcheck errors on valid inputs**; test-only callers) | **Medium** — `PARTIALLY_CONFIRMED` (`XV03`, downgraded from High) |
| **DEF-047** | `A04-003`/`A07-013`, `A04-005`/`A11-014`, `A07-012`, `A11-011` | Recurrent brains: unclamped negative `gain` in standalone `stable_gru` (clamped in prod callers); `::expf`/`::tanhf` `libm` vs `libdevice` (33/128 near-tie flips); `REST` double-clip vs Python (C++/CUDA oracle agree); `prune_module` reverses `module_execution_order` | **Medium** — `CONFIRMED` / `PARTIALLY_CONFIRMED` (`XV03`) |
| **DEF-048** | `A06-006`/`A07-010`, `A11-008` | `genome_upgrade_v2` Q10 ladder gives `1/2049` (`+1024`) to `memory_dimension=64`; diploid `stage_child_v1`/`v2` write `0.0` on `NaN` sigma (Python collapses to `lower_bound`) | **Medium** — `CONFIRMED` (`XV04`, resolved from High/Medium) |
| **DEF-049** | `A01-010` | GridWorld sequential ascending-ID movement (intentional for order invariance, creates systematic lower-ID collision bias & mixed origin/dest cost) | **Medium** — `PARTIALLY_CONFIRMED` (`XV03`) |
| **DEF-050** | `A02-007..018`, `A02-020..023` | CPU native/Python Medium & Low defects: WDL `radius` signed overflow, `checkpoint_size_bytes` `size_t` wrap, `age=INT32_MAX` UB, sub-ULP damage dropped, `end_tick-start_tick` UB, `decode_unit_float64_bits` float32 cast, `canonicalize_checkpoint` `-0.0F`, `cxxcore2..7/15`/`cxxwave1h` dead-agent resurrection, `cxxbackbone1` UB & `-11` mod, `cxxcore20` `pre_alive`/phase, `cxxgen0` stale birth energy/health, `identity_drift` `alpha<=0`, `float32` `due_tick` | **Medium / Low** — Phase 1 verified (`A02`) |
| **DEF-051** | `A03-004..005`, `A03-008`, `A03-010..019` | Secondary CUDA defects: missing tensor-overlap checks, stale `kWdlDueCount`/`kJungleActiveCount` at init, Workhorse `B=0`/graph guard gaps, R13 unaligned `uint4*` (`cudaErrorMisalignedAddress`), R11 missing launch bounds, `c4_genome.py:49` MT19937 `words[397]` divergence at draw 623, `option_d_cuda.cu` unchecked `operation_count`, `c4_identity`/`c2_r12`, HAPB WDL monolith, `compact_summary_boundary_v1`/`reductions_v1`, `cxxgen0` leaks, `recomb72`/`hapb_v2_nx64`/`eed_resource_impact`, `workhorse/layout.py` drift | **Medium / Low** — Phase 1 verified (`A03`) |
| **DEF-052** | `A05-004`, `A05-006`, `A05-008..010` | RNG Medium/Low: `_wdl_seed()` `hash()` fallback (`XV04`: `PARTIALLY_CONFIRMED`, **Low**), unknown stream aliasing onto `policy`, empty continuation `seed_bindings={}` -> `0`, `mutation_py` 32-bit fold & stale `global_seed`, modulo range reduction | **Medium / Low** (`A05`, `XV04`) |
| **DEF-053** | `A06-007..010`, `A06-012..013`, `A06-015..022` | Evolution Medium/Low: 10/16 unread trait loci counted & `midpoint_i16` truncation & sex `<0` asymmetry, falsy-zero `or` fallbacks, stale `lro4_placement_fields`, asexual `find_adjacent_empty` ignoring `reserved_tiles`, `operators_c1.py` bool→float & shared `draws[1]`, broken `Genome` `default_factory`, min-UID lineage inheritance, sticky GRU at `memory_dim=0`, `mutation_weather` `count_multiplier=1.0`, `arch_b v3` float/double truncation & 8× floor, `patch_basin_round_robin`, immature `kReasonNoMate`, unilateral `g1` inheritance | **Medium / Low** — Phase 1 verified (`A06`) |
| **DEF-054** | `A07-003`, `A07-005..009`, `A07-014`, `A07-016`, `A07-018..019` | Brain Medium: `force_default_sensor_radius -> max_radius`, typo attrs `_gru_Wih`/`_gru_Whh`/`_gru_Hmem`, `_probe_action_probs` on `agent.policy`, `memory_dim=0` retaining 64 feedforward GRU units while waiving cost, `reproduction.py` midpoint tie & `0.002` floor & dead `view_radius`, `spawn.py` global PyTorch RNG, `modular_recurrent_v1.cpp` `-0.0F` / duplicate binding / unreachable `expression_scale`, `NaN` `clamp`/`argmax` divergence, `K>1` stochastic asymmetry | **Medium** — Phase 1 verified (`A07`) |
| **DEF-055** | `A08-002`, `A08-005`, `A08-011`, `A08-013`, `A08-017..019` | Ecology Medium: Action 0 zero-food survival (384+ ticks), combat-killed victim still foraging/emitting EED before dying, GridWorld origin-biome vs dest-patch/tier3 cost split, `spawn_food` ignoring `drought_spawn_mult_map` & `allow_gt1=False` bypass, fixed `resource_return` on partial harvest, post-batch upkeep clamping energy to 0 without dying, `runner_shock.py` +1 gen shock extension | **Medium** — Phase 1 verified (`A08`) |
| **DEF-056** | `A09-006..007`, `A09-009..011` | Persistence Medium/Low: non-atomic/no-`fsync` standard v2 & v1 saves, `acs_native_streamed_checkpoint_v1.py` `bfloat16` pinned-slab `TypeError` & stuck session, `tw_rngv2`/`hapb_rngv2`/`c5_rngv2` missing restorer validation, `workhorse_repack_binding_v2` double-count risk, legacy v1 checkpoint skipped empty SHA-256 & swallowing | **Medium / Low** — Phase 1 verified (`A09`) |
| **DEF-057** | `A10-011`, `A10-013..014`, `A10-016..017` | Validity Medium: bytewise Hamming carry/phase artifact (up to 0.8889), CPU `metrics_pkg` survivorship joins / `[:256]` truncation / `max(1, denom)`, inert Workhorse `eed_field`, `science_run_report._source_context` provenance blind spots | **Medium** — Phase 1 verified (`A10`) |
| **DEF-058** | `A11-015..020`, `A11-023..028` | Adversarial Medium/Low: `stable_gru` silent float32 overflow saturation, `modular_recurrent_v1` non-invariant digest / `+Inf -> 1.0F` / `changed_dimension` bits / inactive NaN, `twdmath.cuh:185` UBSan `float-cast-overflow`, `tw_rngv2/checkpoint.py` forged checkpoints, `exact_natural_source_state_v1.py` skipped hashes (`XV02`: **Low**), GridWorld `scar_max=0` / `best_h=1e30` / invalid action `99` / `set_multipliers(NaN)`, `tw_rngv2/address.py` dup-peer / `bool`, `q10` unclamped parent, `saturated_noop` `mutation_lineage=true` | **Medium / Low** — Phase 1 verified (`A11`) |
| **DEF-059** | `A12-009..013`, `A04-011..012`, `A01-015..017` | Cross-cutting Low/Medium: stale `reproduction_gate_intervention.py` docstring, `compact_checkpoint_frontier_bytes` omitting gzip/manifest bytes, `candidate_attribution` outside poison handler, `< 33` `group_labels` guard, `science_capture.bytes` omitting `population_structure`, WDL `cue_observation_value` omitting `abs_step`, `stable_gru` `inherit_and_mutate_parameters` rounding, `midpoint_i16` heterozygote bias, Workhorse `birth_tick = tick + 1` ambiguity | **Medium / Low** — Phase 1 verified (`A12`, `A04`, `A01`) |

---

### Items Reclassified as `INTENTIONAL_DESIGN` or `REFUTED` During Verification

| Original Claim / ID | Outcome | Evidence |
| --- | --- | --- |
| `A06-014` (`recombination_c2.py:900` `DET_GENOME_B2_BUDGET_EXCEEDED`) | **`INTENTIONAL_DESIGN` (`XV04`)** | `sustainable_growth_enabled=True` also intentionally fails closed; `test_escap2_structural_bootstrap_homology.py:327-358` asserts this exact `RuntimeError`. |
| `A06-002` (Workhorse V2 homolog A-only MSB flip, UID pairing, south-only spawn) | **`INTENTIONAL_DESIGN` (`XV01`, `V01` 1c–1e)** | All verbatim codified in `workhorse/contract.py:130-139` (though scientifically simplified). |
| Claim 7b.2 (`modular_recurrent_v1.cpp` `module_execution_order` not remapped on canonicalization) | **`REFUTED` (`V02`, `XV03`)** | Per-slot rank in `canonicalize_checkpoint:404`. Separate function `prune_module:744-763` *does* reverse it (`A11-011`, confirmed). |
| Claim 7c.3 (GridWorld slot-handle vs `agent_id` confusion) | **`REFUTED` (`V02`)** | Already refactored in `state.py`/`stepping.py` (passes `agent_id=8692 > 8192`). Opt-in `runnercore32` flag still has it (`A08-016`). |
| Claim 7b.4 (`GRU K>1` cache-hit hidden-state skip), 7c.1 (GridWorld hard walls), 7c.2 (GridWorld ascending-ID order) | **`INTENTIONAL_DESIGN` (`V02`, `XV03`)** | Explicitly documented abstractions / order-invariance mechanisms (though `A01-010` preserves the lower-ID collision bias risk). |

---

## 4. Independent Cross-Validation & Multi-Defect Interaction Matrix

### Aggregate Phase 2 Outcomes

| Validator | Rows Evaluated | `CONFIRMED` | `PARTIALLY_CONFIRMED` | `INTENTIONAL_DESIGN` | `DISPUTED` | `REFUTED` | `PROBABLE_NEEDS_MORE_WORK` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `XV01` (CUDA V2 & Workhorse V2) | 17 | 14 | 2 | 1 | 0 | 0 | 0 |
| `XV02` (Reducer, Science Pipeline & Closeout) | 16 | 12 | 4 | 0 | 0 | 0 | 0 |
| `XV03` (CPU/GPU, Brains, WDL & GridWorld) | 29 | 25 | 4 | 0 | 0 | 0 | 0 |
| `XV04` (Checkpoints, Evolution & Interactions) | 12 | 10 | 1 | 1 | 0 | 0 | 0 |
| **Total** | **74** | **61** | **11** | **2** | **0** | **0** | **0** |

*(Additional `REFUTED` verdicts occurred in Phase 1 Claim Verification `V02`: Claim 7b.2 and Claim 7c.3.)*

---

### Key Severity Resolutions, Narrowings, Escalations & Disagreements Resolved

#### Reclassified as `INTENTIONAL_DESIGN` (Overturning Phase 1 Defect Framing)
1. **`A06-014` (`recombination_c2.py:900` `DET_GENOME_B2_BUDGET_EXCEEDED`):** Phase 1 (`A06`) rated `High` confirmed defect. `XV04` proved `sustainable_growth_enabled=True` also intentionally fails closed and `test_escap2_structural_bootstrap_homology.py:327-358` asserts this exact `RuntimeError` → **`INTENTIONAL_DESIGN` (`Low` post-draw timing nuance only)**.
2. **`A06-002` (Workhorse V2 homolog A-only flip, UID pairing, south-only spawn):** Rated `High` scientific validity risk by `A06`. `XV01` verified all three are verbatim codified in `workhorse/contract.py:130-139` → **`INTENTIONAL_DESIGN` (`Low` simplification caveat)**.

#### Escalated Severities
1. **`A11-022` (`compact_reducer_state_v1.cpp:2538` hardcoded `world_index=0`):** Escalated **`Medium → High`** by `XV02` — production `_decode_hereditary_binary_record_v1` labels world 1's birth as `"world_id": "w0"`, and `science_compact_world_atlas_v1.py:585` drops births for worlds `1..N-1` on that read path.
2. **`A09-002` / `A04-007` / `A08-007` (Workhorse V2 scratch controls):** Resolved **`Critical`** (vs `Medium` in `A04`/`A08`) by `XV04` — mid-run `K>1` sparse overflow recovery permanently reverts controls while sealing stale pre-loop readback AND re-triggering `A01-002`.
3. **`A02-001` / `A04-001` / `A10-001` / `A11-002` (trait hashing):** Resolved **`Critical`** (vs `High` in `A02`) by `XV02` — all 7 `_spec/` examples and B1024 requests configure non-empty `tracked_trait_loci`.
4. **`A10-002` (`_summary()` stripping `world_results`):** Resolved **`Critical`** (vs `High` in `V02`) by `XV02` — active default `eiel science run` path destroys all per-world measurements, trajectories, and genotype outputs.

#### Downgraded / Narrowed Severities
1. **`A03-009` (`tw_rngv2_cuda.cu:39` memcheck):** Downgraded **`High → Medium`** by `XV03` — `compute-sanitizer --tool memcheck` reports **0 errors on valid matched-length inputs (`n=4096`)**. The 100+ `Invalid __global__ read` errors only occurred on intentionally mismatched `domain` length (`1` vs `4096`). Callers are test-only.
2. **`A03-001` (`focal_group` OOB global `atomicAdd`):** Downgraded **`High → Medium`** by `XV01` — real GPU corruption, but blocked on all canonical Python/provider routes by 3 checks (raw ABI only).
3. **`A12-002` (scheduler `resource_ids_conflict_v1`):** Downgraded **`High → Medium`** by `XV02` — ERM `_evaluate_cuda_admission` (`resource_manager.py:533-766`) *does* block observed `projected_peak > capacity` (`6.75 > 6.0` → `WAIT`); remaining gap is unheartbeated-lease TOCTOU race.
4. **`A01-007` (`advance_and_drain_v3()` skipping compact science):** Downgraded **`High → Medium`** by `XV02` — zero active production callers mix calls (`cuda_full_evolution_v2_provider.py:8154-8166` strictly branches).
5. **`A04-003` / `A07-013` (`stable_gru` unclamped negative `gain`):** Downgraded **`High → Medium`** by `XV03` — all production callers clamp `gain >= 0.0f` before invoking `stable_gru_forward_one`.
6. **`A07-012` (`action_residuals_exact_v1` `REST` double-clip):** Downgraded **`High → Medium`** by `XV03` — diverges from Python, **but** CPU oracle (`modular_recurrent_cpu_oracle_c_api_v1.cpp:1279-1284`) matches CUDA (correcting `A07-012`'s framing).
7. **`A01-005` cluster (origin vs dest movement cost):** Resolved **`Medium`** (vs `High` in `A01`) by `XV01` — `5.59%` of move agent-ticks mismatch ±3; net aggregate bias `+0.034%`.
8. **`A06-006` / `A07-010` (`memory_dimension=64` 1/2049 bucket):** Resolved **`Medium`** (vs `High` in `A07`) by `XV04` — gated opt-in `genome_upgrade_v2` route only.
9. **`A11-008` (`stage_child_v2` `NaN -> 0.0`):** Downgraded **`High → Medium`** by `XV04` (escalates to `High` if `NaN` reaches kernel; **new divergence**: Python `assemble_diploid_child` collapses `NaN` to `lower_bound` instead of `0.0`).
10. **`A05-004` (`_wdl_seed()` `hash()` fallback):** Downgraded **`Medium → Low`** by `XV04` — disclosed non-deterministic fallback unused by normal `GridWorld`.
11. **`A11-023` (`exact_natural_source_state_v1.py` skipped hashes):** Downgraded **`Medium → Low`** by `XV02` — sole caller authenticates via `load_and_authenticate_source_state_bank_v1`.
12. **`A09-003` (`pickle.loads`):** Severity stays **`Critical`**, scope narrowed by `XV04` — skipped by Architecture B early return (`checkpoint_bundle_v2.py:6549`).

#### Cleanly Resolved Cross-Agent Disagreements
- **`A11-011` vs `V02` Claim 7b.2 (`module_execution_order`):** **No contradiction!** `XV03` proved `canonicalize_checkpoint:404` preserves per-slot ranks (`V02` correct), while `prune_module:744-763` fails to shift and overwrites `module_execution_order[i] = i`, reversing remaining modules (`A11-011` correct).
- **`A01-010` vs `V02` Claim 7c.2 (GridWorld ascending-ID order):** `XV03` confirmed sorting (`stepping.py:541`) is intentional for input-order invariance (`V02` correct), while confirming it creates systematic lower-ID collision bias & asymmetric blocking (`A01-010` validity risk retained).
- **`A04-004` (`mate_required=False`):** `XV03` corrected phrasing: `execute_generation_patch_with_population_birth_commit_cpu` *does* run `apply_wdl_delayed_damage_exact()` internally, though projected metrics are still hardcoded to `0`/`0.0`.
- **Single-agent minority findings preserved & confirmed:** `A01-001` (`XV01` Critical), `A10-012` (`XV01` Critical), `A09-003` (`XV04` Critical), `A08-006` (`XV01` High), `A09-001` (`XV02` High), `A12-005` (`XV02` High), `A12-001` (`XV02` High), `A06-003` (`XV04` High), `A06-005` (`XV04` High), `A06-011` (`XV04` High), `A07-002` (`XV03` High), `A07-004` (`XV03` High), `A01-011` (`XV03` High), `A08-008` (`XV03` High), `A11-022` (`XV02` High).

---

### Multi-Defect Interaction Matrix (7 Compounding Failure Chains)

Synthesized from `XV04` Section 11, `XV01`, and `XV02`:

| Pipeline | Interacting Defects | Compounding / Masking Mechanism |
| --- | --- | --- |
| **1. Workhorse V2** | `DEF-002` (`8192` freeze) + `DEF-003` (scratch wipe on overflow) + `DEF-001` (dead WDL) + `DEF-041` (`phase_graph_v2` birth-event drop) | A controlled `K>1` run setting `mutation_threshold != 8192` unlocks all 32 loci — until a sparse event-page overflow triggers `clear_derived_v2`, silently reverting to `8192` (re-freezing 28/32 loci, incl. WDL/EED) while receipts report controls applied. Meanwhile `wdl_delayed_hazard` produces zero energy/health effect even with `kWdlCounter` rising (masked by `force_causal_fixture_v2`). |
| **2. Science Atlas & Closeout** | `DEF-004` (hap-1 unread) + `DEF-045`/`A10-015` (silent mode rewrite) + `DEF-018`/`A11-012` (test tautology) + `DEF-006`/`A10-002` (strip `world_results`) + `DEF-015`/`A12-001` (`RX` drift) + `DEF-014`/`A12-005` (manifest bypass) | `A10-015` silently routes `exact_genome_state_id_v1` into broken `DEF-004`; `A11-012` keeps tests green; `DEF-015` misclassifies new compact outputs as `RX`; `DEF-006` strips `world_results`; `DEF-014` ignores `RX`/holds/failed status and permanently deletes the raw artifacts needed to notice or recompute `DEF-004`. |
| **3. CUDA Native V2** | `DEF-005`/`A10-012` (`pressure=0 -> thr=1`) + `DEF-010`/`A08-003` (negative-energy birth) + `DEF-038`/`A08-001` (`+20` free energy) + `DEF-009`/`A08-006` (`Q16` `-50%`) + `DEF-008`/`A01-003` (fixture slots + `live<256` crash) + `DEF-011`/`A05-003` (dropped seeds) | `DEF-005` removes the energy gate, triggering `DEF-010` (energy `-29`) and multiplying `DEF-038` (`+20` free energy × `135.9M` births = `+2.72B` energy in `trait-block`!), while `DEF-009` silently cuts regrowth `-50%`, `DEF-008` kills `slot 0` first (triggering dup-ID crash if `live<256`), and `DEF-011` clones replicates into identical trajectories. |
| **4. Checkpoint Bundle v2** | `DEF-007`/`A09-003` (`pickle.loads`) + `DEF-019`/`A09-004` (strict bypasses) + `DEF-020`/`A09-005`/`A05-005` (silent swallowing) | Tampered weights (`NaN`), omitted control/metrics hashes, and invalid `pickle_hex` or `_Hmem` SHA-256 mismatches pass or disappear silently even under `strict=True` and `EIEL_STRICT_DETERMINISM=1`. |
| **5. Python Runner / Perception** | `DEF-025`/`A07-001` (`stride>1` drops masks) + `DEF-026`/`A07-002` (`>8`ch silent no-op) + `DEF-054`/`A07-007` (`memory_dim=0` retains 64 feedforward GRU units) + `DEF-024`/`A01-011` (`timer=delay`) | Even at `stride=1` (avoiding `DEF-025`), 9-channel Patch+WDL inputs silently bypass `DEF-026`; WDL/memory-family delayed windows run 3× shorter (`DEF-024`), and `ablate_memory=True` waives cost while leaving 64 GRU units active (`A07-007`). |
| **6. CPU-Native WDL/EED** | `DEF-022`/`A04-004` (tick skip + hardcoded zeros) + `DEF-023`/`A06-005` (missing `scar_gate`) | Route qualifications run an adapter that skips Patch ticks when `mate_required=True`, never enforces `scar_repro_block`, and masks real WDL exposure/damage with hardcoded `0`/`0.0`. |
| **7. Diploid / Genome V2** | `DEF-034`/`A06-003` (`RECOMB1-LINKAGE` crash) + `DEF-048`/`A06-006` (`memory_dim=64` 1/2049) + `DEF-048`/`A11-008` (`NaN` sigma `0.0` vs `lower_bound`) | Memory-evolution trajectories suffer 512× under-sampling of `dim=64` on V2, crash on `0 <-> 8` crossings on `diploid_linkage_v1`, and diverge silently between C++ (`0.0`) and Python (`lower_bound`) on `NaN` sigma. |

---

## 5. CPU, CUDA & CPU/GPU Equivalence Assessment

### 1. CPU Engine Correctness Summary

The CPU stack splits into three distinct tiers with markedly different correctness postures:

- **Tier A — Active Compact Reducer & Native Bindings:**
  - Critical semantic bug: `compact_reducer_state_v1.cpp:705-749` mis-indexes the 64-byte `int16[2,16]` trait region as 32 single bytes (`DEF-004`).
  - High bugs: hardcoded `world_index=0` (`DEF-017`, dropping births for worlds `1..N-1` on `_decode_hereditary_binary_record_v1`), `production_engine_native_bindings.py` `mate_required=True` tick-skip + hardcoded `0`/`0.0` (`DEF-022`), `cxxbackbone10` missing `scar_gate` (`DEF-023`).
- **Tier B — Python Reference `GridWorld` / `Runner` / `Patch World`:**
  - High correctness/safety bugs: `_memory_family_state_step` `timer = delay` (`DEF-024`), `_batched_actions_k` dropping masks/identity gate/RNG (`DEF-025`), `apply_perception_masks` >8ch no-op (`DEF-026`), `_grow_mlp_bank` omitting `_gru_pack` (`DEF-027`), `enable_rest_charge` wrong config (`DEF-028`), dead-attacker combat / `NaN` immortality / duplicate `agent_ids` ghost occupancy / silent Numba OOB / Tier 3 partial desync (`DEF-029`), negative `tier3_movement_cost_map` free energy & phantom `FOOD` (`DEF-030`), missing failed-birth refund (`DEF-032`).
- **Tier C — Native C++ Libraries (ASan/UBSan Verified):**
  - `modular_recurrent_cpu_oracle_c_api_v1.cpp` (`A02-004`, High): confirmed ASan `heap-buffer-overflow` read (`:1617`) and null-pointer SEGVs (`:1326, :1616`) on invalid/mismatched C-API calls.
  - `wdl_native_contract.cpp` (`A02-007..009`, Medium): signed overflow on `c.radius`, `size_t` wrap in `checkpoint_size_bytes`, `age = INT32_MAX` UB.
  - `twdmath.cuh:185` (`A11-019`, Medium): UBSan `float-cast-overflow` and 3-way divergence at `2^33`.
  - Prototype/legacy kernels (`cxxbackbone1`, `cxxgen0`, `cxxbackbone8r`, `cxxcore2..7/15`, `cxxwave1h`): GRU `h_next` masking (`A02-002`), missing `/ density_denom` (`A02-003`), dead-agent resurrection (`A02-014`), signed overflow UB (`A02-015`).
  - **Verified correct on CPU:** `sha256_bytes` matches Python `hashlib.sha256`; `tracked_genotype_state_digest` 1024-byte stack buffer cannot overflow; `GridWorld` slot-handle vs `agent_id` refactoring passes ID `8692 > 8192`.

---

### 2. CUDA Engine Correctness Summary (GTX 1660 Ti, `sm_75`)

- **Main `full_evolution_v2.cu` (SHA-256 `19e3a260...`):**
  - **Verified sound on tested core:** Independent pure-CPU Python oracle (`A04`) matched both `advance_reference` and `advance_optimized` with **0 byte diffs across all 265,472 bytes over 16 ticks** (19 births, 1 death); `ref == opt == direct_sparse` bit-exact at `B=4, K=8` (`A03`). `wdl_delayed_hazard` is active and non-zero (unlike Workhorse V2). `child_mutation_draws` does NOT share Workhorse's bit-reuse bug.
  - **Confirmed CUDA/ABI/logic defects:** `selection.pressure: 0.0` collapses threshold `100 -> 1` (`DEF-005`), negative-energy births (`DEF-010`), `Q16 >> 16` truncation (`DEF-009`), raw-ABI OOB `atomicAdd` on `focal_group` (`DEF-039`, blocked on Python routes), raw-ABI `% 0u` / negative shift / `int16_t` energy wrap / `mutation.step=0` (`DEF-040`), `pre_gate`/`gate_intervention` mixing & slot-reuse leak (`DEF-013`), `UInt16` `index_put` crash on CUDA when `live < 256` (`DEF-008`), missing tensor-overlap checks (`A03-004`), stale `kWdlDueCount`/`kJungleActiveCount` at init (`A03-005`), GF(2) rank-deficient key/counter folding (`DEF-042`).
- **Workhorse V2 `full_evolution_workhorse_v2.cu` (SHA-256 `9e15faee...`):**
  - **Verified sound on canonicalized happy path:** `ref == graph == fused` across `K=1, 4, 8`, `B=1` vs `B=2`, and all 5 single-pair fixtures (`A04`); default and explicitly re-applied controlled 40-tick checkpoint continuations match bit-exactly (`A09`).
  - **Confirmed Critical/Medium defects:** dead `wdl_delayed_hazard` (`DEF-001`), `mutation_draw` bit-reuse & `8191`/`8192`/`8193` discontinuity (`DEF-002`), scratch controls wiped on overflow recovery (`DEF-003`), `construct_child` mutating before `atomicCAS` (`status=4`) + `phase_graph_v2` dropping rank-1 committed birth event (`DEF-041`), `restore_derived` accepting `kNextAgentId=1` & raw-ABI `UINT64_MAX` tick wrap (`A03-007`), `B=0`/graph-guard/overlap gaps (`A03-008`).
- **Secondary CUDA Paths:**
  - `tw_rngv2_cuda.cu`, `hapb_rngv2_cuda.cu`, `tensor_world_c5_rngv2_mutation.cu` (`A03-009`, `XV03` → **Medium**): **0 `compute-sanitizer --tool memcheck` errors on valid matched inputs**; real missing `TORCH_CHECK`, `CUDAGuard`, `getCurrentCUDAStream()` (empty CUDA graph capture proven), and launch checks (CPU tensors silently return `NO_ERROR`). Test-only callers today.
  - `tensor_world_c4_resident_transport_r13.cu` (`A03-010`): real `cudaErrorMisalignedAddress` on unaligned `uint4*`.
  - `cuda_architecture_b_fixed_mlp.cu` (`A07-017`, High): PCG64 early return drops RNG state writeback; prototype `splitmix64` omits `cell` across worlds.
  - `cuda_architecture_b_flattened_modular_controller_v1.cuh` (`A07-015`, High): `mutate_descendant_parameter_v1` hardcodes `receipt[20]=1` on no-op (`status=3/4`).
  - `cuda_architecture_b_flattened_wdl_controller_v2_kernels.cu` (`A08-008`, High): ignores `phenotype_fixed` on `handling_capacity` while applying it to `impact`.
  - `option_d_cuda.cu` (`A03-013`): unchecked `operation_count`.

---

### 3. CPU/GPU Semantic Equivalence & Shared-Defect Blind Spots

| Pair Compared | Equivalent? | Divergence or Shared Defect |
| --- | :---: | --- |
| `tw_rngv2` CPU oracle vs CUDA | **YES (Verified)** | **0 mismatches** across 17 domains, boundaries, overflows, `RNG_INVALID_N`, and 50,000 random draws (incl. 6,250 Lemire retries) (`A04`). |
| `full_evolution_v2.cu` vs independent Python CPU oracle (`A04`) | **YES (Core 16-tick)** | **0 byte diffs** across 265,472 bytes (19 births, 1 death) — *proving* both share the exact implemented transition semantics, NOT that those semantics are scientifically correct (`DEF-005`, `DEF-008`, `DEF-009`, `DEF-037`, `DEF-038` are baked into the kernel law!). |
| `compact_reducer_state_v1.cpp` vs Python `exact_natural_source_state.py` | **AGREE ON BUG** | Shared defect `DEF-004`: both mis-index 64-byte `int16[2,16]` as 32 unsigned bytes. Cross-language parity passes tautologically! |
| WDL cue dropout (5 layers: Python, C++ oracle, `cxxbackbone10`, Arch-B CUDA, Tensor World C3) | **AGREE ON BUG** | Shared defect `DEF-012`: all 5 share identical non-mixing linear sum (`0` diffs across seeds `0..1,000,000` on `80×128`). |
| `stable_gru_v1.cpp` CPU vs `stable_gru_cuda_v1.cu` (`--fmad=false`) | **NO** | `::expf`/`::tanhf` (`libm` vs `libdevice`): `4,399` hidden diffs (max ULP `3,072`), `2,632` logit diffs (max ULP `30,720`), `0/512` random flips, **`33/128` near-tie action flips** (violates `"actions": "exact"`). Unclamped negative `gain` affects standalone calls only (prod callers clamp `gain >= 0`). |
| `modular_recurrent` Python vs C++ oracle vs CUDA (`action_residuals_exact_v1`) | **NO (Python vs Native)** | CPU oracle and CUDA *both* double-clip `REST` (`-0.05`); Python `structural_output_routing_v1.py:479` single-clips (`-0.15`). |
| `population_structure_attribution.py:_trait0_polarity_v1` vs CUDA `midpoint_i16` | **NO** | At allele sum `-1`, CUDA expresses `0` (`is_neg=False`); Python labels `"negative"`. |
| `genome_upgrade_v2` Python vs CUDA Q10 ladder | **AGREE ON BUG** | Both assign `1/2049` (`+1024`) to `memory_dimension=64`. |
| `diploid_scalar_genome` C++ `stage_child_v1/v2` vs Python `assemble_diploid_child` | **NO (on `NaN`)** | Both fail to reject `NaN` `mutation_sigma_multiplier`: C++ writes `0.0` below `lower_bound`; Python collapses to `lower_bound`. |
| `production_engine_native_bindings.py` CPU vs GPU projector | **NO** | CPU drops WDL metrics (`0`/`0.0`), skips Patch ticks on `mate_required=True`, calls asexual birth, omits `scar_gate` (`cxxbackbone10`). |
| `c4_genome.py:49` MT19937 vs CPython | **NO** | `words[397]` instead of `words[396]` diverges at draw 623 (mirrored by R4 CUDA). |

#### Why Existing Parity Tests Missed These Defects (`DEF-018`)
1. `full_evolution_v2.cu` and Workhorse V2 parity tests are **GPU-vs-GPU differential checks** (no independent CPU scientific oracle, no conservation/uniformity/symmetry assertions).
2. `test_eiel_exact_natural_source_state_v1.py` and `test_eiel_science_compact_world_atlas_v1.py` mirror `DEF-004` without mutating Haplotype 1 or high bytes.
3. `test_eiel_cuda_full_evolution_v2_workhorse_indexed_checkpoint.py:325-326` literally string-asserts `"(mutation_draw & 7u) == 0u"`.
4. `test_eiel_exact_natural_source_state_v1.py:184-205` only tests `expand_packed_birth_provenance_v1` with all-zero `bytes(68)`.
5. `test_eiel_exact_natural_source_state_v1.py:392` only tests `apply_founders_to_state` with `initial_live_count: 256` (missing `live < 256`).
6. No test calls `apply_science_controls_v1` + overflow recovery together in Workhorse V2.
7. `stable_gru` parity tests miss near-tie action flips and negative `gain`.

---

## 6. Historical Scientific Impact Assessment

### 1. Campaigns With Concrete Empirical Defect Fingerprints in Repo Artifacts

| Campaign / Artifact | Defect(s) & Introducing Commit(s) | Concrete Empirical Evidence Found in Repo | Conservative Defensibility Assessment | Recommended Action |
| --- | --- | --- | --- | --- |
| **14/15 Sept 2026 B1024 science requests** (`action-polarity`, `RI atlas`, `focal-v2`, `h1-g0-precursor`, `hereditary-contribution`, `locus112-*`, `pre-gate`, `ri-observation-closure`, etc.) | `DEF-005` + `DEF-010` (`selection.pressure=0.0`, `1825db1f3` `2026-08-28`) | 14/15 fix `pressure=0.0` (`eff_thr=1 < cost=30`, min post-birth energy `-29`); `selection-window` labels `0.0` `"no_pressure_control"`. In `pre_gate_analysis.json`, **`g2_energy_pass / g1_action_zero = 98.77%` (`1,219,006,668 / 1,234,128,192`)**. | **Severe confound** on any claim interpreting `pressure=0.0` as threshold `100` or claiming energy/survival did not gate reproduction. Within-campaign contrasts at fixed `eff_thr=1` are not automatically overturned, but generalizability to `threshold=100` is unproven. | **Replay** at `selection.pressure=1.0` (`eff_thr=100`) / `threshold >= cost` for `pre-gate`, `selection-window`, `ecological-demand`. |
| **`eiel-trait-block-replication-pressure-b1024-20260901`** | `DEF-005` + `DEF-010` + `DEF-038` + `DEF-008` | Sweeps `[0.0..0.25]` → **all 8 levels have `eff_thr=1..25 < cost=30`** (flat `19.40M–19.44M` births on `P0..P6`, cliff `0/128` at `P7`). Cert logs `position_anomaly_worlds: 1024`. `+20` free energy × `135.9M` births = **`+2.72B` energy created**. | Replication-pressure sweep did not cross `energy_cost=30`; thermodynamic conservation claims are false. | **Replay** with clean threshold sweep spanning `>= cost` and energy-conserving birth cost. |
| **All 15/15 Sept 2026 B1024 requests** | `DEF-009` (`Q16 >> 16`, `1825db1f3` `2026-08-28`) | All 15 set `resource.multiplier=0.8` (`q16=52429`) with `growth_base=2` → **`(2*52429)>>16 = 1` (-50% instead of -20%)**. Checked-in `selection_window` example uses `growth_base=1 -> 0` (**-100%**). | Resource-regime labels are mis-scaled across all 15 runs; relative within-campaign comparisons remain internally consistent, while viability thresholds / birth counts are shifted. | **Replay** viability/carrying-capacity studies (`ecological-demand`, `selection-window`, `trait-block`, `RI atlas`). |
| **`locus112-compatibility`, `locus112-causal-background`, `RI atlas`, `locus112-mate-compat v1`, `rescue`** | `DEF-011` (`A05-003`, `1825db1f3` `2026-08-28`) | **`locus112-compat`**: `288/288` `R0` vs `R1` pairs bit-identical (`N_eff=512`, not `1,024`). **`causal-bg`**: `30/30` counts divisible by `4` ($p=8.7\times10^{-19}$), only `160` unique tuples. **`RI atlas`**: `24/24` `E0–E3` sums divisible by `7` (`E0` surviving `63=9×7`), `6/6` `E4` sums divisible by `4` ($p=1.3\times10^{-24}$). **`mate-compat v1`**: `16/16` counts divisible by `6` ($p=3.5\times10^{-13}$). **`rescue`**: `288/288` 3-slot groups identical. | **Effective sample sizes & replicate counts are overstated by 2×, 4×, 6×, or 7×.** Directional qualitative effects (e.g., `0` vs `>0` births) are not invalidated by cloning, but statistical replication claims must be restated using unique strata. | **Reanalysis required** to de-duplicate replicates; **replay** only if independent intervention/founder randomness is required. |
| **14/14 `source_state_bank` JSONs (`focal-v2`, `locus112-compatibility`, `action-polarity` `retry2`)** | `DEF-004` (`0182ba79e` `2026-08-29`, `5627f697a` `2026-08-31`) | `0%` match to true `<224b32h` IDs. Actual collisions: **`focal-v2`** (`3 -> 2`, focal `B` `sha256:0620cd09...`), **`locus112-compat`** (**`16 -> 8`**, 8 two-way collisions merging Haplotype-1 `unit1` edits, all 8 in cert/capsule), **`action-polarity`** `retry2` (5 colliding hashes). | `tracked_genotype_state_id`-based retention/attribution claims are corrupted for Haplotype 1 & high bytes. `locus112-compat` phenotypic midpoint contrast is partially preserved via `full_genome_state_id`. | **Reanalysis/replay required** using true `<224b32h` IDs (replay if raw captures were released). |
| **`eiel-hereditary-contribution-evolution-b1024-v1-20260901`** | `DEF-008` (`c4cf30948` `2026-08-26`), `DEF-015` (`f2ae3edd4` `2026-08-28`) | Certificate explicitly records `"agent 35 is encoded at position 256 and position 34 is absent"` in **1,024/1,024 worlds**. `DATA2_EMERGENCY_RECLAMATION_REPORT.md` records **27.61 GB classified `RX`**. | Spatial founder-placement symmetry is false (all 15 requests used `live=256`, avoiding the `live<256` crash). Non-spatial comparative claims remain broadly defensible with caveats. | Sensitivity replay on clean initializer for spatial/demographic claims. |
| **`action-polarity` (`EIEL-DOC-002540`) & `pre-gate`** | `DEF-013` (pre-commit `668f2e9eab45` / `e8ba067caca0`, `2026-09-02`) | `action-polarity` ran `impl_v3` (`G0–G3`), **but `EIEL-DOC-002540` already returned `GATE-H` (`INDETERMINATE`)** without relying on mixed counters. `pre-gate` was native-only (no `G1–G3` mixing) but severely confounded by `DEF-005`. | Population-level `G0/G1` vs `G2/G3` rescue is not invalidated by counter mixing (though confounded by `DEF-005`/`DEF-009`/`DEF-008`). Per-slot `last_*` across slot reuse is not defensible. | Replay `pre-gate` at `eff_thr=100`; audit any `impl_v3` consumer. |
| **`delayed_resource_waste_substrate_validation`, `memory_generalization_bridge`, `WDL-COG-M1` (160 runs), `WDL-COG-M1R` (160 runs), `MEMORY-ROBUSTNESS-A` (336 runs), `EIEL-DOC-000503` (80 runs)** | `DEF-024` (`A01-011`, `e3833180d57d` `2026-07-05`) + **pre-`v1.15` WDL-1** (`5bd0a5ca2023` `2026-07-03`, fixed `6b4f699c2c11` `2026-08-06`) | Active duration truncated from **6 ticks to 2 ticks (3× shorter!)**: **`active_cell_count / cue_cell_count = 0.5` across 30/30 enabled rows** in `main_results.csv` (expected `6/4 = 1.5`); exposure ratios **`0.5259`** (`WDL-COG-M1`) and **`0.5489`** (`WDL-COG-M1R`). | Delayed-consequence duration and hazard-exposure magnitude claims are **materially distorted (3× shorter active window)**. | **Reanalysis/replay** of delayed-consequence duration & negative-decision (`EIEL-DOC-000503`) claims. |
| **`EIEL-DOC-002445` (EED B1, 72 cells), `EIEL-DOC-002399`, `EIEL-DOC-002418` (Q6)** | `DEF-031` (`A08-008`, `9e1bb5e731c0` `2026-07-26` / `5184de4b7306` `2026-07-29`) | **18/18 primary B1 GPU `phenotype_fixed` science cells** ran on binary `d2643e53...` where `handling_capacity` ignored `phenotype_fixed`. (No B48 EED science campaign ran.) | `0/72` mutation-absence conclusion is unaffected; `phenotype_fixed` vs `impact_on` abundance/opportunity contrasts are confounded. | Replay `phenotype_fixed` arm if quantitative contrast is cited. |
| **`EIEL-DOC-002405` (3 CPU WDL+Jungle+GV2 route qualifications)** | `DEF-022` (`A04-004`, `db1c12ed`/`f5c4feb6`, `2026-07-31`/`08-02`) | Qualified 3 CPU routes (`4a8d83c6...`, `1b411367...`) directly on tick-skipping/hardcoded-zero adapter. *(Ruled out: `cpu-retain-6d` had `overlays: []` WDL off!)* | **No science campaign invalidated**, but the 3 qualified CPU route entries rest on placeholder zeros. | Re-qualify CPU routes after fixing adapter. |

---

### 2. Affected Paths Used, Empirical Manifestation Unknown

- **`DEF-012` (WDL linear-sum dropout):** `MEMORY-ROBUSTNESS-A` (`0b5626aaa`, `2026-07-05`) set `dropout=0.35` on **48/336 runs** (`noisy_cue_delayed_hazard`), statically blinding horizontal rows (288/336 runs had `dropout=0.0`). External `memory_robustness_variant_map.json` needed to confirm whether it was among the 5 passing variants.
- **`DEF-026` (`apply_perception_masks` >8ch no-op):** `WDL-COG-M1`, `WDL-COG-M1R`, `MEMORY-ROBUSTNESS-A`, and `wdl2_demand_loop_cognition_readiness_bridge` all set `enable_evolvable_sensor_channel_mask=true` with 9 local patch channels. Manifestation depends on whether masking mutations occurred (raw CSVs outside repo).
- **`DEF-025` (`_batched_actions_k` drops `identity_gate_enable`):** All 6 `identity_gate_enable=true` registry specs (`chaos_week_2_*`, `identity_gate_plasticity_decay_*`) set `stride=2`/`4` (no execution reports in repo; all 14 `sensor_channel_mask` specs safely used `stride=1`).
- **`DEF-007`/`019`/`020` (Checkpoint Bundle v2):** 19 `strict_replay_mode=true` specs & non-Arch-B bundles — zero tampering/corruption evidence found, though assurances were weaker than documented.
- **`DEF-023` (`cxxbackbone10` `scar_gate`):** `EIEL-DOC-002405` route qualifications only (`EIEL-DOC-000417` predated `cxxbackbone10`).
- **`DEF-028` (`enable_rest_charge`), `DEF-029` (GridWorld combat default-on), `DEF-048` (`genome_upgrade_v2` `memory_dim=64`), `DEF-047` (`stable_gru` `libm`/`libdevice` & `REST` double-clip):** Active in historical configs/parity gates, zero documented incidents altering scientific claims.

---

### 3. Clean Negatives — No Evidence of Historical Scientific-Campaign Use

- **Workhorse V2 (`DEF-001`, `DEF-002`, `DEF-003`, `DEF-041`):** Introduced `2026-08-27`/`28` (`902b9dbfa`, `035649a20`). **Zero** mentions in `docs/500_*` or any Sept 2026 B1024 science campaign (engineering/demo plans only).
- **Report-Only Closeout (`DEF-006`, `DEF-014`):** Introduced `2026-10-11` (`fb00e803e`). Zero repo-local pre-Oct-11 reports lost `world_results`. **However**, post-`2026-10-11` `eiel science run` campaigns outside repo-local `_artifacts/` were exposed and require out-of-repo inspection.
- **`DEF-016` (`A09-001`), `DEF-017` (`A11-022` `world_index=0`):** Single-world wrapper avoided `A11-022` in `focal-v2`; no evidence of historical `A09-001` use.
- **Unused/prototype CPU & CUDA paths (`H02`):** `A07-004`, `A02-006`, `A08-015`, `A08-016`, `A08-010` (all tracked assets had `dest_mult >= 1.0`), `A08-014` (EED `ecology_frozen` ran on CUDA, not Python), `A06-003`, `A06-011`, `A11-008`, `A02-002`, `A02-003`, `A02-004`, `A11-011`, `A07-015`, `A07-017`.

---

## 7. Engine Component Coverage & Unresolved Uncertainties

### 7.1 Component & Active Execution-Path Coverage Matrix

#### Coverage Matrix by Subsystem

| Subsystem / Active Path | Key Files | Depth of Review | Execution Mode Tested | Primary Reviewing Agents | Explicitly Unreviewed / Partially Reviewed Areas |
| --- | --- | --- | --- | --- | --- |
| **CUDA Full Evolution V2 (Active B1024 science engine)** | `engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu`, `direct_sparse_runtime.py`, `runtime.py`, `science_native_world_runtime_v1.py`, `layout.py` | **Deep** | Live GPU (`sm_75`, `2fbcf37acf50_sm75.so` SHA-256 verified) + independent pure-CPU Python oracle (`A04`) | `A01`, `A03`, `A04`, `A05`, `A06`, `A07`, `A08`, `A10`, `A12`, `XV01`, `XV02` | Full multi-hundred-tick long-horizon GPU memory soak; non-`sm_75` GPU architectures; multi-GPU device switching; `benchmark.py` / `sparse_sustained_benchmark.py` |
| **Workhorse V2 (Next-gen continuation engine)** | `engine/perf/cuda_full_evolution_v2/workhorse/native/full_evolution_workhorse_v2.cu`, `continuation.py`, `probe.py`, `indexed_checkpoint.py`, `contract.py`, `scientific_control.py`, `layout.py` | **Deep** | Live GPU across all 3 backends (`reference_phased_v2`, `phase_graph_v2`, `fused_cta_temporal_v2`; SHA-256 verified) | `A01`, `A03`, `A04`, `A05`, `A06`, `A08`, `A09`, `A10`, `A11`, `A12`, `XV01`, `XV04` | `science_demo.py` full end-to-end execution; `workhorse_repack_binding_v2` multi-aggregate edge cases (`A09-010`); `selected_world_observation.py` beyond cited lines |
| **Compact Science Capture, Reducer & Atlas** | `emergence_evidence/native/compact_reducer_state_v1.cpp`, `compact_reducer_core_v1.cpp`, `emergence_contracts/exact_natural_source_state.py`, `eiel_composition/exact_natural_source_state_v1.py`, `exact_natural_source_state_recovery_v1.py`, `science_compact_world_atlas_v1.py`, `science_strategy_attribution_v1.py`, `population_structure_attribution.py`, `cuda_v2_compact_science_capture_v1.py`, `cuda_v2_science_capture_v1.py` | **Deep** | Live compiled `libeiel_native_compact_reducer_v1.so` + standalone C++ + GPU capture (`impl_v4` & `impl_v3`) | `A01`, `A02`, `A04`, `A09`, `A10`, `A11`, `A12`, `V01`, `V02`, `XV02` | `hereditary_intervention_v1.py`, `mate_candidate_attribution_v1.py`, `reproduction_decomposition_v1.py`, and full 1,294-line `population_structure_attribution_v1.py` outside cited paths |
| **Science Request Front Door, Compiler, Report & Lifecycle Closeout** | `eiel_composition/science_request_v1_compiler.py`, `science_request_v1_front_door.py`, `science_run_report.py`, `report_only_closeout.py`, `engine/campaigns/artifact_lifecycle.py`, `root_retirement.py`, `tools/scheduler/programme_contracts.py` | **Moderate–Deep** | Live CPU end-to-end mock runs + static trace | `A05`, `A10`, `A11`, `A12`, `V01`, `V02`, `XV02` | Full `eiel science run` multi-batch Launchpad orchestration on GPU; `tools/scripts/eiel_runtime_storage_archive_worker.py` & `eiel_codex_storage_retention.py` beyond cited closeout paths |
| **CPU Production Bindings & `cxxbackbone10`** | `engine/campaigns/production_engine_native_bindings.py`, `engine/perf/native/cxxbackbone10_resident_state_owner.cpp` | **Moderate** | Python binding/stub repro + static C++ audit (no full `cxxbackbone10` recompile under `RAM_CAUTION`) | `A02`, `A04`, `A06`, `A08`, `V02`, `XV03`, `XV04` | Remainder of 16,000+ line `cxxbackbone10_resident_state_owner.cpp` outside birth/scar/WDL/GRU-clamp/control-point paths; dynamic ASan run of `cxxbackbone10` |
| **WDL Native Contract & Oracle** | `engine/native_runtime/wdl/wdl_native_contract.cpp`, `wdl_cpu_oracle.cpp`, `wdl_native_manifest_v1.json` | **Deep** | Standalone C++ ASan/UBSan + Python differential | `A01`, `A02`, `A04`, `A05`, `A07`, `V01`, `XV04` | `wdl_cpu_oracle_c_api.cpp` exhaustive fuzzing of all error codes |
| **Recurrent & Modular Brains (`stable_gru`, `modular_recurrent`)** | `engine/perf/native/recurrent/stable_gru_v1.cpp`, `stable_gru_cuda_v1.cu`, `stable_gru_cpu_oracle_c_api_v1.cpp`, `modular_recurrent_v1.cpp`, `modular_recurrent_cpu_oracle_c_api_v1.cpp`, `cuda_architecture_b_flattened_modular_controller_v1.cuh` | **Deep** | ASan/UBSan C++ + standalone CUDA (`--fmad=false` and default) | `A02`, `A04`, `A07`, `A11`, `V02`, `XV03` | `gmnw_recurrent_exact_math_v1.hpp` & `gmnw_cuda_owner_v1.cu`; `hapb_v2_policy_nx64_kernel.cu` deep numerical fuzzing |
| **CUDA Architecture B & Fixed MLP / EED** | `cuda_architecture_b_fixed_mlp.cu`, `cuda_architecture_b_persistent_wdl_v1.cuh`, `cuda_architecture_b_persistent_mate_birth_plan_v1.cuh`, `cuda_architecture_b_flattened_mate_birth_scalar_genome_v3.cuh`, `cuda_architecture_b_flattened_wdl_controller_v2_kernels.cu`, `eed_resource_impact_native_v1_kernels.cu` | **Moderate (Targeted)** | Formula/component CUDA checks + static inspection | `A03`, `A06`, `A07`, `A08`, `V02`, `XV03`, `XV04` | Full end-to-end GPU execution of `flattened_wdl_controller_v2_kernels.cu` (15k+ lines), `compact_summary_*` CUDA pipeline (`~15` `.cu` files), and `cuda_architecture_b_patch_context.cu` |
| **Tensor World (`c1`–`c5`, `r1`–`r13`) & RNGV2** | `engine/tw_rngv2/`, `engine/hapb_rngv2/`, `engine/tensor_world/native/*.cu`, `engine/tensor_world/c3_native.py` | **Moderate–Deep** | CPU oracle vs CUDA (`0` diffs on `tw_rngv2`), `compute-sanitizer --tool memcheck`, R13 GPU misaligned repro, R11 mirror harness | `A03`, `A04`, `A05`, `A06`, `A09`, `A11`, `XV03` | `tensor_world_c4_resident_population_r5/r9`, `turnover_r3`, `maxload_r8`, `preflight_r6`, `birth_r2`, `death` kernels not individually GPU-fuzzed |
| **Python Reference `GridWorld` & `Patch World`** | `engine/env/gridworld_pkg/` (`stepping.py`, `energy.py`, `food.py`, `patch_world.py`, `spatial_droughts.py`, `observations.py`, `state.py`) | **Deep** | Exhaustive edge-case, metamorphic, NaN, and differential CPU tests | `A01`, `A02`, `A04`, `A05`, `A07`, `A08`, `A11`, `V02`, `XV03` | `spatial_ecology.py` and `corridor_cp0.py` outside cited paths; `gridworld_pkg/world.py` legacy wrapper methods |
| **Python `runner_pkg` & `runnercore` & `agents`** | `runner_policy.py`, `runner_bank.py`, `runner_ticks_reproduction.py`, `runner_ticks_recovery.py`, `runner_ticks_chemistry.py`, `runner_ticks_combat.py`, `runner_ticks_identity_drift.py`, `runner_ticks_maintenance.py`, `runner_rest.py`, `runner_shock.py`, `runner_loop.py`, `runnercore/tick_loop.py`, `action_cache.py`, `perception.py`, `genome.py`, `spawn.py`, `cognition.py` | **Moderate–Deep** | Targeted CPU unit/adversarial reproductions | `A01`, `A02`, `A06`, `A07`, `A08`, `A10`, `V02`, `XV03` | Full `cognition.py` (171 KB), `self_modification.py`, `self_regulation.py`, `introspection.py`, `directed_inheritance.py`, `runner_ticks_loop.py`, `runnercore/tick_loop.py` outside cited functions |
| **Evolution, Diploid Linkage & Genome Upgrade V2** | `engine/evolution/` (`reproduction.py`, `recombination_c2.py`, `operators_c1.py`, `genome_upgrade_v2.py`, `mutation_weather.py`, `founder_spatial_separation.py`), `diploid_scalar_genome_rngv2` | **Moderate–Deep** | Live CPU repros + CUDA header formula checks | `A06`, `A07`, `A11`, `XV04` | `genome_upgrade_v2_causal_*`, `structural_variant_*`, `structural_tick_reproduction_selection.py` beyond cited ranges |
| **Checkpoints & Persistence** | `checkpoint_bundle_v2.py` (11,769 lines), `checkpoint.py`, `acs_native_streamed_checkpoint_v1.cpp/.py`, `acs_world_sharded_checkpoint_v1.py`, `acs_checkpoint_staging.py`, `tw_rngv2/checkpoint.py`, `hapb_rngv2`, `c5_rngv2` | **Deep (v2 & streamed)** | Live tampering, pickle probe, corruption injection, save-restore-continue tests | `A02`, `A05`, `A09`, `A11`, `V02`, `XV04` | `acs_physical_batch_packed_checkpoint_v1.py`, `acs_native_detached_slots_v1.py`, `acs_native_aggregate_checkpoint_v1.py`, `eiel_snapshot_capsule_v1.cpp`, `eiel_snapshot_encoder_v1.cpp` |
| **RNG Manager & Option D** | `engine/simulation/rng_manager.py`, `engine/option_d/native/option_d_cuda.cu` | **Moderate** | Statistical/KAT + strict-mode restore tests + bounds repro | `A03`, `A05`, `A11` | `engine/option_d/native/glibc_2_43_fma_math.cuh` exhaustive ULP fuzzing; `option_d_cuda.cpp` full integration |
| **Legacy `cxxcore*`, `cxxrewrite*`, `cxxwave1*`, `cxxbackbone1..8r`, `cxxgen0`** | `engine/perf/native/cxx*.cpp` | **Targeted** | Standalone C++ ASan/UBSan + ctypes tests | `A02`, `A03`, `XV03` | Not every historical prototype file read line-by-line (deemed non-active for B1024 science) |
| **Explicitly Out-of-Scope / Unreviewed** | external storage tier, external runtime/cold storage, live ERG gateway/services, post-`2026-10-11` reports outside repo-local `_artifacts/`, `engine/wrc/reducer/`, `engine/qrr/`, `bridge/` | **Unreviewed** | None (by policy/scope) | — | See `engine_audit_20261229/08_unresolved_uncertainties.md` |

### 7.2 Register of Unresolved Uncertainties, Ambiguities & Coverage Limitations

#### 1. External & Storage Visibility Blind Spots

| ID | Blind Spot | Why Unresolved | Recommended Follow-Up |
| --- | --- | --- | --- |
| **UNC-001** | Post-`2026-10-11` finalized `eiel science run` reports outside repo-local `_artifacts/` (e.g., `SAP-1`, Duet vector4, commits `bc61b8b20`/`13e25fdd8`) | Stored outside repository working tree; external storage tier and external storage were strictly off-limits | Owner/operator should inspect retained Markdown reports for stripped `world_results` (`DEF-006`) and deleted `RX`/held roots (`DEF-014`). |
| **UNC-002** | `recipient-compatibility-mechanism-map-b1024-20260902` artifacts | Directory exists in `_artifacts/` with no readable payload files in repo-local checkout | Verify whether summary artifacts exist externally; check for `DEF-005`/`DEF-009`/`DEF-013`. |
| **UNC-003** | `MEMORY-ROBUSTNESS-A` `memory_robustness_variant_map.json` | External to repo; cannot determine whether `noisy_cue_delayed_hazard` (`dropout=0.35`, `DEF-012`) was 1 of the 5 passing variants | Inspect external variant map and per-run CSVs for `WDL-COG-M1`/`M1R` (`DEF-026` masking mutations). |
| **UNC-004** | Un-committed `2026-09-02` `.so` builds (`668f2e9eab45` `impl_v3`, `e8ba067caca0`) | Exact source commits differ from HEAD `impl_v4` (`2fbcf37acf50`); slot-reuse manifestation inside Sept 2026 summary JSONs cannot be deduced from aggregates alone | Inspect archived manifests/binaries if retained externally. |
| **UNC-005** | 10 repo-local JSON files `>5 MB` skipped by `H02` regex scan | `locus112_*_analysis.json`, `trait_block_stream_analysis.json`, `world_bundle.json`, `carrier_execution_plan.json`, etc. (`H01` inspected targeted fields; `H02` skipped them) | Run targeted streaming scans only if CPU/Arch-B paths appear unexpectedly. |
| **UNC-006** | CUDA `eed_ecology_frozen_enable=True` parity (`A08-014`) | `A08-014` was reproduced in Python GridWorld; historical EED `ecology_frozen` runs executed on `cuda_resident` | Independently verify whether CUDA EED `ecology_frozen` prevents phantom food injection. |
| **UNC-007** | Live `full_evolution_v2` / Workhorse V2 behavior on non-`sm_75` GPUs, multi-GPU setups, and `>1000`-tick memory soaks | Audited on a single GTX 1660 Ti (`sm_75`, 6.0 GB VRAM) under `RAM_CAUTION` | Run on target H100/A100/consumer-class GPUs with `compute-sanitizer --tool racecheck/memcheck` during future qualification. |

---

#### 2. Probable Defects Requiring Further Investigation

- **`A02-019` / `A09-008` (`SlabPool::copy_tensor_chunks`):** Async CUDA DMA exception-safety hazard and unchecked `int64_t` overflow in `acs_native_streamed_checkpoint_v1.cpp` (in-flight D2H slab ownership may drop on stack unwind if `sink.write` throws). Not dynamically triggered.
- **`A02-020` (`cxxbackbone10` `inter_tick_control_point`):** Potential lock-order inversion on exception unwind plus arithmetic/precision hazards (not compiled under `RAM_CAUTION`).
- **`A02-022` (Auxiliary native C/Torch APIs):** Missing bounds/null validation across `cxxbackbone8r`, `cxxbackbone1_multicell_batch_v1`, `cxxgen0` MLP/mixed cache, `cxxcore2`, `cxxcore20`.
- **`A05-008` (`science_request_v1_compiler.py`):** Empty `seed_bindings={}` emitted for continuations while `_seed()` silently defaults missing keys to `0`.
- **`A09-010` (`workhorse_repack_binding_v2`):** Potential double-count of `source_world_count` when mixing indexed checkpoint with a selected-world checkpoint materialized from the same aggregate.
- **`A12-011` (`candidate_attribution` host validation):** Runs outside `_restore_snapshot_and_poison` exception handler.
- **`A12-012` (`group_labels` `< 33` check):** Missing bounds guard in C++ check and pre-check `uint8` cast on host.
- **`A08-007` (resolved as `DEF-003` Critical for Workhorse overflow recovery; secondary check):** Verify whether any external `workhorse` continuation run had `overflow_recovery_count > 0`.

---

#### 3. Specification Ambiguities Requiring Owner Design Decisions

1. **Workhorse V2 default mutation law (`DEF-002`):** `workhorse/contract.py:135-140` explicitly locks `draw&7==0; draw%32` for hash identity, yet `scientific_control.py` adds a non-default branch creating an `8191`/`8192`/`8193` discontinuity. Owner must decide whether to cut a new Workhorse V3 transition law (breaking legacy hash) or quarantine threshold sweeps.
2. **CUDA V2 `selection.pressure` contract (`DEF-005`):** Does `selection.pressure = 0.0` mean "zero selection pressure (neutral threshold `100`)" or "zero threshold (clamped to `1`)"? Current code implements the latter, contradicting request labels like `"no_pressure_control"`.
3. **WDL dropout contract (`DEF-012`):** `wdl_native_manifest_v1.json:80-86` documents the static linear sum, yet scientific specs treat `wdl_delayed_hazard_observation_dropout_rate` as a random observation-dropout sweep. Owner must clarify whether temporal/independent cell dropout is intended.
4. **CUDA V2 `midpoint_i16` truncation-toward-zero polarity (`A01-015`, `A12-006`):** Specify exact sign rule for heterozygous sum `-1` (and `+1` label) across CUDA, C++, and Python.
5. **CUDA V2 same-tick victim actions (`A01-017`, `A08-005`):** Should agents killed by same-tick attack still forage/emit waste/emit EED before dying?
6. **Workhorse V2 `birth_tick` convention (`A01-016`):** Newborns record `tick + 1` while founders record `start_tick` and events record `tick`.
7. **`same_sign_candidate_blocked` focal eligibility (`A10-009` / `XV02`):** Should ineligible focal agents increment `same_sign_candidate_blocked`?
8. **`K > 1` stochastic action caching asymmetry (`A07-019`):** GRU repeats 1 macro-action `K` times while MLP draws `K` independent Gumbel samples from frozen logits.
9. **`saturated_noop` `mutation_lineage` flag (`A11-027`):** Should boundary-clamped `delta=0` mutations set `mutation_lineage = true` / `MUTATION_ORIGIN`?
10. **CUDA V2 energy conservation vs fixed child endowment (`DEF-038`):** Should `energy[child]` equal `2 * reproduction_energy_cost`, or is the `+20` birth bonus an intentional open-system inflow?
11. **`stable_gru` `"actions": "exact"` contract (`A04-005`):** Require deterministic polynomial/libdevice transcendental parity across CPU and CUDA, or relax the contract to ULP tolerance?
12. **Secondary Phase 1 ambiguities:** `A02-023` (`scar_max <= 0`), `A01-018` (`kScienceSeedFounder` scope), `A11-026` (`q10` unclamped parent alleles), `A12-009` (stale `reproduction_gate_intervention.py` docstring).

---

#### 4. Phase 1 Unresolved Suspicions (Consolidated Pointers)

Each unaltered Phase 1 report includes a dedicated `(a) Credible unresolved suspicions` section (`~90+` localized hypotheses in total, e.g., `A07` has 20, `A08` has 12, `A01` has 9, `A04` has 8, `A12` has 7, `A10` has 6). Notable recurring themes warranting future targeted checks:
- Unvalidated compact-science restore sidecars (`A01`, `A09`, `A10`).
- Weighted food spawn fast-path RNG divergence (`A01`).
- Unaudited `float32` `due_tick` precision ceilings above `2^24` ticks (`A01`, `A02`).
- Remaining `tensor_world_c4_resident_*` kernels (`r2`, `r3`, `r5`, `r6`, `r8`, `r9`) and `compact_summary_*` CUDA pipeline (`A03`).
- `acs_physical_batch_packed_checkpoint_v1.py`, `acs_native_detached_slots_v1.py`, and `acs_native_aggregate_checkpoint_v1.py` not dynamically fault-injected (`A09`).
- `cognition.py` (171 KB), `self_modification.py`, `self_regulation.py`, `introspection.py`, and `directed_inheritance.py` only partially sampled (`A07`).

---

## 8. Prioritized Non-Implementing Correction Roadmap

### P0 — Stop-Ship / Block Before Next Science Run or Closeout

| Order | Defects Addressed | Why P0 | Required Verification Gate (After Owner-Authorized Fix) |
| --- | --- | --- | --- |
| **P0-1** | `DEF-006` (`A10-002`), `DEF-014` (`A12-005`), `DEF-015` (`A12-001`) | Active `eiel science run` report-only closeout destroys `world_results` and bypasses disposition manifests / `RX` / active holds — risking irreversible loss of future run data. | End-to-end mock closeout test confirming: (1) complete arm/world measurement preservation inside the retained report, (2) fail-closed refusal on `unresolved_rx_bytes > 0`, active holds, or live refs, (3) zero `unknown` compact-science paths in `artifact_lifecycle.py`. |
| **P0-2** | `DEF-004` (`A02-001`/`A04-001`/`A10-001`/`A11-002`), `DEF-018` (`A11-012`), `DEF-045` (`A10-015`), `DEF-017` (`A11-022` `world_index=0`), `DEF-016` (`A09-001`) | Silently corrupts diploid tracked-genotype identity across 100% of Haplotype 1 and drops multi-world births on the hereditary read path. | Independent `<224b32h` `int16_le` oracle tests mutating Haplotype 1, high bytes, and negative values; multi-world `world_index != 0` round-trip; packed odd-locus (`1, 3, ..., 127`) birth recovery round-trip; explicit provenance flag on any compatibility shim. |
| **P0-3** | `DEF-005` (`A10-012`), `DEF-010` (`A08-003`), `DEF-009` (`A08-006`), `DEF-038` (`A08-001`) | Actively distorted 15/15 September 2026 B1024 science requests (`pressure=0 -> eff_thr=1`, negative-energy reproduction, Q16 `-50%` regrowth cut, `+20` free energy/birth). | Owner must first settle exact `selection.pressure` and birth-energy semantics. Then enforce strict pre-launch validation + explicit conservation & threshold tests (incl. `pressure=0.0`, `cost > threshold`, `multiplier=0.8` with `growth_base=1` and `2`, and exact effective-parameter receipts!). |
| **P0-4** | `DEF-011` (`A05-003`) | Caused 2×/4×/6×/7× exact pseudo-replication inside published B1024 experiments. | Wire every declared seed owner (`intervention`, `founder`, `initialization`, etc.) explicitly into the native world state or forbid varying an unwired seed as a replicate dimension; add automated trajectory-distinctness tests for every replicate-expanding seed. |
| **P0-5** | `DEF-008` (`A01-003`/`A06-004`/`A10-006`, `live<256` CUDA `UInt16` crash + dup-ID crash) | Smoke-test fixtures pollute 1,024/1,024 science worlds, and `live < 256` crashes immediately on CUDA (`UInt16` `index_put`) or at tick 2 (duplicate ID). | Move `health[0]=2`, `energy[2,3]=300`, `position[34]=256`, and `+100` bias strictly behind explicit test-only helpers; add sparse `live < 256` GPU initialization + multi-tick snapshot test; fix `UInt16` CUDA path and clear inactive slot IDs. |
| **P0-6** | `DEF-007` (`A09-003`), `DEF-019` (`A09-004`/`A11-010`), `DEF-020` (`A09-005`/`A05-005`) | Arbitrary `pickle.loads` code execution bypassing no-pickle contract + strict-mode integrity bypasses + silent error swallowing under `EIEL_STRICT_DETERMINISM=1`. | Replace `pickle_hex` with pure JSON RNG tuple serialization; hash `weights/*.bin` and require `control_plane_hash`/`metrics_state_hash`/valid `events_hash.txt`/`wal_hash`; remove silent `except Exception: pass` in strict mode. |
| **P0-7** | `DEF-001` (`A01-001`), `DEF-002` (`A01-002`), `DEF-003` (`A09-002`), `DEF-041` (`A01-008`/`A04-008`/`A03-007`) | **Gate before any scientific promotion of Workhorse V2:** dead WDL hazard, 87.5% frozen genome & `8191`/`8192`/`8193` discontinuity, controls wiped on overflow recovery, dropped birth event on `phase_graph_v2` `status=4`. | Introduce a new versioned Workhorse transition contract (preserving legacy hashes only if needed for replay), move controls into persistent state, add GPU tests for WDL non-fixture hazard effect, 32/32 locus mutation uniformity, overflow-recovery control survival, and multi-birth conflict event parity. |

---

### P1 — High-Priority Active Defects Across Secondary & Reference Engines

1. **`DEF-013` (`pre_gate_projection` / `gate_intervention_modes`):** Enforce mutual exclusion, clear per-slot projection buffers on slot reuse, unify `impl_v3`/`impl_v4` death clearing of `last_*` fields, and lock down `same_sign_candidate_blocked` semantics.
2. **`DEF-012` (WDL observation dropout across 5 layers):** Replace non-mixing linear sum across all 5 layers with a well-mixed keyed hash (including `tick` and `agent_id` if temporal/per-agent dropout is intended), and add chi-square row/seed independence tests.
3. **`DEF-024` (`patch_world.py:_memory_family_state_step`):** Fix `timer = delay + active_duration` (matching `v1.15` WDL-1) and verify exact `active_cell_count / cue_cell_count` ratio + `done_mask` cleanup.
4. **`DEF-022` & `DEF-023` (CPU-native WDL/EED adapter & `cxxbackbone10` `scar_gate`):** Stop skipping Patch ticks / calling asexual birth on `mate_required=True`; propagate real computed WDL exposure/damage instead of `0`/`0.0`; enforce `scar_repro_block` in both `execute_population_asexual_resident_birth_commit_cpu` and `viable_parent`; re-qualify the 3 `EIEL-DOC-002405` CPU routes.
5. **`DEF-025`, `DEF-026`, `DEF-027`, `DEF-028`, `DEF-032` (Python Runner & Perception):** Bring `_batched_actions_k` to parity with `_batched_actions` (masks, identity gate, ESCAP-4, RNG); generalize `apply_perception_masks` beyond hardcoded 8 channels; resize `self._gru_pack` in `_grow_mlp_bank`; fix `env_cfg.enable_rest_charge` → `sim_cfg` and `runner_rest.py` vs `tick_loop.py` formula; refund parent state on `env.add_agent` `ValueError`; fix `runnercore32` slot-vs-UID scan.
6. **`DEF-029` & `DEF-030` (GridWorld):** Gate `_combat_kernel` attackers on `new_health > 0`; handle `NaN` energy/health fail-closed; reject duplicate `agent_ids` and mismatched array lengths before Numba `@njit`; make Tier 3 mutation transactional; clamp `tier3_movement_cost_map` `>= 0.0`; guard `spawn_food` under `eed_ecology_frozen_enable`.
7. **`DEF-031` (EED `phenotype_fixed`):** Align CUDA Arch B `handling_capacity` and `symmetric_mix` parity rule with Python/native contracts.
8. **`DEF-033` (Native C++/CUDA Brain & RNG):** Add null/bounds checks to `modular_recurrent_cpu_oracle_c_api_v1.cpp` (ASan/UBSan gated); fix `mutate_descendant_parameter_v1` `receipt[20]=1` no-op; fix `cuda_architecture_b_fixed_mlp.cu` PCG64 state writeback & `splitmix64` `cell` index; fix `cxxbackbone1`/`cxxgen0` `h_next` masking, `cxxbackbone8r` `/ density_denom`, and `runner_ticks_chemistry.py` RNG double-consumption.
9. **`DEF-034` (`diploid_linkage_v1` & `population_pkg/core.py`):** Resolve `0 <-> 8` `RECOMB1-LINKAGE` crash in `spawn.py`; guard 1-parent `corridor_cp0` loop & monotonic `next_id` across extinction reinit.
10. **`DEF-021` (Checkpoint Bundle v2 droughts):** Serialize `_regrowth_map`, `_spawn_map`, `_events`, and `_last_start_by_region`.

---

### P2 — Robustness, Contract Hygiene, Scientific Validity & Boundary Hardening

1. **`DEF-035` (`full_evolution_v2.cu` biases & leaks):** Decide and document whether N/E-only sensing, `ids&1`/`tick&1` leakage, `trait[0]` sex-ID coupling, NW/toroidal placement, lower-UID tie-breaking, and Action 0 net-0 rest are intentional benchmark constraints or should be symmetrized in a V3 engine contract.
2. **`DEF-037`, `DEF-039`, `DEF-040`, `DEF-042`:** Fix `kScienceMovementCostTotal` origin-vs-dest logging; add native bounds/validation in `full_evolution_v2.cu` & `_runtime_row` (`focal_group`, `% 0u`, negative shift, `int16_t` energy wrap, `mutation.step=0`); replace rank-deficient linear pre-ARX key/counter folding with full-rank mixing.
3. **`DEF-043`–`DEF-048`:** Close ERM unheartbeated-lease TOCTOU race & register `b1024_candidate_gpuv2_shared` in `variant_aliases.py`; add symmetric guard to `advance_and_drain_v3()`; harden `science_run_report.py` (`NaN` JSON, symlink checks, Markdown injection); fix `_trait0_polarity_v1`, `resource_multiplier` alias conflict error, `saturated_noop` accounting; add `TORCH_CHECK`/`CUDAGuard`/stream/launch checks to `tw_rngv2`/`hapb_rngv2`/`c5_rngv2`; resolve `stable_gru` `libm`/`libdevice` & negative `gain` clamp & `REST` double-clip; fix `prune_module`, `genome_upgrade_v2` `memory_dim=64` Q10 bucket, and `stage_child_v1/v2` + Python `NaN` handling.
4. **Targeted Historical Reanalysis & Replay:** Re-deduplicate pseudo-replicated B1024 counts (`locus112-*`, `RI atlas`, `rescue`), recompute true `<224b32h` IDs where raw state survives, and selectively replay `pre-gate`, `trait-block`, `selection-window`, `ecological-demand`, `WDL-COG-M1/M1R`, `MEMORY-ROBUSTNESS-A`, and `EIEL-DOC-002445` `phenotype_fixed` on the corrected engine.

---

### P3 — Testing, Sanitizer & Qualification Infrastructure (Long-Term Prevention)

1. Promote independent adversarial checks (adapted from `repros/A11/` and `repros/cross_validation/`) into CI: property-based conservation, symmetry, locus-uniformity, replicate-independence, overflow-recovery, and strict-restore negative tests.
2. Add **independent CPU simulation oracles** (not GPU-vs-GPU or mirrored shared-bug code) for both `full_evolution_v2.cu` and Workhorse V2.
3. Run standalone ASan/UBSan on all C/C++ native modules and `compute-sanitizer --tool memcheck,racecheck` on active CUDA kernels (covering both valid and malformed boundary inputs).
4. Require every science request receipt to record the **effective post-clamping, post-Q16 values** actually executed by the GPU kernel (e.g., `effective_repro_threshold`, `effective_growth_base`, distinct executed RNG key count, and unique founder-state count).
5. Respect CRCA G0–G9 seams (`emergence_contracts/*`, `eiel_composition/*`, architecture ratchet baseline) and perform delta qualification per the Qualification Preservation procedure after any semantics-changing fix.

---

## 9. Appendix: Campaign Methodology & Team Archive Summary

### 9.1 Multi-Phase Methodology

1. **Phase 0 — Integrity Baseline:** Captured audited revision `97b923bcf71c51f7d0d5f4ff5d3c23de432c6aa6`, pre-campaign working-tree `git diff` SHA-256 (`a7359684397c30cc762a9641a6d3ca7b124aa71f69250509d6f28232d4970ca1`), and `git status --porcelain` before launching any agent.
2. **Phase 1 — Blind Parallel Discovery (`A01`–`A12`) & Isolated Claim Verification (`V01`–`V02`):**
   - `A01`–`A12` operated with zero access to each other's reports, to `claim_verification/`, or to the 7 user-supplied claims. After an initial pause, remaining Phase 1 agents completed under a cap of at most 4 simultaneous subagents.
   - `V01` and `V02` independently broke Claims 1–7 into 53 atomic sub-claims and verified each against both `fe51c95cc` and `97b923bcf` using executable CPU/C++/CUDA reproductions.
3. **Phase 2 — Independent Cross-Validation (`XV01`–`XV04`):**
   - Four independent reviewers (none of whom authored Phase 1 reports) re-inspected source lines at `97b923bcf`, independently ran fresh reproductions (including live `sm_75` GPU runs with SHA-256-verified `.so` binaries, ASan/UBSan C++ harnesses, `compute-sanitizer --tool memcheck`, and compiled `libeiel_native_compact_reducer_v1.so`), resolved cross-agent disagreements, adjusted severities, and mapped 7 multi-defect interaction chains.
4. **Phase 3 — Historical Scientific Impact Archaeology (`H01`–`H02`):**
   - Traced introducing commits and dates via `git log`/`git blame` and scanned `_spec/`, `docs/500_campaigns-decisions-closeouts/`, archived `docs/40_eiel_design/`, and repo-local `_artifacts/` for empirical defect fingerprints. External storage tiers were never scanned.
5. **Phase 4 — Consolidation & Repository Integrity Verification:**
   - Synthesized local audit deliverables and verified via `diff -u` against the baseline snapshot that zero files outside the dedicated audit directory were modified.
   - Consolidated into this single self-contained public report, with private workstation paths, absolute paths, and external storage identifiers removed for publication compliance.

### 9.2 Environment

- Python `3.14.4` (repository launcher)
- PyTorch `2.10.0+cu128`, CUDA `12.8`, NVIDIA GeForce GTX 1660 Ti (`sm_75`, 6.0 GB VRAM; GPU commands serialized via file lock)
- `g++`, `nvcc`, `compute-sanitizer`

### 9.3 Unaltered Local Phase Report Inventory

| Team / ID | Domain | Raw Findings / Verdicts |
| --- | --- | --- |
| `A01` | Simulation semantics | 18 findings (`2 Critical`, `10 High`, `5 Medium`, `1 Low`; 18/18 repro verified) |
| `A02` | CPU engine correctness | 23 findings (`6 High`, `11 Medium`, `6 Low`; 17/23 dynamically reproduced incl. ASan/UBSan) |
| `A03` | CUDA engine correctness | 19 findings (`6 High`, `9 Medium`, `4 Low`; incl. GPU OOB `atomicAdd` & `compute-sanitizer`) |
| `A04` | CPU/GPU equivalence | 12 findings (`2 Critical`, `4 High`, `4 Medium`, `2 Low`; pure-CPU oracle + GPU variants) |
| `A05` | Randomness and determinism | 11 findings (`1 Critical`, `4 High`, `4 Medium`, `2 Low`; 10/11 repro verified) |
| `A06` | Evolution, reproduction & mutation | 22 findings (`1 Critical`, `7 High`, `9 Medium`, `5 Low`; 16/22 repro verified) |
| `A07` | Brain & computational architecture | 19 findings (`8 High`, `11 Medium`; 17/19 repro verified incl. CUDA kernels) |
| `A08` | Ecology, physics & conservation | 19 findings (`9 High`, `10 Medium`; 18 direct + 1 partial repro) |
| `A09` | Checkpoints & persistence | 12 findings (`2 Critical`, `4 High`, `5 Medium`, `1 Low`; live GPU + pickle/tampering) |
| `A10` | Experimental validity & hidden biases | 17 findings (`3 Critical`, `5 High`, `9 Medium`; 16/17 repro verified) |
| `A11` | Automated adversarial testing | 28 findings (`2 Critical`, `10 High`, `12 Medium`, `4 Low`; 9-script adversarial suite) |
| `A12` | Independent generalist reviewer | 13 findings (`5 High`, `5 Medium`, `3 Low`; 8 repro-verified, 5 static) |
| `V01` | Isolated claim verifier (Claims 1–4) | 17 atomic sub-claims (`12` confirmed, `3` partial, `2` intentional) |
| `V02` | Isolated claim verifier (Claims 5–7) | 36 atomic sub-claims (`19` confirmed, `12` partial, `3` intentional, `2` refuted) |
| `XV01` | Cross-validator (CUDA V2 & Workhorse V2) | 17 sub-verdicts (`14 CONFIRMED`, `2 PARTIALLY_CONFIRMED`, `1 INTENTIONAL_DESIGN`) |
| `XV02` | Cross-validator (Reducer, Science Pipeline & Closeout) | 16 rows / 22 IDs (`12 CONFIRMED`, `4 PARTIALLY_CONFIRMED`) |
| `XV03` | Cross-validator (CPU/GPU, Brains, WDL & GridWorld) | 29 rows / 33 IDs (`25 CONFIRMED`, `4 PARTIALLY_CONFIRMED`) |
| `XV04` | Cross-validator (Checkpoints, Evolution & Interactions) | 12 rows (`10 CONFIRMED`, `1 PARTIALLY_CONFIRMED`, `1 INTENTIONAL_DESIGN`) |
| `H01` | Historical impact (CUDA V2, Workhorse, Reducer, Closeout) | 10 defect clusters audited against repo-local `_artifacts/` & `docs/500_*` |
| `H02` | Historical impact (CPU, WDL, Brains, Checkpoints, Evolution) | 28 rows audited (`3` empirical, `10` path used/unknown, `15` no evidence) |

> **Policy Note:** The raw unaltered Phase 1/2/3 reports and 185 reproduction scripts/outputs are retained locally in the owner's audit archive (`engine_audit_20261229/`) and are intentionally omitted from this public GitHub tree to keep public history compact and free of bulky binary/diagnostic outputs.
