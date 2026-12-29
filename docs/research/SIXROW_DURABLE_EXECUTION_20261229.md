# Durable <=6-Row Evolutionary Execution & Descendant Export (2026-12-29)

Status: **implemented and verified (experimental_status=`"unqualified"`, `erg_commissioned=False`)**.

This document records the opt-in versioned durable execution layer in `examples/research/duet/sixrow/` that wraps the unmodified, SHA-256-pinned W32 kernel (`engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu`, pin `cfada1c0c3b97a66be37ed16de445bc6f12626b4aed8c5979df7031628ce46a3`) and `serial_host_v1.hpp` (`7d96b005c00d09ccf03cad7fe247ed2f084d06f3db4b485d885050554eaf3fd7`) in disposable `/tmp` build scratch without modifying any V1 or Wave 1 file.

## Architecture and Owned Files

- `examples/research/duet/sixrow/__init__.py` — public package exports.
- `examples/research/duet/sixrow/contract.py` — `eiel.sixrow_evolution.request.v1` validator, `DUET_SIXROW_CKPT_V1` canonical little-endian serializer/validator, pinned W32 verification, arm segregation, and invariant checker.
- `examples/research/duet/sixrow/sixrow_engine.hpp` — W32 overlay strictly enforcing `1 <= max_rows <= 6` using `mem::Strand`, `mem::Genes`, and `mem::Net` from `examples/research/duet/experience/cuda/genes.hpp` (zero 96-byte lookup table inside evolving agents), online V2 decoupled signed-marker schedule state machine, calibrated ecology parameters, per-slot atomic-free counters, and per-slot last-decision feature/logit/offset capture.
- `examples/research/duet/sixrow/host.cpp` — CPU serial entry points (`founders`, `serial`, `preview_schedule`, ABI size checks).
- `examples/research/duet/sixrow/device.cu` — CUDA `sm_75` batch entry points (`allocate`, `advance`, `release`) sharing the exact `Overlay` and `science_world_control[22]` contract with `host.cpp`.
- `examples/research/duet/sixrow/runner.py` — disposable `/tmp` compilation manager, `run_sixrow_campaign(...)`, `resume_from_checkpoint(...)`, `export_descendants(...)`, and `preview_schedule(...)`.
- `examples/research/duet/sixrow/test_sixrow_durable.py` — durability, cross-process resume, CPU/CUDA parity & bidirectional exchange, schedule leakage, invariance, extinction, descendant export, and fail-closed corruption test suite.

## Request Contract (`eiel.sixrow_evolution.request.v1`)

- Enforces `experimental_status == "unqualified"`, `erg_commissioned is False`, `world_size == 32`, `1 <= rows <= 6`, `1 <= init_rows <= rows`.
- Binds immutable `horizon_ticks` separately from execution parameters (`chunk_ticks`, `resume_cursor`, `dispatch_ticks`, `batch_width`, `backend`, `workers`, `sample_horizons`, `sample_size`, `wall_seconds`).
- `semantic_sha256(request)` covers all scientific and horizon inputs while remaining invariant to chunking, batching, backend, dispatch size, resume cursor, and sampling settings.
- `assignment_sha256(request, origin, arm)` binds the model, immutable `horizon_ticks`, `origin`, and `arm`.
- Independent integer seeds: `origin` (founding world & genome match across arms), `field_seed` (patch ranks, temporal blocks, cue reliability), and `schedule_seed` (polarity switches, blanks, unrelated uninformative feedback).
- Explicit arm segregation:
  - Evolving arms (`diagnostic_only=False`, `inside_evolving_population=True`): `active`, `masked`, `uninformative` (`"unrelated"` default or `"omitted"`), `baseline`.
  - Diagnostic references (`diagnostic_only=True`, `inside_evolving_population=False`): `inactive`, `adaptive`.
  - `ref_pol[512]` is strictly asserted `0` across all 512 slots (living and dead) on every evolving arm; `adaptive` uses only a scalar polarity tracker (`0`/`1`/`2`) with zero 96-byte state table.
- Controller interface matches Wave 1 `rev02.py`: native W32 `features[8]` carries `clamp_i8(16 * cue)`, evolving `mem::Net` steps on signed evidence `x = 127 * cue * obs_feedback` (and `0` on blanks/non-gathers so recurrent persistence is genuinely tested), and `action_adjustments` adds `net.scores(h, 96)` (`0` on `masked`, `inactive`, `baseline`).
- Calibrated ecology parameters forwarded via native `science_world_control[22]` to both `advance_reference_kernel` (CPU) and `advance_optimized_kernel` (CUDA): `p_bad`, `good_marker_p_bad`, `cue_reliability`, `uncertainty_mode` (`spatial`/`temporal`/`mixed`), `block_ticks`, `uptake_base`, `movement_cost`, `carrying_base`, `carrying_variation`, `growth_base`, `growth_variation`, `wdl_damage`, `jungle_damage_threshold`, `eed_loss_shift`, `controller_cost`, `mutation_prob_per_1024`, `resize_prob_per_1024`, `uninformative_mode`.
- Reproduction keeps the unmodified `full_evolution_v2.cu` `EIEL_W32_DUET` rules (`requested_threshold = 60`, `reproduction_energy_cost = 30`, `duet::born` net `-15/-15/+30`, gathering eligible until tick `2400`, feature-14 tick-parity policy byte cleared in newborns).

## Checkpoint Format (`DUET_SIXROW_CKPT_V1`)

Canonical little-endian byte layout (`source_sha256` = `8e923eaef614a765c23d49718de8beb3ffd822eb5d7dfaa92649f852fe78ed30`):

| Component | Bytes | Notes |
| --- | ---: | --- |
| Magic (`DUET_SIXROW_CKPT_V1\0`) | 20 | Fixed magic prefix |
| Header (`<IQQ32s32s32sII`) | 124 | `version=1`, `horizon_ticks`, `next_tick`, `source_digest`, `assignment_digest`, `config_digest`, `payload_bytes`, `config_bytes` |
| W32 row payload | 265,472 | Exact columnar W32 world state |
| Persisted overlay (`Config` 124B, `ScheduleState` 24B, `Genes` 212B/slot, `Net` 88B/slot, counters, `Observation` 104B/slot) | 243,860 | Excludes 1,024B write-before-read `spoiled` scratch (`OVERLAY_TOTAL_BYTES = 244,884`) |
| SHA-256 trailer | 32 | Digest over magic + header + canonical payload (`509,332`B) |
| **Total checkpoint** | **509,508** | Fail-closed exact length check |

`restore_checkpoint` rejects truncated/oversized blobs, bad magic, SHA-256 mismatches, wrong schema version, wrong `source_digest`, wrong `assignment_digest`, wrong `horizon_ticks`, wrong `config_digest`, cursor mismatches, `next_tick > horizon_ticks`, `kernel status != 0`, population/UID conservation violations, `max_rows` outside `[1, 6]`, strand sizes exceeding `max_rows`, and nonzero `ref_pol` on any slot of an evolving arm.

Resuming a mixed batch containing both already-extinct worlds (stopped at different death ticks) and living worlds (all sharing one exact cursor) preserves every extinct world's exact stopped tick and digest.

## Periodic Stratified Descendant Export

`export_descendants(state, origin=..., arm=..., sample_size=..., tick=...)` is a pure deterministic function of canonical state bytes and avoids both UID-1-only tracing and full-population dumps at scale. When `alive > sample_size`, it deterministically stratifies across:
- `top_energy` (up to `max(1, sample_size // 4)`, prioritizing `gen_depth > 0`),
- `deepest_lineage` (up to `max(1, sample_size // 4)`), and
- deterministic SHA-256-ranked fill over remaining living agents (`founder` or `random_descendant`).

Each sampled agent exports `uid`, `parent_a_uid`, `parent_b_uid`, `generation_depth`, `age`, `slot`, `sample_stratum`, `physiology` (`energy`, `health`, `site`, `birth_tick`), `native_policy_weights` (112 signed ints), `sixrow_weights` (`rows <= max_rows <= 6`, `strand_a`, `strand_b`, `summed_genes`, `silent`, `marks_a`, `marks_b`, `zero_external_tables=True`, `zero_hidden_layers=True`), `private_state`, `features_and_logits` (`features[16]`, `logits[7]`, `sixrow_offsets[7]`), `mutations`, and `exposure` (`decisions`, `gathers`, `good_gathers`, `bad_gathers`, `empty_gathers`, `rests`, `moves`, `paid`, `intake_sum`, `both_markers`, `both_feedback_signs`, `multi_polarity`, `births_as_parent`).

## Verification Results

Command: `env -u PYTHONPATH <shared-venv>/bin/python -m pytest -q -ra -o addopts='' examples/research/duet/sixrow/test_sixrow_durable.py`

Result: **`9 passed in 109.92s`**.

Verified properties:
1. Request validation (`eiel.sixrow_evolution.request.v1`), `rows in [1, 6]`, `experimental_status="unqualified"`, `erg_commissioned=False`, `semantic_sha256` invariance to execution choices, and arm segregation.
2. V2 decoupled signed-marker schedule via native `preview_schedule` across all 5 modes (`irregular`, `blanks_no_reversal`, `reversals_no_blank`, `steady`, `unseen_irregular`; 48 seeds x 160 ticks/mode): **all 5 modes passed `signed_schedule.audit_leakage`** and `toggle_on_blank_accuracy` showed zero shortcut detection.
3. Cross-process uninterrupted vs chunked resumed runs (`0 -> 17 -> 40 -> 64`, `chunk_ticks=17`, checkpoints written to `/tmp` TemporaryDirectory and deleted): **exact bit-for-bit match** across digests, survivors, births, deaths, living descendants, generation depth, mutations, fees, intake sums, and merged snapshots `[0, 16, 32, 64]`.
4. **CPU vs CUDA (`sm_75`, GTX 1660 Ti, `nvcc` 12.4) exact bit-for-bit parity AND bidirectional exchange** (`CPU -> ckpt -> CUDA` and `CUDA -> ckpt -> CPU` at tick 29) across all 6 arms (`active`, `masked`, `uninformative`, `baseline`, `inactive`, `adaptive`).
5. Temporal and mixed uncertainty modes crossed with `uninformative_mode="unrelated"` and `"omitted"`: exact CPU vs CUDA parity.
6. Batch-width (`1, 4, 8`) and dispatch-window (`1, 7, 32`) invariance on both CPU and CUDA.
7. Extinction handling (early death ticks `33` and `111` inside one batch, empty descendant exports, mixed-cursor extinct resume) with exact CPU vs CUDA parity.
8. Abundant-resource reproduction, slot reuse, mutations, `row_width_histogram <= max_rows=5`, diverse UID sampling beyond UID 1, exact `dot(native_policy_weights, features) + sixrow_offsets == logits` identity, and `adaptive` diagnostic isolation.
9. Fail-closed rejection of truncated, oversized, wrong-magic, bit-flipped (header/payload/checksum), wrong-version (re-signed), wrong-source, wrong-assignment, wrong-horizon, wrong-cursor, cross-origin, cross-arm, forged nonzero `ref_pol`, and forged `max_rows=7` checkpoints.

## Benchmarks

| Backend | Configuration | Logical World-Ticks | Physical World-Ticks | Execution | Total Wall (incl. compile) | Exec Throughput | Wall Throughput |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CUDA (`sm_75`) | 256 origins x 4 arms (1,024 worlds), `horizon=1024`, `batch_width=128`, `dispatch=64`, default `p_bad=0.80, carrying=48, growth=2` | 1,048,576 | 441,989 | 0.704 s | 10.25 s (5.99 s `nvcc`) | **627,481.9 wt/s** | 43,129.4 wt/s |
| CPU (`g++-13`, 4 workers) | 4 origins x 4 arms (16 worlds), `horizon=256`, `batch_width=16` | 4,096 | 4,096 | 0.030 s | 2.55 s (2.47 s `g++-13`) | **135,762.6 wt/s** | 1,603.1 wt/s |

Ecological observation from the CUDA benchmark: at default `p_bad=0.80, carrying_base=48, growth_base=2`, `1,021/1,024` worlds went extinct before tick `1024` while still producing `4,882` births, `2,094` controller mutations, and `max_gen_depth=9`. Longer-persisting 4,096-tick pilots should calibrate `carrying_base`, `growth_base`, and `p_bad` explicitly.

## Cleanup and Limitations

- Zero leftover `/tmp/eiel_sixrow*` scratch directories or binaries remain after runs.
- `full_evolution_v2.cu`, `serial_host_v1.hpp`, and all V1/Wave 1 files remain untouched.
- Fixed W32 `EIEL_W32_DUET` reproduction rule (`requested_threshold=60`, `cost=30`, net `-15/-15/+30`, gathering eligible while `tick < 2400`) is inherited verbatim from pinned `full_evolution_v2.cu` and is not independently parameterized in `eiel.sixrow_evolution.request.v1`.
- Probabilities are quantized to `uint32_t` thresholds (`< 2.4e-10` resolution) and spoilage rates to `512`-value rank counts (`p_bad` step `1/512 = 0.001953125`) so CPU and CUDA share zero-float integer arithmetic.
- This engine provides durable, parity-verified experimental execution only; it does not establish qualification or evolved learning claims.
