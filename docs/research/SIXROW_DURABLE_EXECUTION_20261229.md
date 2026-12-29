# Durable <=6-Row Evolutionary Execution & Descendant Export (2026-12-29)

Status: **implemented and verified (experimental_status=`"unqualified"`, `erg_commissioned=False`)**.

This document records the opt-in versioned durable execution layer in `examples/research/duet/sixrow/` that wraps the unmodified, SHA-256-pinned W32 kernel (`engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu`, pin `cfada1c0c3b97a66be37ed16de445bc6f12626b4aed8c5979df7031628ce46a3`) and `serial_host_v1.hpp` (`7d96b005c00d09ccf03cad7fe247ed2f084d06f3db4b485d885050554eaf3fd7`) in disposable `/tmp` build scratch without modifying any V1 or Wave 1 file.

## Architecture and Owned Files

- `examples/research/duet/sixrow/__init__.py` — public package exports.
- `examples/research/duet/sixrow/contract.py` — `eiel.sixrow_evolution.request.v1` validator, `DUET_SIXROW_CKPT_V1` canonical little-endian serializer/validator (with header topology/input/growth flags), pinned W32 verification, arm segregation, `input_mode_metadata(...)`, `validate_positive_control(...)`, native positive-control constructors (`native_energy_diff_2row_control`, `native_energy_selfloop_1row_control`), and invariant checker.
- `examples/research/duet/sixrow/sixrow_engine.hpp` — W32 overlay strictly enforcing `1 <= max_rows <= 6` using untouched `mem::Strand`, `mem::Genes`, and `mem::Net` from `examples/research/duet/experience/cuda/genes.hpp` (zero 96-byte lookup table inside evolving agents), opt-in `diag[512][6]` matching `duplication/recurrence` verbatim when `self_connections=1` (`0` when `0`), opt-in `growth_mode` (`blank` vs `silent_copy`), separate `input_mode` (`native_energy` via end-of-tick `duet::remember` vs legacy `external_signed_evidence`), private observer `History7` ring buffer for lag-7 counterfactual replay, online V2 decoupled signed-marker schedule state machine, calibrated ecology parameters, per-slot atomic-free counters, and per-slot last-decision feature/logit/offset capture.
- `examples/research/duet/sixrow/host.cpp` — CPU serial entry points (`founders`, `serial`, `preview_schedule`, `eval_native_control`, ABI size checks).
- `examples/research/duet/sixrow/device.cu` — CUDA `sm_75` batch entry points (`allocate`, `advance`, `release`) validating topology/input/growth config fields and sharing the exact `Overlay` and `science_world_control[22]` contract with `host.cpp`.
- `examples/research/duet/sixrow/runner.py` — disposable `/tmp` compilation manager, `run_sixrow_campaign(...)`, `resume_from_checkpoint(...)`, `export_descendants(...)`, `evaluate_native_positive_control(...)`, `preview_schedule(...)`, and strict separation of deterministic `scientific_sha256` from `execution_metadata` / `execution_metadata_sha256`.
- `examples/research/duet/sixrow/test_sixrow_durable.py` — durability, cross-process resume, CPU/CUDA parity & bidirectional exchange for both `self_connections=False` and `True` under `input_mode="native_energy"` (both `blank` and `silent_copy` growth), `external_signed_evidence` explicit tagging and legacy parity, native positive-control representability & C++ execution, deterministic `scientific_sha256` separation, schedule leakage, invariance, extinction, descendant export, and fail-closed corruption test suite.

## Request Contract (`eiel.sixrow_evolution.request.v1`)

- Enforces `experimental_status == "unqualified"`, `erg_commissioned is False`, `world_size == 32`, `1 <= rows <= 6`, `1 <= init_rows <= rows`.
- Binds immutable `horizon_ticks` separately from execution parameters (`chunk_ticks`, `resume_cursor`, `dispatch_ticks`, `batch_width`, `backend`, `workers`, `sample_horizons`, `sample_size`, `wall_seconds`).
- Explicit opt-in topology, input, and growth controls (all required keys in `eiel.sixrow_evolution.request.v1`, bound in `semantic_sha256`, `assignment_sha256`, `Config`, and `DUET_SIXROW_CKPT_V1` header flags):
  - `self_connections: bool = False` — default `False` preserves historical strictly lower-triangular `j < i` topology (`diag[i] = 0`). When `True`, matches `examples/research/duet/experience/duplication/recurrence/{PROTOCOL.md,experiment.cpp}` verbatim within the existing 6 rows without changing `genes.hpp`, sensory interface, or motor readout: reads dormant `diag[i] = sign(g.get(link(i, i)))`, adds `before[i] * diag[i]` before clamping to `[-1023, 1023]`, keeps the diagonal blank at first growth, and copies `sign(g.get(link(src, src)))` to `link(n, n)` on eligible `silent_copy` growth.
  - `input_mode: str = "native_energy"` — canonical default `"native_energy"` steps `mem::Net` at end-of-tick via `duet::remember` on native end-of-tick energy with zero external `cue * obs_fb` multiplication and unchanged native `features[8]` (`clamp_i8(scent[site] / 4 - 16)`), tagged `externally_supplied_computation=False`, `native_sensors_unchanged=True`. Even `adaptive` receives zero external `cue` readout (`ref_pol == 0`) under `"native_energy"`. Legacy `"external_signed_evidence"` is retained only for backward compatibility with Wave 2's opt-in signed-marker test (`x = 127 * cue * obs_fb`, `features[8] = clamp_i8(16 * cue)`) and is explicitly tagged `externally_supplied_computation=True`, `native_sensors_unchanged=False`, documenting that this bilinear preprocessing is NOT present in native controller inputs.
  - `growth_mode: str = "blank"` — default `"blank"` preserves Wave 2 blank-row resizing; `"silent_copy"` matches `duplication/recurrence` `Spare` `mode=1` control vs `Loop` `enabled=1` so toggling `self_connections` under either growth mode is a pure single-factor intervention.
- `semantic_sha256(request)` covers all scientific and horizon inputs (including `self_connections`, `input_mode`, and `growth_mode`) while remaining invariant to chunking, batching, backend, dispatch size, resume cursor, and sampling settings.
- `scientific_sha256` on runner outputs hashes ONLY deterministic scientific content (`schema_version`, `experimental_status`, `erg_commissioned`, `source_sha256`, `semantic_sha256`, `self_connections`, `input_mode`, `growth_mode`, `externally_supplied_computation`, `native_sensors_unchanged`, `horizon_ticks`, `stopped_at_tick`, `logical_world_ticks`, `physical_world_ticks`, and `worlds`), excluding `backend`, `workers`, wall timings, timestamps, `build_sha256`, and `temp_build_dir`. Non-deterministic runtime provenance lives separately under `execution_metadata` with its own `execution_metadata_sha256`.
- `assignment_sha256(request, origin, arm)` binds the model, immutable `horizon_ticks`, `origin`, and `arm`.
- Independent integer seeds: `origin` (founding world & genome match across arms), `field_seed` (patch ranks, temporal blocks, cue reliability), and `schedule_seed` (polarity switches, blanks, unrelated uninformative feedback).
- Explicit arm segregation:
  - Evolving arms (`diagnostic_only=False`, `inside_evolving_population=True`): `active`, `masked`, `uninformative` (`"unrelated"` default or `"omitted"`), `baseline`.
  - Diagnostic references (`diagnostic_only=True`, `inside_evolving_population=False`): `inactive`, `adaptive`.
  - `ref_pol[512]` is strictly asserted `0` across all 512 slots (living and dead) on every evolving arm (and on all arms under `input_mode="native_energy"`); `adaptive` uses only a scalar polarity tracker (`0`/`1`/`2`) with zero 96-byte state table.
- Motor readout: `action_adjustments` adds `net.scores(h, 96)` (`0` on `masked`, `inactive`, `baseline`). No sensor or motor readout changes are coupled to `self_connections`.
- Calibrated ecology parameters forwarded via native `science_world_control[22]` to both `advance_reference_kernel` (CPU) and `advance_optimized_kernel` (CUDA): `p_bad`, `good_marker_p_bad`, `cue_reliability`, `uncertainty_mode` (`spatial`/`temporal`/`mixed`), `block_ticks`, `uptake_base`, `movement_cost`, `carrying_base`, `carrying_variation`, `growth_base`, `growth_variation`, `wdl_damage`, `jungle_damage_threshold`, `eed_loss_shift`, `controller_cost`, `mutation_prob_per_1024`, `resize_prob_per_1024`, `uninformative_mode`.
- Reproduction keeps the unmodified `full_evolution_v2.cu` `EIEL_W32_DUET` rules (`requested_threshold = 60`, `reproduction_energy_cost = 30`, `duet::born` net `-15/-15/+30`, gathering eligible until tick `2400`, feature-14 tick-parity policy byte cleared in newborns).

## Checkpoint Format (`DUET_SIXROW_CKPT_V1`)

Canonical little-endian byte layout (`source_sha256` = `68ed4f90892c62c9f5e54cf46d89c452163b6ec1d217af262d792dbdcc8066ed`):

| Component | Bytes | Notes |
| --- | ---: | --- |
| Magic (`DUET_SIXROW_CKPT_V1\0`) | 20 | Fixed magic prefix |
| Header (`<IQQ32s32s32sIII`) | 128 | `version=1`, `horizon_ticks`, `next_tick`, `source_digest`, `assignment_digest`, `config_digest`, `payload_bytes`, `config_bytes`, `flags` (bit 0: `self_connections`, bit 1: `external_signed_evidence`, bit 2: `silent_copy`) |
| W32 row payload | 265,472 | Exact columnar W32 world state |
| Persisted overlay (`Config` 136B, `ScheduleState` 24B, `Genes` 212B/slot, `Net` 88B/slot, `diag` 6B/slot, `History7` 104B/slot, 23 counters 92B/slot, 4 bitfields 4B/slot, `Observation` 104B/slot) | 312,480 | Excludes 1,024B write-before-read `spoiled` scratch (`OVERLAY_TOTAL_BYTES = 313,504`) |
| SHA-256 trailer | 32 | Digest over magic + header + canonical payload (`577,952`B) |
| **Total checkpoint** | **578,132** | Fail-closed exact length check |

`restore_checkpoint` rejects truncated/oversized blobs, bad magic, SHA-256 mismatches, wrong schema version, wrong `source_digest`, wrong `assignment_digest`, wrong `horizon_ticks`, wrong `config_digest`, wrong header `flags`, cross-`self_connections`/`input_mode`/`growth_mode` loads, cursor mismatches, `next_tick > horizon_ticks`, `kernel status != 0`, population/UID conservation violations, `max_rows` outside `[1, 6]`, strand sizes exceeding `max_rows`, nonzero `diag` or `lag7_*_delta` or `diag_copies` when `self_connections=False`, mismatched expressed `diag` when `self_connections=True`, nonzero `growth_eligible`/`diag_copies` when `growth_mode=blank`, and nonzero `ref_pol` on any slot of an evolving arm (or any arm in `native_energy` mode).

Resuming a mixed batch containing both already-extinct worlds (stopped at different death ticks) and living worlds (all sharing one exact cursor) preserves every extinct world's exact stopped tick and digest.

## Representable Positive-Control Verification

`contract.validate_positive_control(control, *, self_connections, input_mode, max_rows=6)` enforces fail-closed representability directly from the control's diploid strands (rejecting `rows > 6`, nonzero expressed diagonal under `self_connections=False`, false `self_connections_required=False` claims when diagonal alleles are nonzero, external lookup tables, non-native decision rules, or external `cue * obs_fb` inputs under `input_mode="native_energy"`).

`runner.evaluate_native_positive_control(...)` compiles and runs the validated control in native C++ (`eval_native_control` in `host.cpp`) via `mem::Genes`, `mem::Net`, `duet::express_net`, `duet::apply_net`, and native 7-action `controller_action` (with `cue_override = -128` preserving native `scent` feature `features[8]`):

- **`native_energy_diff_2row`** (`self_connections=False`, `input_mode="native_energy"`, `rows=2`): 2-row energy-difference comparator (`h_1 = x_t - x_{t-1}`), picking Gather (`5`) on rising energy (`22 -> 25`, `h=[25, 3]`) and Rest (`0`) on falling energy (`25 -> 22`, `h=[22, -3]`), with strictly zero lag-7 counterfactual delta (`hidden_delta=False`, identical scores and actions).
- **`native_energy_selfloop_1row_lag7`** (`self_connections=True`, `input_mode="native_energy"`, `rows=1`): exact diploid witness from `examples/research/duet/experience/duplication/recurrence/data/witnesses.csv` row 1 (`origin=2936007318`, `agent=14789`, `decision=5803`, `diag=[-1]`, `prefix=[23]`, readings `[21, 27, 27, 25, 25, 23, 23]`). Reproduces `factual_h=[-2]`, `altered_h=[4]`, adjustments `[-96, 0, 96, 0, 0, 0, 0]` vs `[96, 0, -96, 0, 0, 0, 0]`, scores `[-45, 40, 117, -48, 24, 123, -202]` vs `[147, 40, -75, -48, 24, 123, -202]`, and action flip `5 -> 0`; running the exact same strands with `self_connections=0` inside raw C++ gives `diag=[0]`, `factual_h=[23]`, `altered_h=[23]`, and strictly zero lag-7 delta.

## Periodic Stratified Descendant Export

`export_descendants(state, origin=..., arm=..., sample_size=..., tick=...)` is a pure deterministic function of canonical state bytes and avoids both UID-1-only tracing and full-population dumps at scale. When `alive > sample_size`, it deterministically stratifies across:
- `top_energy` (up to `max(1, sample_size // 4)`, prioritizing `gen_depth > 0`),
- `deepest_lineage` (up to `max(1, sample_size // 4)`), and
- deterministic SHA-256-ranked fill over remaining living agents (`founder` or `random_descendant`).

Each sampled agent exports `uid`, `parent_a_uid`, `parent_b_uid`, `generation_depth`, `age`, `slot`, `sample_stratum`, `physiology` (`energy`, `health`, `site`, `birth_tick`), `native_policy_weights` (112 signed ints), `sixrow_weights` (`rows <= max_rows <= 6`, `strand_a`, `strand_b`, `summed_genes`, `silent`, `marks_a`, `marks_b`, `zero_external_tables=True`, `zero_hidden_layers=True`), `private_state`, `features_and_logits` (`features[16]`, `logits[7]`, `sixrow_offsets[7]`), `mutations`, and `exposure` (`decisions`, `gathers`, `good_gathers`, `bad_gathers`, `empty_gathers`, `rests`, `moves`, `paid`, `intake_sum`, `both_markers`, `both_feedback_signs`, `multi_polarity`, `births_as_parent`).

## Verification Results

Command: `env -u PYTHONPATH <shared-venv>/bin/python -m pytest -q -ra -o addopts='' examples/research/duet/sixrow/test_sixrow_durable.py`

Result (2026-12-29 corrective pass, `source_sha256` = `68ed4f90892c62c9f5e54cf46d89c452163b6ec1d217af262d792dbdcc8066ed`): **`14 passed`** (10 tests passed in the initial 241.31s full run; the 4 parametrized `test_native_energy_self_connections_parity_exchange_and_isolation` cases passed in `117.54s` after correcting the mid-horizon snapshot-merge assertion from `resumed == full` to `leg1 + resumed == full` and `cpu_to_cuda == cuda_to_cpu`; prior Wave 2 baseline was `9 passed in 109.92s`).

Verified properties:
1. Request validation (`eiel.sixrow_evolution.request.v1`), `rows in [1, 6]`, `experimental_status="unqualified"`, `erg_commissioned=False`, `self_connections` default `False`, `input_mode` default `"native_energy"`, `growth_mode` default `"blank"`, `semantic_sha256` sensitivity to topology/input/growth and invariance to execution choices, and arm segregation.
2. V2 decoupled signed-marker schedule via native `preview_schedule` across all 5 modes (`irregular`, `blanks_no_reversal`, `reversals_no_blank`, `steady`, `unseen_irregular`; 48 seeds x 160 ticks/mode): **all 5 modes passed `signed_schedule.audit_leakage`** and `toggle_on_blank_accuracy` showed zero shortcut detection.
3. Cross-process uninterrupted vs chunked resumed runs (`0 -> 17 -> 40 -> 64`, `chunk_ticks=17`, checkpoints written to `/tmp` TemporaryDirectory and deleted): **exact bit-for-bit match** across digests, survivors, births, deaths, living descendants, generation depth, mutations, fees, intake sums, and merged snapshots `[0, 16, 32, 64]`.
4. **CPU vs CUDA (`sm_75`, GTX 1660 Ti, `nvcc` 12.4) exact bit-for-bit parity AND bidirectional exchange** (`CPU -> ckpt -> CUDA` and `CUDA -> ckpt -> CPU` at tick 29) across all 6 arms (`active`, `masked`, `uninformative`, `baseline`, `inactive`, `adaptive`) for ALL 4 `(self_connections, growth_mode)` combinations (`(False, "blank")`, `(False, "silent_copy")`, `(True, "blank")`, `(True, "silent_copy")`) under isolated `input_mode="native_energy"`:
   - `features[8] == -16` at tick 1 (native `scent == 0`, untouched regardless of site cue); `externally_supplied_computation=False`, `native_sensors_unchanged=True`.
   - When `self_connections=False`: `diag_nonzero_agents == 0`, `diag_copies == 0`, `lag7_probes > 0`, and **`lag7_hidden_delta == 0`, `lag7_score_delta == 0`, `lag7_action_delta == 0`**.
   - When `self_connections=True`: `diag_nonzero_agents > 0`, `lag7_probes > 0`, and **`lag7_hidden_delta > 0`**.
   - Under `growth_mode="silent_copy"`: `growth_eligible > 0`; `diag_copies > 0` when `self_connections=True` and `diag_copies == 0` when `self_connections=False`.
   - CPU and CUDA runs produce byte-identical `scientific_sha256` and distinct `execution_metadata_sha256`; bidirectional resumed runs produce byte-identical `scientific_sha256` (`cpu_to_cuda == cuda_to_cpu`) and exact merged snapshots (`leg1 + resumed == uninterrupted`).
5. Legacy `input_mode="external_signed_evidence"` explicitly tagged `externally_supplied_computation=True`, `native_sensors_unchanged=False`, verified `features[8] == 16 * cue`, with exact CPU vs CUDA parity across `temporal`/`mixed` uncertainty modes and `unrelated`/`omitted` uninformative modes.
6. Positive-control representability validator (`validate_positive_control`) accepts valid native controls and rejects mismatched topology (`self_connections=False` on diagonal witness), mismatched `input_mode`, `rows > 6`, external cue products under `native_energy`, external lookup tables, non-native actions, and false `self_connections_required=False` flags. Native C++ execution (`evaluate_native_positive_control`) verified both `native_energy_diff_2row` (zero lag-7 delta) and `native_energy_selfloop_1row_lag7` (exact `duplication/recurrence` `witnesses.csv` row 1 reproduction with `self_connections=True`, strictly zero lag-7 delta with `self_connections=0`).
7. Deterministic `scientific_sha256` verified byte-identical across repeated runs while `execution_metadata` (`temp_build_dir`, `seconds`) and `execution_metadata_sha256` differ, and sensitive to toggling `self_connections`.
8. Batch-width (`1, 4, 8`) and dispatch-window (`1, 7, 32`) invariance on both CPU and CUDA.
9. Extinction handling (early death ticks inside one batch, empty descendant exports, mixed-cursor extinct resume) with exact CPU vs CUDA parity.
10. Abundant-resource reproduction, slot reuse, mutations, `row_width_histogram <= max_rows=5`, diverse UID sampling beyond UID 1, exact `dot(native_policy_weights, features) + sixrow_offsets == logits` identity, and `adaptive` diagnostic isolation (`input_mode="external_signed_evidence"`).
11. Fail-closed rejection of truncated, oversized, wrong-magic, bit-flipped (header/payload/checksum), wrong-version (re-signed), wrong-header-`flags` (re-signed), wrong-source, wrong-assignment, wrong-horizon, wrong-cursor, cross-origin, cross-arm, cross-`self_connections`/`input_mode`/`growth_mode`, forged nonzero `ref_pol`, forged `max_rows=7`, forged nonzero `diag`, and forged `lag7_hidden_delta` checkpoints.

## Benchmarks (Wave 2 historical baseline, prior to `History7` / lag-7 observer)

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
