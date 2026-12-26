# Runtime benchmarks, route validation, and artifact lifecycle

## Public CPU release validation

The public release's paired native CPU example used two reproduction-attempt probabilities, 0 and 0.15, under one paired seed block. Each treatment used a 32 × 32 Patch world with 256 initial agents and capacity 512, ran for 960 ticks, and matched its midpoint-restore continuation at the terminal verification boundary. The release includes the [validation record](../docs/release/VALIDATION.md) and [CPU quickstart](../QUICKSTART.md). This is an engineering check of the public distribution's supported workflow.

## Report-only lifecycle · 11 October 2026

**Status `TECHNICAL_ONLY`**

The report, retirement, worker and checkpoint-dependency suite passed 116 tests. The science front-door and initial dependency regression set passed 95 tests, and the tick-native firewall passed. The wider modular suite reported 373 passes and four failures attributed to absent native ACS build inputs and an existing architecture baseline issue. A bounded historical reconciliation removed 1,700 authenticated stale queue pointers with absent source objects and released zero runtime bytes. It retained the protected H1 record.

**Source** · *Report-only run retention*, implementation validation section, and *Lifecycle queue reconciliation*.

## Asynchronous compact observations and native reduction · 27–28 August 2026

| Scope | Recorded result | Measurement boundary |
| --- | --- | --- |
| Typed observation optimization | Overhead fell from 45.475% to 2.199% on the 10,000-tick instrument run. The optimized 90,568-record terminal stream matched the previous typed stream byte for byte. | Measured on the frozen CUDA V2 instrument candidate with paired observation checks. |
| Host publication canary, physical B1024 | All 16 submissions published in FIFO order. Compute and durable frontiers reached tick 1,024 with zero dropped records. The provider interval measured 39,103.7 world-ticks/s. | Reducer workers were disabled. The single terminal snapshot took 17.478764 seconds. |
| Native reducer benchmark | 56,535,520 events in 55.487598803 seconds with eight workers and exact retained Python-reference parity. | The measured standalone speed-up was 2.733×. |
| Native reducer in real campaign use | The asynchronous sidecar caught up with zero terminal lag and a 0.255713396-second post-GPU tail. | The separate provider-side compact publication settlement took 5.945396106 seconds. |

**Sources** · `SCI-2026-08-27-EIEL-SCIENCE-INSTRUMENT-OBSERVATION-EFFICIENCY`, `SCI-2026-08-28-EIEL-ASYNC-COMPACT-CAPTURE-ENGINEERING` and `SCI-2026-08-28-EIEL-NATIVE-REDUCER-ENGINEERING-REAL-USE` in the canonical science log (`EIEL-DOC-002526`).

## Physical B136 ACS2 historical route · 25 August 2026

The original frozen research route recorded `LONG_HORIZON_RUNABILITY_QUALIFIED` and `SCIENCE_ROUTE_QUALIFIED` at source `87014943f5d9f2f208f364e60b610a1a101f4381`. Its evidence covered synchronous, uninterrupted ACS2 and fresh-process restoration comparisons through tick 5,000, plus nine reporting cases and 24 obligations. That decision applies to the historical route and source.

The final Gate 28 benchmark on one physical B136 batch measured 4,467.193115 world-ticks/s in 152.220864975 simulation seconds. Checkpoints were taken at ticks 2,500 and 5,000. Capture barriers were 2.918 and 2.987 seconds. The GPU window was 160.382 seconds and the separately reported persistence tail was 863.421 seconds. This benchmark used the prior qualification comparator and earlier GPU duty/occupancy readbacks.

**Sources** · `SCI-2026-08-25-TW-B136-ACS2-QUAL6-QUAL7` and `SCI-2026-08-25-TW-B136-ACS2-FINAL-BENCHMARK` in `EIEL-DOC-002526`. Frozen route SHA-256 `ca344f5f07677a7c2c2c6232a7cfe900447f665550d74c1b241e791cf703bfc3`.

## WRC variability instrument · 10 August 2026

The historical qualification record covered 73 approved `STANDARD_CUDA` variables within one frozen resident route and envelope. Approved settings and combinations reused that capability receipt. The controlled values and the exact instrument envelope govern the scope. Scientific effects of individual parameters are addressed separately in the [ecology report](ecology-and-selection.md).

**Sources** · `SCI-2026-08-10-WRC-VARIABILITY-CAPABILITY` in `EIEL-DOC-002526` and the qualification record `EIEL-DOC-002420`.

## Contract ratchet and integration boundaries · 23 August 2026

The historical CRCA closeout recorded ten accepted gates, ten independent gate reviews, and zero remaining P0 or P1 findings. It covered execution identity, admission, checkpoint occurrence, and the architecture guard. The final validation recorded 193 modular contract tests passing, a clean modular import guard and a passing native-tick firewall. No production campaign or formal Qualification was started in that programme.

**Source** · `CRCA-END-TO-END-20260823` programme closeout receipt. Reviewed delivery commit `86477bdcd0702ddae3bfd27597bf2007dbd127a0`.
