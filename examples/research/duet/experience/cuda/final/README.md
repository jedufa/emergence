# Final Duet CUDA experiment

This is an isolated W32 engineering suite for the Duet launch at `9630c297523735182785441be1776472a133b998`. See [the operator assignment](CODEX_AGENT.md) and [the measurement protocol](BENCH.md). The target is higher physical throughput and less elapsed time for identical scientific records. The package does not change the default runner or resume production.

## GTX 1660 Ti result

On the 6 GiB GTX 1660 Ti, **`vector4` at 2,304 MiB and K=64** finished the 8,192-result panel in 18.305 and 18.354 seconds. The paired fresh baseline took 496.886 and 496.872 seconds. The wall-time speedups were **27.14× and 27.07×**. Both rounds matched the frozen output.

The distinction between tick counts matters. The baseline executed 105,208,882 ticks. Reusing shared development reduced that to 26,663,431 ticks for the same results. Physical throughput rose from 211,739 to **1,454,680 ticks/s** (6.87×). Counting shared work once per requested result gives 5,739,894 logical ticks/s.

On the separate 8,190-result panel, `vector4` took 18.994 and 18.981 seconds. It matched the reference outputs and was 3.200× and 3.202× faster than the tuned `all` runner at 1,536 MiB. These are engineering measurements on two panels. The production runner remains unchanged.

Raising the cap from 768 to 2,304 MiB increased full-panel throughput by 6.2% and allowed a single pool. The cap covers explicit allocations. It is separate from the per-SM limit. The runtime predicted four 256-thread blocks per SM, enough to fill the SM's 32 warp slots. Hardware counters were unavailable, so achieved occupancy is unknown.

### Movement regression

The first forward control uses seed `3950000034`. In the original `compact` build, 108 agents retained the terrain charge on the first tick. That run reached tick 2,417 with 369 survivors. The baseline became extinct at tick 830. [Movement payment](effects.cuh) now reads the terrain byte at the post-movement site directly from the world row. The reason the packed expression failed on the GPU is unresolved.

The corrected build reproduced the one-tick baseline byte for byte. All 23 executables passed the nine forward cases, nine reversed cases and 18 archived rows before timing. The [operator instructions](CODEX_AGENT.md) include a short reproduction. Keep the direct terrain read and the exact output checks when changing the packed board.

## Implementation

- `runner.cu` keeps the exact prefix-sharing schedule, device initialization, weather packets, extinction compaction and challenge windows. It charges every explicit allocation against the cap and leaves at least 768 MiB free at allocation. Temporary data is per active pool slot and can be rebuilt after every exchange.
- `board.cuh` stores a site in two words for one launch. Waste diffusion observes the same pre-update board. The hazard clock is relative to the next tick. The packed fields use bounds specific to this experiment. Other world sizes or scientific rules require a fresh review.
- `hot.cuh` and `cache.cuh` keep slot-local controller values, signed motor weights and tick-striped histories. Each thread owns two slots. Death freezes history, and a newborn supersedes that history without dropping slot counters. Scratch adds 32 KiB per slot, or 40 KiB when the board is in device scratch. These figures are separate from shared bytes per block.
- `effects.cuh` marks the destination of every east-directed attack before movement. The direction is injective on the torus. The post-move occupant receives damage. Mutually selected pairs compete by original UID, then births are sorted by UID before the free-slot assignment.
- `births.cuh` and `alleles.cuh` assign one warp to a child. They preserve the original addressed random draws, native edits, trait expression, masked feature, parent ordering and controller inheritance. An optional transpose places the four policy words for an action together. All layouts are inverted before the entry digest and terminal report.
- `totals.cuh` accumulates header deltas and payments locally across at most 64 ticks. The last tick or early extinction publishes the exact counts. `ranks.cuh` can replace repeated mask walks with a 16-word prefix index. `spoil.cuh` predicts the exact addressed spoilage bits for each parity.
- `advance.cuh` reuses shared storage across barriers. In reuse builds, eligibility tickets have bit 30 set, so every valid 25-bit nursery UID beats them. After mate selection, bids replace tickets. Once all bids are read, the same storage holds unsorted and sorted birth jobs. Only ticks with births require an extra barrier.
- `policy.cuh` retains signed integer DP4A scoring and the original tie rule. Vector builds use full-width coefficients. The separate pinned build tests four-bit packing and falls back to original weights on any out-of-range value.

## Candidate map

| Group | Candidates | Main comparison |
| --- | --- | --- |
| Register pressure | compact, four | Same scratch-board implementation with three- or four-block launch bounds |
| Four blocks | local4, reuse4, chip4, vector4 | On-chip board, slot occupancy, scratch board or four-word policy loads |
| Three blocks | resident, inherit, alarm, indexed, ledger, vector | Add warp inheritance, cached spoilage, rank lookup, staged counters and vector policy in sequence |
| Other three-block layouts | split, reuse | Mixed controller planes or reused site scratch |
| Two blocks | wide, frame, rank, forecast, fused, vector2, pinned | Spend extra registers or shared memory on agent state, weights and staged work |

[Build flags](variants.py) specify each combination. The unguided search ends at this list. The timing program retains the previous runner as a control even when every new candidate is slower.

## Reproducing development checks

These commands belong on a separate Linux development host with a C++20 compiler. The cooperative adapter emulates shuffle and barrier participation with shuffled fibers. It cannot model GPU memory races, scheduling, cache behavior or timing. It compares all native bytes and the observable overlay up to the ephemeral spoilage array. The pool adapter also checks exact output, work accounting and charged buffer sizes against an independent serial reference. The long test advances selected windows cooperatively, using verified serial steps for intervening gaps.

```bash
cd examples/research/duet/experience/cuda/final
work=$(mktemp -d)
python3 -BS check_host.py --out "$work/host" --jobs 4
python3 -BS check_pool.py --out "$work/pool" --jobs 4
python3 -BS stress/check_windows.py --out "$work/windows" --jobs 4
python3 -BS bench.py --build-only sm_75 --out "$work/build"
```

All build and test outputs stay outside the source checkout. A CUDA toolkit is needed for the final command. Hardware benchmarks do not confer production qualification.
