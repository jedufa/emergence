# CPU cost per site update and quality check

Run serially from the repository root in fresh external directories.

```sh
python3 -BS -m examples.research.duet.d4.layout_cost "$WORK/cost/main" --mode main
python3 -BS -m examples.research.duet.d4.layout_cost "$WORK/cost/alt" --mode alt
python3 -BS -m examples.research.duet.d4.layout_cost "$WORK/cost/main" --verify
```

The two builds should print the same checksum of probe signatures, total
stock and count of positive risk predicates at equal `--ticks`. Timing
is machine dependent. Use `--ticks 128` for smoke checks. The default is
1,024 ticks. Verification rechecks the CSV, receipt and summary without
building, timing or touching campaign data.

## Controlled workload

One worker, one synthetic W32 row and no organisms. The RNG inputs reuse
archived calibration values 3957669562 and field `0xd4ca1000`. No world is
founded. Each trial resets the row and uses the same absolute ticks centered
on 57,600. Every tick invokes native `update_site` for all 1,024 sites
with terrain `i % 4`, stock `(i+t) % 64` and waste `(i+t) % 128`. A separate
loop calls `spoiled` for 256 distinct sites per tick, indexed by
`(73*j + 31*t) % 1024`. Pressure rises from 144 to 384 at the challenge.
Timing includes address arithmetic, stock and waste writes and summation.
It excludes construction, verification, reporting, controllers and observers.
These measurements isolate marginal access costs. They cannot establish
whole-world throughput, field prevalence, CUDA costs or statistical power.

| Arm | Quality and renewal |
| --- | --- |
| baseline, slow | Native interleaved quality, with all D4 switches off or only slower renewal |
| hidden, seasons | Stationary hidden quality alone or 64-tick growth seasons alone |
| fixed, seasonal_fixed | Hidden plus slower renewal, fixed or with 64-tick seasons for both fields |
| table_fixed | Same as fixed through the identity table from `structure.cpp` |
| scattered, rotating, rotating_scattered | Same ecology as fixed with each nonzero layout from `structure.cpp`, eight ticks per rotation step |
| both17, both17_seasonal | Rotating scattered layout with 17 ticks per step, without or with 64-tick seasons |

`fixed` uses the direct production path from `world.cpp`. The table control
separates the additional address lookup from motion. During warm-up the
native layout constructor checks patch multiplicity and cycles. The Python
audit independently reconstructs the shuffle, ring addresses, exact hazard
ranks and resulting stocks at 225 site/tick pairs per arm. Those probes span
step, full-cycle, season and challenge boundaries. The audit also checks
repeat totals and that unrelated switches preserve the corresponding
aggregate. Probes and aggregate checks complement full simulation replay.

## Reporting and storage

One warm-up per arm precedes 12 timed rounds. A Williams square balances
position and immediate predecessor within rounds. Keep every timed trial.
`trials.csv` records process CPU and elapsed nanoseconds per loop.
`summary.json` reports inclusive quartiles [Q1, median, Q3] in ns per access
and quartiles of CPU ratios paired to fixed within round. These describe
repeat dispersion on one machine. CPU time excludes descheduling but shared
cache, frequency and workload can still affect it. Report wall/CPU alongside
results. Compare like builds separately.

`receipt.json` records W32 object sizes on the measured ABI. The native row
and process configuration are separate from the environment. The direct
environment includes the historical risk buffer. `Layout` adds three
reconstructible arrays of 1,024, 256 and 256 integers plus flags, rate,
hazard totals and padding. Address tables are included in the layout size.
The two checkpoint sizes are derived from the exact unsigned array types
in `world.cpp::snapshot_d4`. Only geometry and rate extend the D4 header for
nonzero layouts. The table control has no separate production save format.
These are inline storage and serialized header sizes, excluding temporary
construction buffers, observer history, private controllers and process RSS.

## Observed costs

In the [primary build](data/layout-cost/main/summary.json), a quality
query cost a median 18.24 ns with fixed hidden patches, 25.45 with
identity remapping and 27.64 with both scattering and rotation.
The [alternate build](data/layout-cost/alt/summary.json) measured
22.29, 28.90 and 30.68 ns. At four updates per quality query the
paired median combined CPU cost rose by 6.5% and 3.6% respectively.
Host contention makes wall-time rankings especially unreliable.
All 144 nontiming trial outputs agreed. No organism throughput estimate
follows from this synthetic load.

The remapping object grew from 4,128 to 10,288 bytes per worker.
It includes 6,144 bytes of index arrays. Reconstructing them from the
field key takes eight extra checkpoint bytes for the schedule settings.
A device design could store smaller tables shared by matching fields.
Measure occupancy and bandwidth before considering a GPU campaign.
