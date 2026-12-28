# CPU D5-C disk recovery

The [fixture plan](PLAN.md) extends the [in-memory check](../continuity/README.md)
to process loss on one historical [CPU recurrence route](../../../experience/duplication/recurrence/README.md).
The [source panel](../../../experience/duplication/recurrence/data/panel.csv)
determines the fixtures and supplies independent archival checks. The 16 living
keys were deliberately selected for coverage. The separate first panel row
covers an early extinction. No new origins were sampled.

## Results

All **96 forced restarts passed** across both builds, three joins per
living key per build. The [receipts](results.json) store one row per
historical origin after requiring equality across builds. The checks
covered 24,227 next-tick decisions per build and identical ordered records
for all 2,711,151 births over the 17 histories, counted once each.

| Join | Completed tick | What the 16 living histories contained |
| --- | --- | --- |
| Newborn | 4,800 for 15 keys and 7,200 for one | 50 newborns in total, one to six in each world |
| Active memory | 55,200 | 9 to 300 living agents per world met the feedback criterion |
| Pressure change | 57,600 | 512 living agents in each world |

The early loss, 2936001787, ended at tick 655 without a restart or any
challenge ticks. Of the 16 challenge entrants, 15 went extinct during
the challenge and 2937091394 finished with 487 living agents. All outcomes
match the archive. They say nothing about the frequency of survival in an
unselected population.

As an independent spot check, direct reads of the native world row for
2936040504 in the main build and 2936023911 in the alternate build
matched the recorded live slots, UIDs, occupancy, ages and parentage
at all three joins. The SHA-256 values of these six images also match
the retained receipt.

## Protocol

Each native build runs the historical control continuously and also starts an
independent copy from the same origin. The copy stops at three completed
development blocks.

1. The last tick of the first qualifying block has a live newborn with a
   fresh trace.
2. At 55,200 ticks the population includes at least one agent with seven
   prior observations and a nonzero state on a row with self-feedback.
3. At 57,600 ticks the next operation changes pressure from 144 to 384,
   freezes mutation and switches off pooled fees for the normal challenge.

At each stop the worker closes a binary image and waits. The supervisor
wraps the image with the origin, stage, version, transformed-source digest,
executable digest and SHA-256 integrity check. It syncs the file, atomically
renames it, syncs the containing directory, removes the raw image, sends
SIGKILL and verifies the exit signal. A newly launched worker receives the
validated image from disk over standard input. It creates storage with
the fixed route configuration and restores before advancing a single tick.
The previous worker's memory and control outputs are never inputs.

The loader rejects an incorrect version, source, executable, origin, stage,
schedule or checksum. Tests damage and truncate a real save for each living
fixture, substitute wrong identities, and separately exercise a failed
rename. This is a local, trusted, same-build format. The checksum detects
accidental damage. The native worker is an internal component and assumes
the supervisor has checked the input.

## What must agree

- Every join image must match the uninterrupted control byte for byte,
  including immediately after decoding and re-encoding. An endpoint image
  is compared even when the last agent died. Dead worlds get no restart.
- The image contains the native world row including agents, ancestry,
  ecology, policy, counter RNG key and absolute tick. It carries the UID
  map, both strands and silent loci, hidden vectors, prior activations and
  observations, costs, lineage markers, audit counters and elapsed budgets.
  The source-pinned schedule restores the habitat from the seed and the
  remaining budget from the completed block count. The expression rule
  regenerates circuit edges and units from the strands. One-tick scratch
  buffers and file handles are disposable at these boundaries.
- The first real tick after each join must agree in its native stream key
  and, per pre-transition UID and slot, interleaved habitat draw, action,
  intake and fee. The habitat draw is reconstructed at the same address
  as the historical route. The ordered birth transcript records completed
  tick, slot, child UID and both parents. It must match across process
  boundaries including births during the challenge.
- The first 512 ticks, challenge entry and endpoint must reproduce the
  archived frame hashes and both private-history hashes. The runner also
  checks archived counts for ticks, decisions, births, fees, development
  replays and terminal population. It requires identical receipts from
  both native builds apart from their different source fingerprints.

## Reproduction

Run from the repository root with a private writable disk directory
outside the checkout. The command uses at most two native jobs. Use
`--smoke` for the early loss and first living fixture. The default checks
the entire recorded result. The separate unit tests need no native build.

```sh
python3 -BS -m examples.research.duet.autopilot.lifetime.durable.run --work /path/to/disk
python3 -BS -m unittest examples.research.duet.autopilot.lifetime.durable.test_durable
```

The runner removes its temporary checkpoints after comparison. It retains
compact receipts only. This exercise covers worker loss after a completed
save on a little-endian Linux CPU host with 64-bit `long`. Mid-tick restart,
machine failure, migration across builds, long-term checkpoint retention,
GPU recovery and cumulative adaptation remain separate questions.
