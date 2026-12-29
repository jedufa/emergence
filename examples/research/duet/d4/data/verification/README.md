# Model and continuation checks

[Native checks](../../checks.cpp) in each CPU build passed 73,728
site/clock comparisons, 57,344 native site update ledgers and 96 harvest
checks. Independent arithmetic reconstructs impact loss, growth, waste,
capacity clipping, bite size, energy and spillover. Deliberately changing
the growth boundary, patch width or impact loss in temporary test sources
caused the expected assertion failures.

[The end-to-end check](../../verify.py) reproduced all five archived
frames and totals for a tick-655 extinction and a tick-72,000 survivor
under disabled D4 rules. The two builds compile the same serial model
with separate native mating-predicate implementations and optimization
flags. This is cross-build verification of the same ecology implementation.

[Three trajectories](verification.csv) matched including all final
records. The living baseline and the combined seasonal world restarted
after tick 4,800 and after tick 57,600, in separate processes, in each
build. All eight reloaded images, terminal counters and final histories
matched uninterrupted execution. The seasonal case resumed before its
first switch and finished with 161 occupants. A wrong founder, wrong
binary and one flipped payload bit were rejected at every tested join.

The supported disk format is local, little endian, build-bound and
restricted to completed saves. The durable codec persists the native
world, controller strands, private vectors, recent histories, genealogy,
fees and observer data. D4 adds its own configuration and observer state.
Current epoch follows from absolute time and the field key. Reconstructed
expressed traits and scratch values are checked on continuation. Prefix
evidence remains with the parent. Arbitrary-tick, mid-write and
cross-binary migration are outside these tests.

## Independent rebuilds of a changed schedule

The historical compiler embedded temporary paths in native assertion
messages. The 16 expansion builds therefore have per-run binary hashes
despite identical sources. Their original executable and seals remain
paired. The [updated builder](../../build.py) compiles in an isolated
process using relative paths, retaining the shared historical builder.
No compatibility check has been relaxed.

[Two builds in different directories](rebuild/receipt.json) produced
the same binary and dependency hashes. The third, using the alternate
implementation and flags, differed and could not open either primary
seal. Reusing the pilot founder 1130280209, development pressure drops
from 144 to zero in block 24. Challenge pressure stays zero. All four
[trajectories](rebuild/results.csv) matched through 72,000 ticks,
35,890,323 decisions and 211,661 births. These are one start and three
verifications. The first run also matched the earlier absolute-path
build's complete report. The supported compatibility condition is
identical build and source fingerprints. The result is specific to the
tested host toolchain. Do not mix builds or modify a running study.

From the repository root, replay independently in a new directory.

```sh
work=$(mktemp -d)
python3 -BS -m examples.research.duet.d4.rebuild "$work/rebuild"
cmp examples/research/duet/d4/data/verification/rebuild/results.csv "$work/rebuild/results.csv"
```

The [later build receipt](rebuild/parents-build.json) records an
independent repeat after extending the build wrapper at 595e3fa for
the [single-subject assay](../../parents.md). Only the wrapper digest
changed. The three model dependencies and binary hashes, all four
full results and the rejection of a mismatched seal were unchanged.
