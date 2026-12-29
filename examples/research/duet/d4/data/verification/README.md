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
