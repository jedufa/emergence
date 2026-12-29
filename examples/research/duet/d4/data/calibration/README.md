# Does feedback pay for movement?

The answer is yes in a narrow physical test. In the combined ecology at
risk 384/1024, leaving when stock fell below 40 or a gather lowered energy
left 54 of 64 subjects alive with 22,891 units of energy between them. The
same rule using independent quality for the loss trigger kept 19 alive
with 5,371 units. Of the 64 pairs, 35 survived only with factual feedback,
19 both and 10 neither. The informed rule paid 2,487 units on 692 moves.
This is a net physical opportunity after travel, with no price for the
external computation. Both the observations and the subsequent routes
diverge. This comparison does not isolate a pure information price.

| Policy | Alive at 128 | Energy of living copies | Physical travel cost |
| --- | ---: | ---: | ---: |
| Rest | 60 | 1,800 | 0 |
| Gather | 36 | 6,108 | 0 |
| Gather 24, rest 24 | 36 | 5,312 | 0 |
| Travel every 16 ticks | 16 | 5,152 | 655 |
| Wait for stock | 36 | 6,770 | 0 |
| Leave on loss | 55 | 9,403 | 163 |
| Leave on loss or low stock | 54 | 22,891 | 2,487 |
| Same trigger with sham feedback | 19 | 5,371 | 1,226 |

Rest is an important counterexample. Surviving 128 ticks requires no
intake at all for many subjects. A threshold can also evade the new
depletion rule. Adding slower recovery to hidden quality reduced the
always-gather living balance from 10,831 to 6,108 while leaving the
low-stock plus loss rule unchanged. Ten in-place recoveries from below
32 to at least 40 occurred under waiting, one under periodic rest and
none under constant gathering in this combined panel. Existing interleaved
quality already benefits from feedback. At the same pressure the baseline
gave 12,955 versus 2,212 living energy on the paired loss/stock rules.
With both new rules and 64-tick seasons it was 23,890 versus 5,086.

These are isolated copies of slots 0–63 from one historical origin
3957669562. They are dependent, with no competitors, mates or births.
The 11 reference rules are outside evolutionary code. No conclusion
about an evolved circuit's ability to implement them follows. The
[measurement framework](../../../../../../docs/research/Emergence_EIMF_Design_v1.md)
also calls for an in-architecture witness before interpreting a failure.

[All 11,264 trajectories](trials.csv) · [Totals](summary.csv) ·
[Protocol and columns](../../calibration.py) · [Native driver](../../calibrate.cpp)

Both disposable builds executed 1,077,300 decisions each. Six workers took
8.074 and 13.980 s excluding compilation. The first audit incorrectly
assumed all slots started at their slot index. Inspecting the W32 placement
exception at slot 34 (site 256) fixed that checker. A fresh complete run
reproduced the following raw tape digest in both builds.

| Object | SHA-256 |
| --- | --- |
| Trials | `72f15dc3dfbe3e27f20f33e7229b5e13355a09d716acae89b3488e679e04d8d0` |
| Main transformed source list | `55d9d3290d8828fe711f271330d893219de0669389d34d7055365edc4fbc7e88` |
| Alternate transformed source list | `86aff03c33b43d01caac82ec76cbd7c91f18bd9b9887258e1c73e13498415c65` |
