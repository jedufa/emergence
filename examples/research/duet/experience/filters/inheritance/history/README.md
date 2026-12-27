# One unedited history from tick zero

**One newborn's second memory strand became ancestral to all 792 memory
strands in the 396 survivors.** At the end, 728 strands had kept the
new connection positive through every transmission. Just 253 had kept its
exact original value of +1 throughout.

Run this from the repository root on little-endian Linux with Python 3.10+
and g++ supporting C++20 and `-ftrivial-auto-var-init=pattern`.

```bash
python3 -BS examples/research/duet/experience/filters/inheritance/history/replay.py
```

This uses one CPU and temporary files. No GPU, downloads, packages or
saved population are needed. Add `--out NEW` to keep the recording and
`--check DIR` on a later run to verify it without simulating again.

## What was supplied

World 4082144908 starts with 256 independently drawn policies, 30 energy
each and empty memory strands. The [S2400 experiment](../../../opening/LONG_PLAN.md)
supplies an energy sensor, a six-row memory limit, mutation rules and an
interleaved food schedule. Gathering as well as resting permits mating for
2,400 steps. Only resting permits mating afterward. At 57,600, memory costs
switch from shared to personal and risk increases from 144 to 384 per 1,024.

At that boundary the future food field switches to **4200141096**.
The agents, resources, clock, reproduction key and mutation process
continue unchanged. The original field ended in extinction at 58,763.
This is the first success in the [ordered panel](../UNEDITED.md) of 512
new fields on one population. [All 488 failures and 24 successes](../data/unedited.csv)
remain available under `intact`. This selected example documents transmission.
It cannot establish that the change alone caused survival.

## The birth at 57,601

The fifth newborn on that step, **171459**, inherited memory copies
170573.1 and 170807.0. The number after the dot counts from zero. Both
trace back to the empty strand 47.0 through 327 and 320 transmissions.
Only one of the 104 inherited memory alleles changed. At position 45 on
copy 1, the mutation draw 2655714307 gave remainder 3 modulo 1,024,
below the threshold of 8. The direction bit was positive. The resulting
0 → +1 connected row 0 to row 3.

Let A, B and C be the newest, second and third energy readings.
The two inherited strands together would have given row 3 the expression
C−2B before clipping. The new connection added B, leaving **C−B**.
Row 2 kept **A−B**. Both rows favor rest over gathering for positive
values. Three agents already expressed this pair at entry.

The child passed its positive connection to five of its eight direct
offspring. The first transfer was at 57,609. By 58,005 the child was dead.
At 58,411 everyone alive had it in their family tree. The population fell
to 12 before every memory strand traced to copy 1 at 59,466.

| Completed tick | Alive | In family | Strands via copy 1 | Always positive | Always +1 | Agents with both comparisons |
|---:|---:|---:|---:|---:|---:|---:|
| 57,600 | 512 | 0 | 0 | 0 | 0 | 3 |
| 57,601 | 512 | 1 | 1 | 1 | 1 | 4 |
| 58,411 | 24 | 24 | 19 | 19 | 19 | 15 |
| 59,050 | 12 | 12 | 21 | 20 | 20 | 12 |
| 59,466 | 31 | 31 | 62 | 62 | 62 | 30 |
| 61,200 | 189 | 189 | 378 | 310 | 288 | 159 |
| 64,800 | 273 | 273 | 546 | 539 | 515 | 248 |
| 68,400 | 465 | 465 | 930 | 885 | 645 | 424 |
| 72,000 | 396 | 396 | 792 | 728 | 253 | 359 |

The [300-step timeline](timeline.csv) includes these event dates. Family
includes the child and descent through either parent. Each agent has two
strands. All 359 final agents expressing the pair were among the 389 with
an uninterrupted positive copy. Expression counts describe the wiring,
regardless of which action won. A lost mark never returns.

## What the replay checks

The recorder starts at zero and takes no allele input. Python traces all
1,024 entry strands back through 4,228 distinct transmissions among 171,198
developmental births. It then predicts both strands of all 27,430 challenge
births and checks 3,537,112 recorded allele values. It verifies identities,
ages, strands and hidden values at entry and each reporting boundary.

The [24 development rows](../data/development.csv), opening and entry hashes,
[combined four-window digest](challenge.csv) and final state hash must match
the earlier evidence. The [receipt](receipt.json) gives the full inherited
and newborn strands, the mutation draw and the recording hashes.
