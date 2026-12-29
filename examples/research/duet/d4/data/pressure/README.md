# Two ordered-history populations persisted at both speeds

The [prediction](../../pressure.md) favored permuted over ordered pressure
during development. The result went the other way. At 72,000 ticks,
permuted won zero matched pairs, lost two and tied 510 on occupancy at
**both** challenge speeds. The difference was **−0.390625 percentage
points** across all 512 assigned starts. Ordered exceeded fixed by the
same amount. Permuted tied fixed. Two discordant founders give little
evidence for a general advantage of either ordering.

This exploratory study reuses the first four [expansion blocks](../expansion/README.md).
Reference summaries for two blocks were already visible when the design
was written. Of 512 rotating scattered starts, 101 reached tick 2,400,
86 reached 4,800 and 85 reached the fork at 8,448. All 427 early losses
remain in each comparison. The same 85 populations reached challenge
entry at 57,600 in every history. Conditioning on those entrants gives
2/85 joint successes under ordered pressure and zero in both other histories.

## What transferred

Challenge pressure rose to 384, mutation froze and billing became individual.
Each intact copy continued at eight ticks per rank or switched to sixteen,
a speed withheld during development on this field. At tick 69,888 both
speeds had presented every rank for 48 ticks per site. The last 2,112
ticks differed in exposure. Occupied starts were identical at those two
checkpoints in each arm. All counts below use 512 assignments.

| History | Intact 8 | Intact 16 | Intact at both | Latest only 8 | Latest only 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 0 | 0 | 0 | 0 | 0 |
| Ordered | 2 | 2 | 2 | 0 | 0 |
| Permuted | 1 | 0 | 0 | 0 | 1 |

Rebuilding private scores from the newest observation changed at least one
score vector in 84 of 85 entrants in each comparison. This can leave the
chosen action unchanged. Among the 510 intact and latest-only pairs
that entered challenge, latest-only caused five occupancy losses and
one rescue on four starts.

- Both ordered successes ([b03](b03/challenges.csv) and [b04](b04/challenges.csv))
  failed within 711 ticks under latest-only at both speeds. Every terminal
  occupant in the four intact copies carried the [wide directional
  subtraction](../../expansion/GENERALIZE.md). Only one start had the
  narrow form among terminal occupants.
- The [permuted eight-tick success](b04/challenges.csv) lost occupancy
  under latest-only. Its intact population went from 32 wide carriers
  [at entry](b04/development.csv) to zero among 485 terminal occupants.
  At sixteen ticks a **different** [permuted start](b02/challenges.csv)
  went from extinction to 426 occupants under latest-only.

No individual present at challenge entry survived to the end of any
copy. The two ordered successes show population persistence across
speeds on one field per founder. Births, selection and position could
all contribute. The intervention affects the whole private readout.
It cannot establish that a specific circuit caused transfer, that an
individual learned, or that performance generalizes to a new field.

## Physical exposure and turnover

Each varied history used eleven cycles at 96, eleven at 192 and two
at 144. Each 2,048-tick cycle traversed every rank. Ordered and permuted
therefore matched planned hazardous time at each site. Fixed at 144
matched the mean threshold. Only 37 of 512 finite fields also matched
the varied hazardous site count integrated over time.

The table covers the 85 settled populations from the fork to entry.
Each history scheduled 4,278,190,080 site-ticks. Observed exposure
counts decisions on hazardous sites before acting. Population size,
movement and deaths affect these counts. Signed food is intake less
harmful consumption, before processing and other costs. Carrier counts
are populations with at least one matching individual at entry.

| History | Planned hazardous site-ticks | Hazardous decisions / all decisions | Signed food | Births | Narrow / wide |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 545,783,808 | 271,522,749 / 2,136,727,032 (12.707%) | 1,556,897,577 | 12,785,206 | 7 / 9 |
| Ordered | 553,353,216 | 270,862,825 / 2,116,224,154 (12.799%) | 1,550,706,714 | 12,747,412 | 10 / 13 |
| Permuted | 553,353,216 | 269,279,525 / 2,107,695,732 (12.776%) | 1,551,113,397 | 12,631,296 | 5 / 11 |

No member of the settlement populations remained at entry. As a secondary
measure, count intact challenge ticks up to 14,400, assigning zero to
no entry. Permuted minus ordered averaged −32.52 ticks at eight and
−41.84 at sixteen across all starts. Among entrants the differences were
−195.91 and −252.00 ticks. At eight the permuted copies actually lasted
longer in 43 of 85 pairs, illustrating how a few long runs move the mean.

## Reproduce the analysis

The [driver and native program](https://github.com/jedufa/emergence/tree/5049b2b0c6269d4ea623a7dff482f0c283c223c1/examples/research/duet/d4)
match the source hashes in all four receipts. Each block contains
`settlement.csv`, cumulative `development.csv`, challenge-only
`challenges.csv`, `receipt.json` and `audit.json`. The 6,144 challenge
rows include 1,020 observed copies and 5,124 no-entry records.
[Pooled counts](pooled.json) count shared execution once in
`physical_ticks`. [Supplementary comparisons](analysis.json) subtract
settlement from development and separate all starts from shared entrants.

From the repository root, [the archive test](../../test_pressure_archive.py)
reconstructs the reference blocks from public [group one](../expansion/g1/worlds/index.json),
checks every fixed eight-tick replay against its original hashes and
physical counts, compares native and independently decoded carrier
counts, checks planned exposure per field and recomputes both reports.
It launches no worlds.

```sh
python3 -BS -m unittest examples.research.duet.d4.test_pressure_archive
```
