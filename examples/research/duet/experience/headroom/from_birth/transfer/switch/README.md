# Changing the price at the risk increase

Only two of the 64 starting keys survived exclusively when storage
was cheaper throughout. For the other 62 keys, switching the price
at the risk increase left intact survival unchanged within each
developmental history. **None of the eight planned tests passed.**

The [transfer experiment](../README.md) found more agents with deep
memory paths when storage cost less. To distinguish an effect during
development from an effect after risk rose, we repeated all 64 pairs
of histories and changed the charge on private copies at 57,600.
A standard charge costs one energy unit with probability expressed
width / 128. Half price changes the denominator to 256. The prepared
foragers, supplied clock, seven-tick signal and growth rule stayed
the same. The same 64 keys enter each row.

| Development price | Challenge price | Intact survivors | Replace 6 | Replace 7 | Replace 8 | Specific successes |
|---|---|---:|---:|---:|---:|---:|
| Half | Half | 7 | 8 | 0 | 7 | 5 |
| Half | Standard | 5 | 6 | 0 | 6 | 4 |
| Standard | Half | 4 | 3 | 0 | 4 | 3 |
| Standard | Standard | 4 | 3 | 0 | 4 | 3 |

The [summary](data/summary.csv) counts survival to 72,000. Each
replacement substitutes a separately keyed fair sign only when scoring.
Specific success requires survival intact and with both neighboring signs
replaced separately, and extinction with sign seven replaced.

## Which changes mattered?

The [four-way patterns](data/patterns.csv) make the pairing visible.

* 54 starting keys failed at every combination and one survived all four.
* Four survived only after cheaper development at either challenge price.
  Three survived only after standard development, also at either price.
* The two remaining keys were [3921264903 and 3924664139](data/pairs.csv).
  Both survived exclusively at half price throughout.

We compared prices in one period while holding the other fixed.
The [plan](PLAN.md) called for exact two-sided sign tests of both
intact survival and actual challenge duration, dropping ties and
multiplying each p by eight. The [smallest adjusted p](data/tests.csv)
was 0.344 for duration with a cheaper challenge. Cheaper development
gave 40 longer runs, 23 shorter runs and one tie in that comparison.
None of the four survival contrasts or four duration contrasts met
the 0.05 threshold. This leaves both timing effects unresolved.
[Excluding the reused key](../OVERLAP_PLAN.md) gave the same eight
[decisions on 63 pairs](sensitivity/tests.csv).

## Did the price change affect what agents could do immediately?

We checked the first high-risk decision on disposable copies of both
developmental histories per key. All 65,489 living slots chose the
same action at either price and agreed with the pre-payment calculation.
Standard pricing charged 1,523 slots and cheaper pricing charged 777,
all of them among those 1,523. In 126 of 128 histories, at least one
first-step payment differed. The [per-slot checks](data/first.csv) and
[replay receipts](data/replays.csv) document the distinction between
paying less now and being able to act differently later.

Over the full intact challenge after standard development, the lower
price reduced total charges from 1,800,678 to 899,002. The same four
populations survived in either case. Mutation and selection continued
during the challenge. A price effect at that stage could include
further evolution as well as an immediate change in expenditure.

The two original same-price combinations were reproduced exactly
through all 40 recorded windows on all 128 histories. Only the two
changed-price treatments added new futures. The [reproduction guide](../REPLAY.md)
covers the repeated records, the independent calculation and the
first-action controls.
