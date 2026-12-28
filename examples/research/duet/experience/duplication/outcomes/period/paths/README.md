# Why four ticks were hard to use

The [period experiment](../README.md) began with the same 96 keys
under each schedule. All 77 populations reaching the challenge were
replayed, including those that died before the end. As the relevant
delay grew, fewer agents had enough rows, fewer of those rows were
connected to a vote at that delay, and fewer observed choices used
that harvest reading.

## Which calculations were present at the switch?

Each row can read the previous value of earlier rows. A direct
harvest observation reaches the first row in one update. To influence
the decision d steps later, a route must traverse d rows, ending at
a row that can favor one action over another. This is different from
recovering the same event from successive energy readings, which
requires one more balance.

| Habitat period | Entrants | Agents | Enough rows | Exact-length path | Nonzero response | One row isolates that harvest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 22 | 11,264 | 9,941 | 8,869 | 8,847 | 2,683 |
| 3 | 28 | 14,336 | 6,782 | 3,428 | 3,399 | 241 |
| 4 | 27 | 13,824 | 3,047 | 862 | 843 | 0 |

All counts after entrants are individual agents in the populations
alive at tick 57,600. Every one of the 77 populations had *some*
individuals with enough rows. Only 11 of the 27 four-phase populations
had even one exact-length path to a motor contrast. This is a more
specific constraint than the six-row ceiling.

* **Exact-length path** propagates connectivity from the direct
  harvest sensor for exactly d updates. The original source column
  called `deep` uses a different threshold and allows either input.
* **Nonzero response** also accounts for opposing contributions
  that cancel. The observer propagated integer coefficients through
  every route and checked them against a unit input sent through
  the real circuit from rest.
* **One row isolates that harvest** requires a voting row with no
  other linear coefficient on any harvest or energy observation.
  A pure row can coexist with other computations. A circuit without
  one can still use mixed values or other information about the same
  event. Clipping can change the effect in a real history, and motor
  scores use signs. These structural counts are descriptive.

## Did actual choices depend on it?

On ordinary sampled decisions in the last 7,200 developmental ticks
we privately repeated the latest harvest in place of the harvest d
steps back. All other inputs, including energy, stayed fixed. The
calculation used the actual site, competing actions and random key.
The native world continued with the original choice.

| Period | Sampled choices | Different readings | Changed winners | Of which gather/rest |
| --- | ---: | ---: | ---: | ---: |
| 2 | 4,269,051 | 1,407,541 | 426,740 (10.00%) | 371,471 |
| 3 | 5,433,076 | 1,597,459 | 129,014 (2.37%) | 115,692 |
| 4 | 5,238,355 | 1,461,818 | 1,533 (0.029%) | 1,324 |

Percentages use every sampled decision. In the three-phase schedule
the six eventual survivors had 120,672 changed choices in 1,164,283
samples (10.36%). The 22 eventual losses had 8,342 in 4,268,793
(0.20%). We grouped these observations by later survival. This use
of the endpoint cannot validate a prospective predictor. The samples
also share individuals and ancestry.

The four-phase survivor illustrates the limitation. Just 41 of
194,040 sampled choices changed, yet all three substitutions eliminated
survival in its original challenge. The earlier sample and the
later challenge differ in risk, prices, reproduction and ancestry.
A rare action effect can still change a population's future.

[Eight replayable decisions](witness/README.md) include a complete
three-step delay and an example that combined four different harvests.
The [vote intervention](../votes/README.md) tests which readouts
the three-phase survivors needed in the original challenge.

## How to verify

[Protocol](PROTOCOL.md) · [Per population](data/roster.csv) ·
[Totals and subgroups](data/summary.csv) · [Alternate records](data/alt.csv)

The driver compared every original result and digest before saving
the extra census. The two-phase count of changed choices also had
to equal the original late action probe exactly. For each period,
the first survivor and first failed entrant were repeated under
alternate build settings. The six reruns matched. A preliminary
build called a non-const population counter through a const reference.
The observer now counts living slots directly and checks that count
against the original census.

```bash
python3 -BS analyze.py
python3 -BS study.py /tmp/duet-paths --jobs 4
python3 -BS study.py /tmp/duet-paths --mode alt --jobs 3
python3 -BS analyze.py --data /tmp/duet-paths --record
cmp data/main.csv /tmp/duet-paths/main.csv
```
