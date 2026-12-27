# A longer opportunity to acquire an energy comparison

**With ongoing mutation, 78 of 96 populations survived a harsh 7,200-tick transfer after 57,600 source ticks. Only 8 survived when transferred after 14,400 source ticks.** All eight earlier successes still succeeded at the later checkpoint. All 96 sources lived through both checkpoints. The improvement therefore occurred within the same set of origins.

The [prospective plan](PLAN.md) and runner were frozen at `a41aafbca39609b9b056ca3485a9868106fc2680`. We ran all 96 fresh pairs. Every primary founder and child began with 30 energy and needed 60 to mate. A birth cost 15 per parent. Source circuits began with zero weights and zero state. They received **one raw ending-energy reading** per completed tick. We supplied a native gather cutoff of 64, two units with evolvable rank, and a motor readout that clips each unit to its sign. Source risk was 144/1,024, transfer risk 384/1,024. Full-genome transfers carried no hidden state.

## What changed?

The circuit can evolve a unit carrying the difference between successive levels, up to sign and clipping. The table counts genotypes with that algebraic structure among living agents. Percentages are medians of 96 population fractions. The two transfer columns count living hosts at tick 7,200. Blank cells were never challenged.

| Source ticks | Median with comparison | Origins with a majority | Ongoing | Mutation frozen |
| ---: | ---: | ---: | ---: | ---: |
| 2,400 | 0.0% | 0 | | |
| 14,400 | 3.5% | 11 | 8 | 10 |
| 28,800 | 65.7% | 51 | | |
| 43,200 | 93.6% | 67 | | |
| 57,600 | 96.5% | 76 | 78 | 79 |

At the last checkpoint all 76 origins with a majority carrying this structure survived the ongoing transfer. Two of the other 20 survived too. This association is descriptive. The matched interventions below test the role of the older reading in a transferred population. The training period also changed other genes and population composition.

## Did families actually pay?

Of 24,576 original source founders, 13,306 became parents. They earned a mean 35.8 net units before their first payment. Of 18,832 children with two original founders as parents, 10,051 became parents. Across source windows, 7,764,140 distinct children were born and reproduced within the same 2,400-tick window. In the final ongoing transfers 724,810 did so within one of the two host windows. The minimum net gain at first payment was 30 throughout. These counts omit agents first breeding across a window boundary. Subsequent births can use retained balances.

## Did the older reading matter?

At the last checkpoint every arm had 96 matched hosts. The early breeder column counts worlds where at least one child was born and became a parent in the first 1,800 ticks. The late column counts distinct children born and becoming parents in the following 5,400 ticks. A population can produce late breeders and still go extinct.

| Arm | Early breeding worlds | Alive at 1,800 | Alive at 7,200 | Late breeders |
| --- | ---: | ---: | ---: | ---: |
| Ongoing | 96 | 78 | 78 | 585,563 |
| Ongoing, duplicate current | 94 | 0 | 0 | 0 |
| Ongoing, disconnect | 95 | 0 | 0 | 0 |
| Ongoing, suppress comparison | 94 | 0 | 0 | 0 |
| Frozen intact | 96 | 81 | 79 | 576,199 |
| Frozen, duplicate current | 93 | 0 | 0 | 0 |
| Frozen, disconnect | 95 | 0 | 0 | 0 |
| Frozen, suppress comparison | 93 | 0 | 0 | 0 |
| Frozen, keep comparison | 96 | 81 | 79 | 576,199 |
| Frozen, native founder reserves | 96 | 82 | 82 | 594,298 |

The controls overlap by construction. A pure delay or same-sign sum of positive energy levels has constant sign after two readings. Only an opposing sum can change motor sign when the previous positive reading is replaced by the latest. Thus suppressing comparison channels gives the same motor scores as duplicating the current reading everywhere. Preserving those channels gives intact scores. We verified equality of every reported demographic, genetic and payment field for these equivalent pairs. They provide a consistency check, with no independent replication. Disconnecting all links can also affect constant outputs.

Frozen late transfers supplied 1,804,180 eligible paired decisions in 81 worlds. Holding current balance, observed inputs, earlier state and action randomness fixed, 1,599,914 chose gather only after a positive harvest and eight only after a negative one. None of the 1,801,331 sampled comparison channels disagreed with the signed difference. These probes are conditional on two readings and a feasible alternative harvest, among agents still alive. The disconnected early transfers had no sign-dependent choices in 62,551 eligible probes. All died before the late window.

## Prespecified effects

All ten adjusted lower limits exceed zero. Intervals use the same 20,000 paired origin resamples with two-sided Bonferroni limits over ten contrasts. Survival and choice differences are in percentage points. Breeder differences are means per origin, including zeros. The broad controls take the larger breeder count under duplication and disconnection within each origin. Choice averages each origin's signed preference fraction, assigning zero to the 15 origins without late probes.

| Effect | Mean | Family interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| Ongoing survival above half | +31.25 | 19.79 to 41.67 | 78 / 0 / 18 |
| Ongoing breeders over broad controls | +6,100 | 5,204 to 6,863 | 78 / 18 / 0 |
| Ongoing breeders over suppression | +6,100 | 5,204 to 6,863 | 78 / 18 / 0 |
| Frozen survival above half | +32.29 | 20.83 to 41.67 | 79 / 0 / 17 |
| Frozen breeders over broad controls | +6,002 | 5,133 to 6,751 | 80 / 16 / 0 |
| Frozen breeders over suppression | +6,002 | 5,133 to 6,751 | 80 / 16 / 0 |
| Keep comparison over broad controls | +6,002 | 5,133 to 6,751 | 80 / 16 / 0 |
| Gather preference after gains | +74.39 | 64.44 to 82.68 | 81 / 15 / 0 |
| Ongoing survival gain with duration | +72.92 | 59.38 to 85.42 | 70 / 26 / 0 |
| Frozen survival gain with duration | +71.88 | 58.33 to 84.38 | 69 / 27 / 0 |

This supports a narrow conclusion. A heritable response to successive energy levels arose from a blank circuit and became important to family persistence after transfer. The architecture strongly favors this particular comparison, and the native controller already gathers. The experiment leaves open whether a less constrained controller would discover the same strategy or whether these populations would persist beyond the tested horizon.

## Reproduce

From this directory, with a new output file, run

```sh
python3 study.py fresh.csv --jobs 3 > effects.csv
python3 audit.py fresh.csv effects.csv > summary.csv
python3 study.py fresh.csv --score-only | cmp - effects.csv
```

The independent reader checked all 4,608 rows and recomputed every contrast and interval. The rescore matched byte for byte. Eleven focused tests passed, including sign clipping, dead donor accounting and agreement between instrumented and ordinary runs. From the repository root run `python3 -m pytest -q examples/research/duet/experience/independent/test_independent.py`.

Raw data SHA-256 `f8f13d0673401240884002e2a6c18254191c36ecd663fe9f10ac4debb730bec7`.
