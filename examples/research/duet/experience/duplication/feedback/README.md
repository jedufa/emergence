# The timing and personal meaning of an outcome mattered

**57 of 256 populations survived when an extra sensor reported the
agent's own signed harvest. Two survived with energy alone.** All
55 discordant pairs favored signed intake. Giving agents only the
magnitude produced four survivors. Keeping each magnitude and
rotating the signs between agents produced two.

These are CPU experiments with the same keys as the
[duplication comparison](../relative/README.md). Every population
began with 256 random policies and empty additional memory. A
previously inactive rank allele on each row now contributes a second
signed coefficient. The reading is delivered to the same agent after
its action and before its next choice. Newborns get no parental history.
Giving an agent a direct observation of an outcome is a substantial
change to the problem. The [protocol](PROTOCOL.md) specifies how it
differs from an energy balance. No future information, preferred
action, delay or reward for using memory was supplied.

## All assigned starts

| Available information | At 2,400 | At 57,600 | Intact at 72,000 | Repeat third energy | Silence extra input | Repeat second extra reading |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Energy only | 75 | 60 | 2 | 0 | — | — |
| Plus action effort | 75 | 62 | 15 | 9 | 8 | 8 |
| Plus unsigned amount | 75 | 62 | 4 | 1 | 2 | 2 |
| Plus signed intake | 75 | 64 | 57 | 55 | 3 | 0 |
| Plus shuffled signs | 75 | 61 | 2 | 0 | 3 | 3 |

The last four columns are separate continuations from the same
population at 57,600 in each arm. Mutation stops, mating continues
and all actual history updates remain in force. Repeating the third
energy means using the second balance in its place for scoring.
Repeating the second extra reading uses the newest one for scoring.
A surviving population has at least one agent at the end of 14,400
high-risk ticks. The 57/64 fraction describes entrants. The planned
test uses all 256, including 192 losses before the challenge for this
arm.

## Specificity and interpretation

* The extra signed reading helped relative to energy (55 wins,
  zero losses), effort (45/3), amount (54/1) and shuffle (55/0).
  Within this arm, normal scoring beat silencing the sensor (54/0)
  and replacing its second reading (57/0). All six adjusted p-values
  were below 0.000001. The third energy replacement (2/0) was
  inconclusive, adjusted p = 1. See all [seven tests](data/tests.csv).
* At the switch, 29,952 of 32,768 agents in the signed arm had a
  nonzero extra sensor coefficient. 6,895 were at the six-row cap.
  Across 12,418,901 sampled late decisions, private replacement of
  the second extra observation changed 1,212,899 winners. Those
  observations share ancestry and are descriptive only.
* A site has two alternating risk streams. An agent staying there
  can use a result two steps back to inform its current choice.
  The signed reading can mark that event even when personal balance
  is also affected by fees or reproduction. This experiment supplies
  a useful measurement. It does not show that the engine requires
  a signed harvest receptor to evolve memory.
* The rotation kept all nonzero harvest magnitudes in their original
  slots and the tick's number of positive outcomes fixed. It changed
  82,461,198 signs out of 345,721,864 nonzero developmental harvests.
  A singleton kept its sign and some shifts mapped like to like.
  Global conditions can still carry information. The rotation also
  includes agents that died before recording their next state.
* Early establishment remained a separate problem. No arm here had
  more than 75 populations alive at 2,400. No additional energetic
  price was charged for an active sensor. A costed receptor could
  give different results.

## Does this depend on the clock?

The [timing replay](timing/README.md) on the first eight entrants
found that the useful delay shifted when the environment changed
from two streams to three or four. These delays were imposed by
the experimenter in scoring. None of those populations survived
when the food risk was redrawn independently each tick.

## Reproduction

The [1,024 new records](data/panel.csv) account for **18,317,721**
executed ticks in development and the four challenge branches.
The energy-only reference reuses the physical-copy records. Alternate
builds repeat 20 sensor assignments and separately check the paired
energy-only anchors. The two control CSVs use the silence columns for
the historical marker-removal comparison only. The main panel uses
those columns for sensor silencing. Each entry and continuation
carries an auxiliary hash of the most recent six observations per
living agent alongside the ordinary snapshot digest. The historical
prefix digest does not include that auxiliary buffer.

Run from this directory. The first command checks retained evidence
without simulation. The [stress test](stress.json) covers all five
input laws and ring-buffer boundaries, with 282,240 synthetic
replays and 9,246,415 live score comparisons in each build.

```bash
python3 -BS analyze.py
python3 -BS stress.py
python3 -BS run.py /tmp/duet-sense --jobs 4
python3 -BS run.py /tmp/duet-sense --mode alt --jobs 4
python3 -BS analyze.py --data /tmp/duet-sense --record
cmp data/panel.csv /tmp/duet-sense/panel.csv
```
