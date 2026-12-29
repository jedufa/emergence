# Does delaying resistance help a population compete?

[Plan](../PARENT.md) · [Terminal counts](terminal.csv) · [Summary](results.json)

**Occasional misleading payments reversed both competitive effects.**
With the same slow rate of underlying change, delaying resistance helped
the child against its parent when payments were reliable. With a one in
eight payment reversal it hurt. Reaching resistance after a second gain
helped only in the noisy environment. The direction of each of the six
comparisons agrees with [individual energy outcomes](../parent.json).

The table gives mean focal minus rival occupancy out of 256 slots.
The identical column compares two labels on the same child genotype.
Subtracting those paired label differences leaves all six signs unchanged.

| Environment | Parent | Second gain removed | Identical |
|---|---:|---:|---:|
| Slow | +75.30 | −118.27 | −1.51 |
| Exposed | −110.92 | +191.64 | −4.85 |
| Matched | +239.53 | −243.44 | −14.06 |

In the exposed environment, the child outnumbered its parent in
50 of 256 arenas, tied once and trailed in 205. Only the child label
remained in four, only the parent in 41 and both in 211. Against
the second-gain removal, the child led in 240 arenas and trailed in
16. The child alone remained in 102 and both persisted in 154.
None of the 2,304 populations emptied. Both builds agreed on every
terminal record over 4,828,340,304 decisions per build.

## What changed

The focal genotype is the sampled exposed child from pool 12000009.
Its first successful gather in state zero writes 2. A further gain
from state 2 writes 6. The actual parent writes 6 on the first gain.
The other rival keeps writing 2 on the second gain. Each change from
the child flips one bit. A third pairing gives both labels the child
genotype to measure how much the labels can diverge by chance.

Each arena starts 128 newborns of each label at 64 energy, state zero
and no pending wait. A separate shuffle randomizes their slots. Both
labels inherit the same birth, replacement and energy rules. Labels
are invisible to decisions and slot competition. Offspring copy the
genotype and label and receive a new private sign. Mutation is off.

Each of 256 IDs (49,120,294 through 49,120,549) supplies the same
starting slots and random streams to all nine comparisons. Later
draws can reach different cells as populations diverge. In the slow
and exposed environments the underlying sign flips with probability
16/512 per offer. In the exposed environment one in eight payments
also reverses independently. In the matched environment the sign
flips with probability 121/512 and payments always follow it.

We count focal cells minus rival cells at tick 8,192. An empty arena
or a tied count contributes zero. Fixed means only one label is left,
at any occupancy. The summary gives all differences paired by ID.
The 2,304 rows represent 256 matched starts. These selected genotypes
compete at equal initial frequency. This cannot tell us whether a
single mutant would spread in its original diverse colony.

## Reproduce

From the checkout root, use the commands below. The first runs the
full competition and requires byte equality between the original
O3 decision logic and alternate O2 split implementation. The second
checks the saved rows, life counts, energy and summary offline.

```sh
study=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.confidence.richer.arena
python3 -BS -m "$study.generate" --workers 2
python3 -BS -m "$study.report"
python3 -BS -m unittest "$study.test_arena"
```
