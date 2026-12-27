# Same decisions in the parents, different decisions in the children

**Ordinary inheritance alone can break equivalence between two
encodings of the same controller.** With new mutations in the added
memory turned off, the first different decision on every field came
from a child whose parents contributed strands using different sign
conventions. This happened within ten ticks of the one-time edits.
All nine populations in both conditions still survived.

The [plan](PLAN.md) follows the earlier [IR and invert study](../RUN.md).
It uses one selected population on nine familiar fields. IR edits the
interval and reverses the companion's motor coefficients. The local
alternative changes the internal sign convention for unit 1 only in
the 191 joint carriers. Its entry genomes matched invert exactly.
The global alternative changes that convention in everyone.

## What breaks the equivalence?

Negate the sensor and incoming connection of unit 1. Its value negates
because clipping is symmetric. Negate its motor weights and all forward
connections leaving it and every contribution is restored. This argument
works even during infancy or clipping. It also works after inheritance
if every copy uses the same convention and mutations are absent.

But a child receives one strand from each parent. When just one is
recoded, adding the two alleles at a locus can now turn reinforcement
into cancellation. This can change the child's decisions from its first
few readings. The test stops changes to extra memory and its size
controls only. Native policy mutation, mating and selection continue.

| Mutation of extra memory | Recoding relative to IR | Fields with different decisions | First difference in a mixed child | Alive at 72,000 |
|---|---|---:|---:|---:|
| Off | Local | 9/9 | 9/9 | 9/9 |
| Off | Global | 0/9 | — | 9/9 |
| Ordinary | Local | 9/9 | 4/9 | 8/9 |
| Ordinary | Global | 9/9 | 0/9 | 8/9 |
| Reflected point steps | Global | 0/9 | — | 9/9 |

IR itself survived all nine fields under both mutation settings. The
global control with memory mutation off matched all **56,691,897**
chosen actions in fixed IR. Pairing mutations by reversing the point
step direction at the recoded sites matched all **51,344,220** chosen
actions in ordinary IR. Both controls also matched all 36 measurement
rows each, terminal native bytes and the terminal living memory
strands and hidden values after undoing the global sign transformation.

Pairing the *same signed step* instead can strengthen an allele in
one population while weakening its equivalent in the other. The
difference concerns how draws are paired across trajectories. These
observations do not establish that one convention has higher expected
fitness. Local and global ordinary runs lost **different** fields.
Local failed on 4060020397 at 65,264. Global failed on 4060050976 at
60,318. See [every endpoint](episodes.csv).

## Two decisions on the original field

After observing the [first differences](audit.csv), we replayed the
first 32 challenge ticks. For each of the 27 divergences we checked
the entire native state before payment, the individual's recorded
balances, the two selected actions and the seven memory scores.
The native states and histories matched across each pair. The
[observations](choices.csv) contain all 54 sides of these comparisons.

* **Mixing alone.** At 57,609 agent 171477, with just one reading
  of 30, gathered under IR and rested under local recoding. It received
  copy 0 of agent 170421, recoded, and copy 1 of 170704, unchanged.
  The memory contribution to rest minus gather changed from −96
  to +96. Undoing the sign convention separately on each transmitted
  copy recovered IR's exact alleles. Across all nine fields the first
  switched child had only one or two readings. The difference arose
  before that child could have three genuine balances to compare.
* **A point step.** With ordinary mutation, agent 171456 instead made
  the first differing choice at 57,605. Both strands came from recoded
  parents. After aligning signs, there was exactly one different locus,
  unit 1's weight for action 6. The same +1 step took +1 to +2 in IR
  and −1 to 0 locally. Only the memory score for action 6 changed,
  from 480 to 288, and the choice changed from attack to gather.

Across 367,836 births in the nine fixed local arms, 927 combined strands
of different conventions. The corresponding ordinary arms had 724 such
births out of 282,509. Conventions follow physical lines of descent,
including when a unit is absent or later changes. Counts across fields
reuse the same starting agents. The first changed action need not be
responsible for a later extinction.

## Reproduce and inspect the failed run

From the repository root with Python 3.10+ and g++ supporting C++20,
the first three commands check stored evidence. The last two regenerate
the full panel and the short replays in new locations.

```bash
d=examples/research/duet/experience/filters/inheritance/coordinates
python3 -BS "$d/panel.py"
python3 -BS "$d/revisit.py"
python3 -BS "$d/failure.py"
python3 -BS "$d/panel.py" fresh-panel --jobs 2
python3 -BS "$d/revisit.py" --root fresh-panel --out fresh-choices.csv
```

The first full recording failed validation with `nonfounder tick`.
The observer's first-difference field shadowed the inherited first
grandchild field. We renamed it and reran all 63 continuations.
Only the `first_grand` column changed in the [window records](windows.csv).
The audit table matched byte for byte. [The failure reconstruction](failure.py)
restores the original source and both failed-run tables exactly,
checking the three recorded SHA-256 digests. Use `--out NEW` to save
those files separately. The accepted panel includes 364,530,637
challenge decisions and 2,374,458 births across all arms, including
the identical controls and both failed histories.
