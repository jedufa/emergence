# Five used a difference, six used an earlier balance, one needed both

We took **all twelve** populations that survived with separate start and
end balances in the [raw-reading experiment](../README.md). We kept
the original habitat and the actual observations recorded in every
branch. We varied which rows could use the true starting balance during
each scoring replay. These are selected histories and an exploratory
mechanism test. They cannot establish a success rate for another cohort.

A row with an active starting-balance receptor falls into one of three
classes. Membership is recalculated from each individual's genome.

* **O** has opposite nonzero signs. Its sensory contribution is the
  change in energy during the tick or the negative of that change.
* **S** reads the starting balance alone, with either sign. This is
  the previous tick's end balance after the first turn.
* **E** has equal nonzero signs. Its sensory contribution is plus or
  minus the sum of the two balances.

All other rows are unaffected. Where the start reading was hidden,
the end balance took its place. An opposing row then received zero
from this sensory pair. A start-only row received the current end
balance instead of an older one. An equal-sign row received twice the
end balance with its original sign. Incoming hidden values, the native
controller, scoring weights and reproduction remained in force.
This procedure does not delete entire rows.

| Classes retaining the true start reading | Surviving populations |
| --- | ---: |
| None | 0 |
| O | 5 |
| S | 6 |
| E | 0 |
| O and S | 12 |
| O and E | 5 |
| S and E | 6 |
| All | 12 |

These patterns hold per [individual origin](data/subsets.csv). None
of the five O-only successes also succeeded with S alone. The six
S-only successes formed a distinct set. For 2815650055 neither alone
sufficed. This population survived with O and S together, even with
E receiving repeated readings. Separate classes can affect each other
through hidden links, competition between actions and future births.

When only O received the real pair and its sensory contribution was
compressed to −1, 0 or +1, all five O-only successes still survived.
Applying that compression with all three classes retained preserved
11 of 12. The joint case died. This changes scale as well as precision.
The result shows conditional sufficiency within these interventions,
without identifying every arithmetic step of a strategy. Evolution
chose signs in a circuit whose addition rule was already provided.

## Verification

The [protocol](PROTOCOL.md) was written after seeing the four original
branches. For each seed the driver reproduces the full [parent record](../data/panel.csv)
and its endpoint hashes. Six extra branches per origin include four
missing subsets and two compression tests. The [72 new branches](data/main.csv)
account for 602,171 further challenge ticks. We checked the masks
against a second implementation using physical coefficients in sampled
decisions. An [alternate build](data/alt.csv) repeated the first case
of each original survival pattern. The [summary](data/summary.csv)
counts at least one survivor per population. Terminal counts change
even when survival does not.

Run from this directory. The first command checks the retained data.

```bash
python3 -BS analyze.py
python3 -BS study.py /tmp/duet-subsets --jobs 4
python3 -BS study.py /tmp/duet-subsets --mode alt --jobs 3
python3 -BS analyze.py --data /tmp/duet-subsets --record
cmp data/main.csv /tmp/duet-subsets/main.csv
```
