# Start with no memory loci

Prior tests allocated a blank unit at birth. Can an agent acquire useful
history if even the first unit has to be created? Permit width zero in
the [growth controller](../growth/genome.hpp) and actually start both
founder copies at zero. Both copies contain zero loci. There are no inputs, links, ranks,
motor weights or working values in the added circuit. Both silent pairs
also start at zero.
The native genome and world remain present. The observer records energy
for probes, but there is no connection from that record to intact
actions. An empty circuit contributes zero to every action.

The engine supplies the potential sensor, scoring rule, ever-present
ability to grow, numerical safeguards and a ceiling of six. There is
no metabolic charge for storage. Birth still copies one strand from
each parent. Point mutation cannot act on a missing locus. Additions
and deletions each have probability 24/1024 per transmitted copy.
A first addition creates ten zero loci. There is no duplication.
A deletion can now remove the only unit. An existing strand can add
or lose at most one unit per transmission. A later mutation can wire
a new unit, which starts with zero state. Unchanged experiments keep
a minimum width of one.

## Locked cases and tests

Use [the growth design](../growth/PLAN.md) for all other laws and exact
scoring controls. Each trajectory is continuous through 57,600 ticks at
risk 144 and 14,400 at 384. At the shock compare an exact copy restricted
at scoring to the most recent K−1 values, with the oldest available
value repeated for inaccessible history. Keep a single statement of
the results for every initial key. Include failed founders, no
replacement, retry identical technical failures only.

* **Prepared foragers.** Use 32 new paired origins with seed
  3200000023 + 12289 × i. Run both ordinary blocks (K=2) and alternating
  site hazards (K=3). Start at 30, energy cutoff 64, eligibility 60,
  scattered positions and neutral non-sex traits as in growth.
* **Unforced.** Use all 1,024 random-policy keys from
  [unforced](../unforced/PLAN.md). Same raw layout, high founder reserves,
  native traits and unforced policy draws. Blocks, K=2. This reuses the
  same origins on purpose. The one-unit study was in progress at design
  time. The zero-unit intervention constitutes new runs, not additional
  independent origins for the original experiment. Keep any comparison
  between the two experiments descriptive.
* For development only, use the old prepared seed 1050000013 and
  the selected unforced discovery 2001120458. The latter already
  failed the hard exposure with an empty start at design time.

For each of three tasks test the paired difference in endpoint
survival between intact and restricted histories. Use exact two-sided
binomial sign tests on discordant origins and Bonferroni adjustment
over the three tests. Require favorable direction and adjusted p below
0.05. This can establish useful history after growth in the tested task.
It does not measure the advantage of starting from zero. The initial
counterfactual with zero-width forever is outside these three tests.

Record first wider-than-zero birth, first birth with any path from input
to a motor difference and first path of depth K. Timestamps count ticks
from one. Zero means absent. Report the first times descriptively, along
with empty births, total physical loci in living agents, actual matched
decision changes and survival. A path is a capacity bound. No claim
that an early individual founded a successful family is implied.

## Running

```bash
e=examples/research/duet/experience/empty
python3 "$e/study.py" empty.csv > effects.csv
python3 "$e/study.py" empty.csv --check > checked-effects.csv
python3 "$e/study.py" example.csv --task alternating --one 0
```
