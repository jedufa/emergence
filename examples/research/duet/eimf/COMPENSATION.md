# What would let the middle choice change?

This exploratory follow-up asks which immediate scoring intervention
can relieve the [threshold obstruction](THRESHOLD.md) on the same
13,860 paired comparisons of 126 historical CPU entrants. All numerical
choices below were made during development on this panel. There is no
independent confirmation.

## Result

Only 285 pairs had different private gather-minus-rest contributions.
Every other pair is incapable of a middle split under these interventions.
At middle scent, changing scent coefficients contributes zero. Applying
one gain to equal private contrasts also leaves them equal.

| Single intervention | Settings beyond baseline | Pairs meeting the full criterion |
|---|---|---:|
| Intact seven actions | Reference | 0 |
| Restrict choice to rest and gather | Two actions only | 0 |
| Replace the private gain, normally 96 | Every other integer from 0 to 192 | 0 at each setting |
| Multiply all seven scent weights by one common factor | Every other integer from 0 to 16, omitting 1 | 0 at each setting |
| Add d to gather’s scent weight, subtract d from rest’s | Integers −16 through 16, omitting 0 | 0 to 31, depending on d |

Both smallest effective symmetric shifts had absolute size four.
They change the gather-minus-rest slope by +8 and −8 respectively.
At +4, 12 pairs from two subjects passed with
rest at low scent and gather at high scent. At −4, 15 pairs from two
different subjects passed with reversed orientation. Every such pair
had a strict winner at all six choices. These results used the wide
energy contrast of 16 versus 128. The first local successes required
+10, where two of 31 passing pairs came from local substitutions.
These counts must stay separate across settings.

## A concrete decision

For origin 1783272768, UID 168813, stock 16, lag 1, the wide
comparison already changed the middle response. At +4 the high and
low responses acquired the required orientation.

| Last private reading | Policy | Low | Middle | High |
|---|---|---|---|---|
| 16 | Original | Move (4) | Gather | Gather |
| 128 | Original | Move (4) | Rest | Rest |
| 16 | Shift +4 | Rest | Gather | Gather |
| 128 | Shift +4 | Rest | Rest | Gather |

Rest won by just one point at low scent in both modified copies.
The adjustment directly favors the intended anchor actions. The
middle scores, history and internal computation stay fixed. Removing
the shift restores the original winners. This example identifies a
specific score obstruction for these inputs. It does not show that
the organism acquired an association or that a mutation supplying
this adjustment would be viable.

## Interpretation and replay

The same parameter applies to all subjects within a setting. The two
action comparison removes competitors for diagnosis only. All other
settings compete across seven actions with the original tie order.
The private gain scales all seven private contributions equally. The
common scent multiplier scales the entire inherited scent term in each
action. The symmetric adjustment explicitly supplies a preference to
two actions. None of these substitutions is required to fit the native
genetic encoding. No altered decision changes later state or physiology.

The smallest shift is relative to the **tested integer grid** and its
particular symmetric rule. The analysis does not optimize the genome
or claim a minimum over arbitrary interventions. A zero count only
excludes that setting on the paired histories in the archive. A later
study would need independently assigned individuals, reachable histories,
matched costs and mutation opportunities, and a real physical benefit.

```python
from examples.research.duet.eimf import compensation

report = compensation.build()
print(compensation.markdown(report))
print(report["nearest_gains"])  # settings and restored examples
for row in report["grid"]:
    print(row["method"], row["gain"], row["scale"], row["contrast"], row["qualified"])
```

The reader checks the original winner among all seven actions and
the tie status for each triple before applying any substitution. Each grid row
records the qualifying count, distinct origins, unique wins, gains,
losses, local pairs and anchor orientation. The archived inputs and
all pair identities are bound by the threshold digest. An existing
in-memory `threshold.build(include_pairs=True)` result can be passed
directly to `compensation.analyze` to share reconstruction.
