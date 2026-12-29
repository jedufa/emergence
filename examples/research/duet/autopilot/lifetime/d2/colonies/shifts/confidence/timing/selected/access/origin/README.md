# The same behavior came from better parents

[Plan](PLAN.md) · [Historical births](../natural/README.md) · [Family comparisons](ledger/results.json) · [Isolated comparison](isolated.json)

**Neither naturally occurring change showed a reliable family
benefit against its actual parent.** In an earlier test, adding
bit 90 to a selected endpoint resident substantially improved
family survival. We found two earlier newborns with the same
behavior from birth as that edited table. Their ancestors had
arrived by a different path. In both cases the last change affected
how a declined B influenced future choices.

## Start again from the day of birth

After verifying the recorded population history we copied all 256
slots at the end of each birth tick. The newborn kept its original
energy of 64, private row zero and hidden conditions. One copy
kept its actual table and one received the parent's table. The
original parent and other occupants were untouched. We followed
each pair for 1,791 additional ticks or until the family disappeared.
In the recorded history both newborns were displaced before having
offspring. Neither made a different choice than its own parent
would have made on those exact inputs.

| Birth | Natural alive | Reverted alive | Natural only | Reverted only | Paired difference in percentage points | Exact p |
|---|---:|---:|---:|---:|---:|---:|
| 668711 | 360 | 343 | 150 | 133 | +0.42 (−0.39 to +1.22) | 0.342 |
| 675435 | 292 | 324 | 118 | 150 | −0.78 (−1.56 to +0.002) | 0.058 |

Each comparison has 4,096 paired futures. Intervals use the paired
standard error and 1.96 multiplier. In the first birth the two
halves favored the new rule by 14 and 3 families. In the second,
both halves favored the parent by 24 and 8. Neither met the planned
test. These outcomes do not establish equal fitness. In 1,883 and
1,961 pairs respectively no family member ever read the changed
transition. Every counter matched in these pairs.

## Why the comparison changes

The following analysis came after the family results. Start from the
selected final draw. Flip two bits in copies and compare each policy
from birth. Bit 90 changes the response to a B loss. Bit 109 changes
the transition after declining B in row four.

| Change from the selected final table | Mean energy after costs | Surviving to offer 192 |
|---|---:|---:|
| Neither | 188.108 | 87.608% |
| Only 109 | 202.848 | 90.168% |
| Only 90, matches both natural children | 238.681 | 92.885% |
| Both, matches both natural parents | 239.818 | 93.161% |

Both historical events set bit 109, changing destination 0 to 2 on
their respective backgrounds. In the table above the constructed
bit 109 edit clears it on a copy of the selected final draw.
By comparing all reachable pairs of rows we verified
that their parents already made exactly the choices of the last row
of this table, and their children those of the row above. Genomes and
their possible mutations still differ. The exact isolated calculation
under After gives the children slightly *less* energy and survival
than their own parents. A large gain over one selected endpoint cell
therefore gives no reason to infer a gain over the historical parents.

## Reproduce

From the repository root, after checking the [birth records](../natural/README.md),
use the package prefix and fresh scratch directory from
[the reproduction guide](../../../REPRODUCE.md).

```sh
python3 -BS -m "$p.selected.access.origin.report"
python3 -BS -m "$p.selected.access.origin.contrast"
python3 -BS -m "$p.selected.access.origin.generate" "$work/original-births"
for f in "$d/selected/access/origin/ledger"/*.csv
do
    cmp "$f" "$work/original-births/$(basename "$f")"
done
```

The generator checks both compiler paths and all nine original
census lines. In each futures file variant zero is the natural
newborn and one restores its parent table. Site counts refer to
the address of the edited nonpositive B transition, including
refusals. The resident column counts only the initial newborn.
