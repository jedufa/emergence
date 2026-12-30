# Did the tracker need more mutations to help its family?

The [new introductions](FRESH.md) revealed an advantage after 4,096 ticks.
A different genome could lead to different descendants even when it makes
the same choices today. We therefore asked whether an advantage was still
possible if each member of the introduced family passed on exactly the
same decision table. This exploratory follow-up revisits the same 245
eligible pairs. It supplies a different comparison on the same histories.

## Intervention

Rebuild both histories for each pair. Require the original census digests,
population sizes and gain records. Keep both recipient ages, the original
placements, all 16 streams and the three newborn tables. Change inheritance
only in the introduced lineage, after introduction. Consume each mutation
draw normally, but withhold the resulting change in that lineage, so its
descendants inherit the introduced table exactly. Other families mutate as
usual. The historical populations run untouched.

The [reader](lineage.py) applies three temporary edits to digest-checked
copies of the existing drivers. The switch is on only while following the
introduced family. The [native test](test_lineage.py) uses a tick where
both a marked and an unmarked parent have accepted edits. It requires the
unmarked offspring to keep its edit, the marked offspring to retain the
original table and the random streams to end in the same states.

At both follow-ups, compare the edited family with a copy given the
parent's decision table. Count the fraction of futures with at least one
living member, including the entrant. The silent control and parent copy
must agree in all three endpoint counts at both observations. Every living
edited relative must still carry the tracker. The undo control must match
the original record. These endpoint checks do not compare whole trajectories.

## Results

Across 7,840 matched trials at 4,096 ticks, the tracker left family in
**3,371 trials**, versus **2,660** with the parent table. That is 43.0% versus
33.9%, a difference of **9.07 percentage points**. The approximate 95%
interval is 7.92 to 10.21 points. The tracker did better in 205 pairs, worse
in 18 and equally well in 22. In younger recipients the difference was 7.86
points and in mature ones 10.28 points. At 512 ticks, the pooled counts were
3,445 versus 2,854.

For each pair we subtracted the fraction with surviving parent-copy kin
from the fraction with surviving edited kin, averaging over both ages and
all 16 streams. We then subtracted that pair's original contrast with normal
inheritance. The average change in the advantage was **+0.47 points**, with
an approximate 95% interval from −0.27 to +1.21 points. The intervals use
the sample standard deviation of 245 pair differences divided by the square
root of 245 and a normal multiplier of 1.96. Age and short-horizon results
are descriptive.

The inherited rule can confer an average advantage even without later
genetic changes in the family. We have no clear evidence here that the
size of the advantage changed overall. Both arms gain protection from
harmful edits, and both lose opportunities for useful ones. Competition
and later allocation of random draws can change as a consequence. This
comparison leaves open which individual memory updates matter, and how
often the mechanism could arise or persist spontaneously.

## Reproduce

Use the [batch](../BATCH.md) directory as `work`. Its sealed `fresh.json`
contains the original assignments. The two commands below run the full
comparison and independently regenerate it. This supplemental receipt
does not change the original study index.

```sh
python3 -BS -m examples.research.duet.eimf retrospect lineage "$work/fresh.json" --jobs 2 --details > "$work/lineage.json"
python3 -BS -m examples.research.duet.eimf retrospect --verify "$work/lineage.json" lineage "$work/fresh.json" --jobs 2 --details
```
