# The reproductive gain repeats with unrestricted founders

[Roadmap D2](../../../../../../../../../../ROADMAP.md#d2-learning-within-one-lifetime) ·
[First experiment](../README.md) · [Replication plan](PLAN.md) ·
[Transmission control](CONTROL.md)

**A first exact mutation produced 0.158 more direct offspring over
128 ticks** than giving the same newborn its parent's table. The
paired 95% interval was 0.131 to 0.186. When that cell's rule became
unpredictable, the gain fell to 0.017 [−0.001, 0.036]. The paired
difference between these effects was 0.141 [0.111, 0.172].

This repeats the [earlier design](../PLAN.md) on confirmation's
unrestricted four-state founders with new continuation tapes. All
3,072 archived census lines matched exactly. The schemes share pool
IDs, lower action rows and source random streams. Keep their estimates
separate. These continuations cannot show long-term fixation.

## Opportunity and effect

Of 1,024 unrestricted assignments, 591 went extinct. Just 84 had
an exact birth, compared with 289 in the duplicated-founder study.
One of the 84 was displaced before acting. The other 83 each entered
a full colony without another exact switch present. All 84 count.

Under slow change, 2,688 pairs averaged 1.126 direct births with the
mutation versus 0.968 without it. The difference was positive in
74 pools, tied in seven and negative in three. The living family at
128 ticks gained 0.206 members [0.158, 0.257]. Counting unavailable
entries as zero contribution reduces the direct birth effect to
0.013 [0.010, 0.017] per assignment. Only 43 entrants had an earlier
unchanged sibling, with 45 versus 40 actual births. Their observational
difference of 0.116 [−0.302, 0.558] is imprecise.

## Some mutations leave every fixed-rule decision unchanged

An especially informative subset starts with a parent already exact
for fixed-rule histories. A paired state graph checks every admissible
cue history under either constant rule and either initial food sign,
without a mortality limit. All 40 duplicated and 12 unrestricted
parents in this subset act identically to their exact children on
every such history. Each child also implements the switching rule
under arbitrary feedback. Its parent does not.

| Direct birth gain for this subset | Duplicated, 40 pools | Unrestricted, 12 pools |
|---|---:|---:|
| Fixed focal rule | 0 in all 1,280 pairs | 0 in all 384 pairs |
| Slow change | +0.043 [0.029, 0.059] | +0.076 [0.034, 0.120] |
| Unpredictable | +0.013 [−0.013, 0.041] | +0.021 [−0.003, 0.044] |

**The broader prediction of identical fixed-rule outcomes failed.**
In the fixed control only the focal cell keeps a constant rule.
Descendants can inherit the changed genome and face the ordinary
slowly changing rule. At least one measured endpoint differed in
44 of 1,280 and 14 of 384 pairs. Family size differed in 44 and
13. In one further pair, unrestricted pool 7000444, tape 6, negative
and stable start, the two focal cells acted for 116 and 112 ticks.
Both produced two direct births and had one living family member
at cutoff. An independent Python replay confirmed this case.

In the [additional control](CONTROL.md), each direct child receives
the original parental table before normal mutation. The alternative
genome still governs the focal cell. All of these discrepancies
disappeared. Inheritance alone can therefore feed back into a
focal cell's observed lifetime, even if it would make identical
choices on every shared fixed-rule history.

## Where did the unpredictable-rule residual come from?

The registered split separates action-row edits and changes in
immediate sign correction from edits affecting predictions through
gaps. Values below are paired direct birth gains per entrant.
The classification compares different encountered mutations and
backgrounds. It cannot randomize the mechanism itself.

| Scheme and group | Entries | Slow | Unpredictable |
|---|---:|---:|---:|
| Duplicated, action or sign | 50 | +0.151 | +0.115 |
| Duplicated, gap | 239 | +0.146 | +0.007 |
| Unrestricted, action or sign | 15 | +0.135 | +0.125 |
| Unrestricted, gap | 69 | +0.163 | −0.006 |

For unpredictable rules the difference between groups was +0.108
[0.083, 0.136] and +0.131 [0.084, 0.182] respectively. Four and two
edits changed the action on a blank. They belong to the registered
action group but cannot change a choice on a sequence of signed
offers alone. A supplementary split by actual signed-only behavior
from all four starting states, allowing arbitrary feasible feedback,
gave differences of +0.094 and +0.113. The pattern survived.

## Reproduction and evidence

Use an existing [primary run](../README.md) work directory or create
both from the repository root with Python 3.10+ and g++ supporting
C++17. The last two commands check the validation evidence and tests.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.selection
work=$(mktemp -d)
repeat=$(mktemp -d)
python3 -BS -m "$m.run" "$work" --jobs 2
python3 -BS -m "$m.validation.run" "$work" "$repeat" --jobs 2
python3 -BS -m unittest "$m.validation.test_validation"
```

[Origins](origins.tsv) and [outcomes](outcomes.tsv) use the primary
columns for the unrestricted replication. [Fixed controls](fixed.tsv)
include both founder schemes, labeled old for duplicated and new for
unrestricted. Each entry has 32 balanced fixed-rule pairs. The
control columns apply only to fixed-exact parents. The original two
duplicated rates were reproduced byte for byte before comparison.
[Results](results.json) reports equal-pool averages, with 8,192
whole-pool resamples for pointwise percentile intervals. The
between-group contrast resamples within each group separately.
The original and repeated tests use separate continuation streams.
No inference treats multiple starts or tapes as independent origins.
