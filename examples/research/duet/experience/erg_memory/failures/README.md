# The median population gained no time, but the total rose

28 December 2026 · [Analysis plan](PLAN.md) · [Results](results.json) · [Original study](../../origin_link/no_new/README.md)

Among the 229 populations that entered and died in **all three**
versions, intact scoring added 8,565 ticks and 1,916 births relative
to replacing the third balance with the second. The duration result
survives removing any one population. **Forty lasted longer, 32 died
sooner and 157 tied.** The median change was zero. This is a result
about some populations extending their final decline. A birth is
neither a surviving lineage nor a new capability.

## What survives a change in comparator

All three branches retained existing controllers and allowed reproduction
with new mutations off. The alternatives changed only which past value
was used for scoring. “Third” uses the second reading in place of the
third, “fourth” uses the third in place of the fourth. Differences
below use the same 229 populations.

| Left minus right | Longer / tied / shorter | Extra ticks | Ticks after any one omission | Extra births | Births after any one omission | Extra decisions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Intact − third | 40 / 157 / 32 | 8,565 | 4,102 to 8,963 | 1,916 | 327 to 1,989 | 337,310 |
| Fourth − third | 39 / 156 / 34 | 7,455 | 2,643 to 7,892 | 1,979 | −68 to 2,052 | 327,668 |
| Intact − fourth | 13 / 204 / 12 | 1,110 | −3,520 to 5,033 | −63 | −1,647 to 1,841 | 9,642 |

Both predicted aggregate tick and birth differences were positive.
The fourth-versus-third birth total reversed on a single omission.
Only 30 populations had more births in that comparison and 40 had
fewer. The remaining 159 tied. The omission ranges are deterministic
sensitivity checks, with no sampling interpretation.

## How much did final survival explain?

The 781 developmental failures among 1,024 assigned origins had no
challenge time. The other 243 entered. Retaining every entrant, intact
scoring accumulated 173,037 ticks more than third replacement. The 231
dying in both accumulated 11,204 of those ticks (6.5%). The other
161,833 extra ticks came from the 12 intact-only survivors.
Two of the 231 survived under fourth replacement. Removing those two
gives the common group used above.

| Pair | Both died after entry | Extra ticks in those deaths | Extra births in those deaths | Tick difference across all starts |
| --- | ---: | ---: | ---: | ---: |
| Intact − third | 231 | 11,204 | 2,732 | 173,037 |
| Fourth − third | 229 | 7,455 | 1,979 | 196,416 |
| Intact − fourth | 229 | 1,110 | −63 | −23,379 |

All 243 entrants encountered unequal eligible readings in the third
comparison. Scores changed in 108 and recorded aggregate behavior
diverged in 89. For fourth replacement these counts were 241, 52 and
42. All first detected divergences fell in the first observation
window. Neither a score change nor an aggregate difference identifies
an individual learning event.

## Scope and reproduction

This historical cohort kept its food field across the switch.
[ERG](../RESULTS.md) used a different assignment and challenge. Keep
the estimates separate. These groups are defined by the joint outcomes,
so their averages do not predict the response of an arbitrary entrant.

Run `python3 -BS recount.py` here to regenerate the JSON from the
original archived windows, controls and saved states. Run
`python3 -BS test_recount.py` to check the partitions and a second
calculation on the common group. The raw simulator files are unnecessary
for this reanalysis. No simulation was repeated.
