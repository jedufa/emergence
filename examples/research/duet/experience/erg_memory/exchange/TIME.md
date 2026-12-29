# How much extra time did the original reading buy?

[Protocol](DURATION.md) · [Partial identification](PARTIAL.md) · [Weighted bound](POOLED.md) · [Checked examples](partial.json)

Under copy growth, keeping the original reading added **2,278,279
population ticks** across the 8,192 fixed origins, or 278.1 ticks
per assignment. A population contributes its challenge duration up to
14,400 ticks. A population that never entered contributes zero.
Development cancels within each growth rule.

Under blank and fresh growth, the 27 completed panels at the time of
the hold force **at least one** of those two advantages to be at least
608,745 ticks. The data used in this calculation do not determine
which one. This post hoc bound uses a separate inequality about
development reuse alongside the logical sums. It does not show
that a particular agent lived longer.

## An example of what the evidence cannot decide

These are deliberately constructed examples, **not measured results**.
Each fits the ten completed 8,192-origin logical panel sums in this
subset, all entrant and survivor totals, common development per rule,
tick limits and the necessary bounds on development reuse. Individual
timing, subcohort counts and engine-specific trajectories are not
reconstructed. Positive means ordinary scoring lasted longer in total
than substitution.

| Compatible allocation | Blank difference | Fresh difference |
| --- | ---: | ---: |
| 1 | +1,699,858 | +1,052,733 |
| 2 | −200,142 | +3,452,733 |
| 3 | +1,699,858 | −447,267 |

There is a constraint between the signs. Twice the blank difference
plus the fresh difference is at least 1,826,234 ticks. Dividing by
three and rounding up gives the lower bound on the larger difference.
[The derivation](POOLED.md) uses the fact that fresh growth alone
could share development work in one particular four-arm panel.
The physical savings give a lower bound, even if a batch split forces
development to be repeated.

## An exchange comparison that cancels both unknowns

The time effect of exchange relative to ordinary transmission was
20,621 ticks smaller under blank than under fresh growth, summed over
all origins. Two sets of completed panel sums give the same answer.
This says nothing about whether either effect was positive by itself.
The 2,048 prefix does not identify this comparison, so the final
6,144 cannot be separated for this analysis.

The following exploratory contrasts use B for ordinary blank and F
for ordinary fresh. X and L indicate exchange and substitution. W and
R are fresh withdrawal of all marked inputs and of row-three marks.
The last column counts time spent by every final failure in each arm.
It subtracts 14,400 times the survivor difference from total time.

| Signed comparison | Duration | Survivors | Failure time |
| --- | ---: | ---: | ---: |
| Ordinary copy minus substituted copy | +2,278,279 | +164 | −83,321 |
| (XB − B) − (XF − F) | −20,621 | −3 | +22,579 |
| 2B − LB − XB | +1,732,010 | +124 | −53,590 |
| 4XF − F − LF − W − R | +1,916,178 | +143 | −143,022 |
| B + 3XF − LB − LF − W − R | +3,627,567 | +264 | −174,033 |

The set of failures changes. In the first row the ordinary arm had
164 fewer failures. Comparing only the entrants that died under both
copy conditions still allows a net difference from −83,157 to
+2,278,279 ticks. A negative total for the different failure groups
cannot establish a negative effect on shared failures.

## Reproduction

The snapshot stays fixed at the original 27 completed panels even if
additional observations become available. Verify it from the root with

```sh
d=examples/research/duet/experience/erg_memory/exchange
python3 -BS "$d/partial.py" | diff - "$d/partial.json"
python3 -BS "$d/test_partial.py"
python3 -BS "$d/sums.py"
```

The last command checks all available completed sums, including any
subsequent additions. A missing comparison remains absent.
