# What could the exceptions still compute?

One population survived with its third reading replaced at every output.
Its final circuit could still compare two older intervals. In a second
population, two different sets of inherited strands dominated when we
replaced the third reading in complementary sets of rows.

This exploratory census followed the [output split](../PLAN.md). We chose
these two origins after seeing the results. The [40 branches](episodes.csv)
include all five fields per origin, every condition and 12 extinctions.
No new simulations were run. All challenges kept inheritance and selection
with new mutations disabled.

## A surviving circuit without C

For origin **3869184017** on food field **3820034805**, the intact and
other-only branches ended with 512 agents each. Substituting B for C only
in named rows led to extinction after 1,970 challenge steps. Applying it
to all rows left **337 agents**. The all-row branch failed on this
origin's four other fields.

All 674 terminal memory strands in that exceptional branch had the same
sequence. At entry the sequence appeared in five agents with one copy
each. On field 3820052188 the same sequence occupied all 726 strands in
the 363 survivors of the named-only branch. This association does not
identify a unique ancestor or a cause of survival.

### Which reading decides the memory vote?

Let A through F be the agent's newest through sixth newest energy
readings. Only the extra memory contribution to **rest minus gather**
is examined here. Each row contributes a weight times the sign of its
hidden state, with a common multiplier of 96. Orienting the expressions
by the sign of the weight gives these [six rows](terms.csv).

| Row | Real history | C replaced by B | Weight magnitude |
|---|---|---|---:|
| 0 | A | A | 4 |
| 1 | A−B | A−B | 4 |
| 2 | A−2B+C | A−B | 4 |
| 3 | C−B−D | −D | 4 |
| 4 | C−A−D+E | B−A−D+E | 4 |
| 5 | B−A−D+2E−F | B−A−D+2E−F | 2 |

In the 326 agents with six readings, A and D were positive and no
contributing state clipped. Rows 0 and 3 cancelled in this contrast.
Put r = A−B, x = E−D and y = E−F. After substitution the remaining
vote, divided by 96, was

**8 sign(r) + 4 sign(x−r) + 2 sign(x+y−r)**.

Eight exceeds the remaining six. If r is zero, four exceeds the
remaining two. So the sign is determined by the **first nonzero value
in r, x, y**, with a tie if all three are zero. The [history check](priority.csv)
recovered this result in every eligible agent.

| First nonzero term | Negative | Positive | Tie | Total |
|---|---:|---:|---:|---:|
| A−B | 45 | 52 | 0 | 97 |
| E−D | 42 | 26 | 0 | 68 |
| E−F | 9 | 3 | 0 | 12 |
| None | 0 | 0 | 149 | 149 |

In 80 of these 326 states an older interval settled the vote. Applying
only the named substitution to these same states would give a different
sign in 32, including 31 of the 149 ties. Those states came from the
all-row branch. The named-only population was already extinct. This
comparison cannot reconstruct its trajectory or explain the reversal
in survival. Native scores and five other possible actions still matter.

## Two surviving sets of strands in the mixed history

In origin **3868900078**, [at entry](source.csv) 251 agents had at least
one exact named output and 138 others had 2(C−B). On the original
field with intact scoring, 368 of 488 survivors had A−2B+C and the
other 120 had 2(C−B). The [classifier](../split.hpp) assigns the doubled
form to the complement because it requires exact coefficients.

| C replaced by B in | Surviving fields | Agents at 72,000 | C−B | A−2B+C | 2(C−B) | Distinct strands |
|---|---:|---:|---:|---:|---:|---:|
| Named rows | 5 / 5 | 2,500 | 0 | 0 | 2,500 | 11 |
| Other rows | 5 / 5 | 2,554 | 294 | 2,260 | 0 | 14 |
| All rows | 0 / 5 | 0 | 0 | 0 | 0 | 0 |

Every partial-branch survivor had an output **spared by that branch**.
All 294 C−B carriers came from field 3820034805. The 11 and 14 terminal
sequence sets were disjoint. Both sets were already represented at
entry. These fields share one starting population. The counts across
fields describe the final agents and distinct sequences.

For agents with three readings we compared the actual oriented sign
of each spared named or doubled row to its linear expression. All 2,443
checks in the named branch and 2,504 in the other branch agreed. This
shows a limitation of restricting an intervention to exact coefficients.
It does not prove that doubling one formula was sufficient to survive.

## Verify the record

From the repository root with Python 3.10+ and the standard library,
the first command checks the published tables. The second reads the
primary directory produced by [run.py](../run.py). It checks both
source hashes against the [entry study](../../../../origin_link/no_new/data/states.csv)
and all terminal hashes against [the split](../data/episodes.csv). It
reconstructs the real and substituted hidden values, verifies strand
membership and recomputes the tables byte for byte.

```bash
g=examples/research/duet/experience/filters/inheritance/outputs
python3 -BS "$g/exceptions/verify.py"
python3 -BS "$g/exceptions/verify.py" --raw split-output
```

[Strands](strands.csv) use SHA-256 of the serialized little-endian
four-byte width followed by every signed memory allele as a byte.
Entry counts distinguish copies and carriers. Terminal `in_named` and
`in_double` count copies in agents with the indicated output. The code
compares sequences directly before hashing. It excludes native policy
and separate neutral markers.

The episode columns `older`, `curve` and `gap` count exact C−B, A−2B+C
and C−A carriers. Their union is `named`. The last three columns count
differences from scoring the same real histories, respectively in any
of seven memory scores, in rest minus gather and in its sign. These
are measurements of saved terminal states. No later decision was observed.
