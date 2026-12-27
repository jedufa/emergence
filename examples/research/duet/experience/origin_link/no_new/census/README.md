# More than two comparisons survived without mutation

The [earlier census](../../../filters/inheritance/resilience_audit/README.md)
followed ten ordinary successes on their own fields with mutation stopped
at step 57,600. Eight ended with C−B in every agent and two with A−2B+C
in every agent. In the [new panel](../README.md) the corresponding ten
split **seven and one, with two exceptions**. One population carried C−A
alongside A−B. The other divided between A−2B+C and twice C−B.

This is an exploratory reading of saved states, after seeing survival.
The [planned tests](../PLAN.md) concerned survival under substitutions.
No world was run or changed for this census.

## Who had each comparison?

A, B, C and D are energy readings from newest to fourth newest. Each
number under a formula counts populations in which **every living agent**
had at least one such output. The union counts populations in which
every agent had at least one of the first three formulas, allowing
different agents to have different formulas.

| Boundary or scoring condition | Worlds | C−B | A−2B+C | C−A | Union | Agents in union |
|---|---:|---:|---:|---:|---:|---:|
| Entry at 57,600 | 243 | 0 | 0 | 0 | 0 | 4,544 / 124,400 |
| Ordinary at 72,000 | 10 | 0 | 0 | 0 | 0 | 4,529 / 4,703 |
| Frozen on those same ten origins | 10 | 7 | 1 | 1 | 9 | 4,920 / 5,040 |
| Frozen on all surviving origins | 12 | 8 | 2 | 1 | 11 | 5,886 / 6,006 |
| Frozen fourth, inherited wiring | 14 | 6 | 5 | 1 | 12 | 6,252 / 6,815 |
| Same fourteen, with D replaced by C in the formulas | 14 | 8 | 5 | 1 | 13 | 6,764 / 6,815 |

The last two rows count the same individuals. Comparisons can overlap.
For example, after substitution all 464 agents of 3867362891 had both
C−B and A−2B+C in this calculation. No third-replaced population survived.
Every ordinary success had at least 93% of agents in the exact union.
The [origin table](../data/origins.csv) retains all 1,024 starts, including
the 781 that died before entry.

## Three informative exceptions

* **3864709530.** All 458 frozen survivors had both C−A and A−B. Their
  algebraic sum is C−B, but the network weights the signs separately.
  Among the 445 agents with three readings the combined vote disagreed
  with the sign of C−B in 72 cases.
* **3868900078.** Of 488 frozen survivors, 368 had A−2B+C and the other
  120 had 2(C−B). Of those 120, all 119 with three readings gave the
  same vote sign as C−B. Adding this doubled form after inspection
  covers all 6,006 frozen survivors. We keep it separate from the
  original exact union. In fourth-replaced 3861517664 it also covers
  the remaining 51 of 512 after 69 C−B and 392 A−2B+C carriers.
* **3865815913.** At entry, 170 agents carried C−B and 140 carried D−B.
  With mutation stopped and ordinary scoring, all 512 survivors had C−B.
  With fourth replacement, all 512 had D−B and **none** had any of
  the three exact formulas in their inherited wiring. Substituting C for
  D turns D−B into C−B. Among the 497 agents with four readings, that
  substitution changed the sign of the D−B vote in 92 cases. All 497
  substituted votes agreed with the sign of C−B. The control itself
  can turn a fourth-reading comparison into a third-reading one.

These sign checks use saved states, including clipping. Each sums the
specified rows' rest-minus-gather contributions and treats zero as a
distinct sign. They do not measure subsequent actions or establish
which row caused survival.

## At entry

Of 243 entrants, 62 had at least one carrier of the three exact formulas.
Reusing the [earlier one-third threshold](../../independent/README.md)
flagged eleven. These included all ten ordinary successes and one false
alarm, 3860460236. All eleven survived frozen. The twelfth frozen success,
3863005896, had only 27 carriers out of 512 at entry. Fourth replacement
also preserved 3864435382 and 3867362891 below the threshold. This
retrospective comparison shares origins across conditions.

Every frozen and fourth-replaced terminal memory strand matched a strand
at entry. Yet **5,452 of 6,006** frozen agents and **6,686 of 6,815** in
the fourth-replaced branch had a pair absent at entry. The check compares
two complete extra-memory sequences, including widths, ignoring their
order. It excludes native genes and separate silent markers. A new
pairing can form by inheritance alone. It need not give a new formula.

## Inspect or verify

The [census](census.csv) covers all 279 living boundaries and adds
14 formal substitutions. The [vectors](vectors.csv) give every
observed coefficient sequence for outputs with nonzero rest-minus-gather
contrast. Coefficients begin at A and omit trailing zeros. A lone zero
denotes an all-zero vector. Each agent counts once per distinct vector.
The calculation uses pre-clipping coefficients oriented by the sign
of that contrast. Young agents
can carry formulas before they have enough readings to use them.

* `source` is entry and `hard` is ordinary survival. `wiring` counts
  inherited coefficients. `D_to_C` combines the fourth coefficient
  into the third for full histories without changing any saved state.
* `older`, `curve`, `gap`, `rise`, `double_older` and `delayed` denote
  C−B, A−2B+C, C−A, A−B, 2(C−B) and D−B. `any_of_three` uses the
  first three. `any_or_double` also allows 2(C−B).
* `distinct_pairs` counts different strand pairs. `seen_pair` counts
  agents whose pair occurred at their own entry. The last seven columns
  record the sign checks above. Eligibility requires the named output
  or pair and three real readings, or four for the delayed check. Only
  that check substitutes C for D, and only in the fourth branch.

From the repository root, use Python 3.10+ and the standard library.
The first command checks published counts against the [states](../data/states.csv),
branches, origins and vector frequencies. The second uses a complete
[replay](../REPLAY.md) directory and verifies hashes, membership, hidden
states and individual overlaps. It regenerates both tables byte for byte
with one worker. Forward expansion and backward traversal must agree on
every agent's vectors. The previous forecast classifier also checks
the three exact matches.

```bash
g=examples/research/duet/experience/origin_link/no_new
python3 -BS "$g/census/verify.py"
python3 -BS "$g/census/verify.py" --raw frozen-study
```
