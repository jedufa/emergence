# Survival counts alone cannot locate the advantage

[Question](ENTRY.md) · [Calculation](entry.py) · [Numbers](entry.json)

The same survival table permits two extreme explanations for the
consistent copy wins. Every losing fresh population could have died
before the challenge. Alternatively, every one of them could have
entered it and died during the challenge. The same ambiguity applies
to consistent fresh wins. The **difference of two** between the full
copy and fresh entrant totals places no useful bound on turnover
between those groups.

Here is a constructive check. Start from any compatible table of
survival outcomes, with the nested schedule totals. In each block
count the sum of ordinary successes and every intervention rescue
relative to the corresponding ordinary condition. This overcounts
the union, giving a safe upper bound even without knowing all the
intersections.

| Origins | Blank entrants | Copy entrants | Fresh entrants | At most this many origins have any success |
|---|---:|---:|---:|---:|
| First 38 | 7 | 7 | 7 | 5 |
| Next 754 | 154 | 154 | 152 | 42 |
| Next 1,256 | 287 | 287 | 287 | 79 |
| Last 6,144 | 1,394 | 1,393 | 1,393 | 335 |

In every row even the smallest entry count exceeds the last column.
So let every origin with a success enter under all three growth rules.
Or let it enter only under rules with at least one success. In either
case even the block size minus the upper bound exceeds the largest
entry count. Each growth rule can therefore fill its remaining places
among origins with no final success. The same origin may enter under
several rules. Every within-rule intervention keeps the same entrants.
The single substitution success under blank growth is already included
as an ordinary blank success.

This proof concerns the entry and survival counts. The two constructed
assignments are possibilities for anonymous data. Neither is asserted
to follow the engine's histories. To resolve this specific question,
count consistent winners where the opposing growth rule also entered,
separately by winning direction. Those two counts and the corresponding
two unconditioned counts would suffice. The marginal number entering
both alone would still leave the association with winning unspecified.
