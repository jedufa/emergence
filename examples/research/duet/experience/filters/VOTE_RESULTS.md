# Does the recent-change vote matter?

In rank 6, preserving the recent vote led to survival on seven of
nine fields. Neutralizing it gave four successes and reversing it gave
three. In rank 7 **neither change rescued any population**. The first
[expectation](VOTE.md) was directionally consistent with the results.
The second failed.

At 57,600, 131 rank-6 agents carried C−A. Of those, 129 had a recent
change output, all with A−B and one also with B−A. At rank 7, 192
carried C−A and 191 of them had B−A, with no A−B. These counts match
the [diagnosis](DIAGNOSIS.md). Each eligible decision uses the agent's
own wiring and at least three readings. Reclassification at birth
keeps the rule in force for descendants. The comparison C−A and the
stored history stay intact. The neutral treatment evaluates the
companions at A = B. The reversed treatment negates their actual
values for scoring. Both can affect all seven action scores.

## Matched outcomes

Bold cells give the living count at 72,000. The other cells give
the absolute tick of extinction. Each field starts from the same
population for its rank at 57,600.

| Rank | Field | Intact | Neutral | Reversed |
|---:|---|---:|---:|---:|
| 6 | 4086305674 (original) | **491 alive** | **472 alive** | 59464 |
| 6 | 4060000011 | **469 alive** | **450 alive** | 63284 |
| 6 | 4060010204 | 60351 | 59423 | 58751 |
| 6 | 4060020397 | 60465 | 61344 | **476 alive** |
| 6 | 4060030590 | **493 alive** | 60871 | **500 alive** |
| 6 | 4060040783 | **499 alive** | **456 alive** | 59043 |
| 6 | 4060050976 | **461 alive** | 61552 | **474 alive** |
| 6 | 4060061169 | **511 alive** | **512 alive** | 60417 |
| 6 | 4060071362 | **491 alive** | 60190 | 61011 |
| 7 | 4082144908 (original) | 58763 | 58330 | 58306 |
| 7 | 4060000011 | 58618 | 58343 | 58777 |
| 7 | 4060010204 | 59239 | 58464 | 58553 |
| 7 | 4060020397 | 58687 | 58545 | 58556 |
| 7 | 4060030590 | 58453 | 58448 | 58425 |
| 7 | 4060040783 | 58704 | 58364 | 58517 |
| 7 | 4060050976 | 58614 | 58405 | 58438 |
| 7 | 4060061169 | 58647 | 58483 | 58384 |
| 7 | 4060071362 | 58600 | 58514 | 58348 |

Rank 6 lost three successes with neutralization. Reversal lost five
and gained one on field 4060020397. This one gain is important. The
effect is not uniform even on one population. Both populations were
selected after observing their previous outcomes, and the alternative
fields are shared. There are only two founding populations in this
conditional test.

## Did scores actually change?

An exposed decision has a C−A output and a recent-change output of
either orientation, with enough history. A changed decision has at
least one different memory score before the native action is chosen.
The count of altered actions could be smaller.

| Rank | Treatment | Exposed decisions | Target units scored | Changed score vectors |
|---|---|---:|---:|---:|
| 6 | Intact | 3,689,016 | 3,704,981 | 0 |
| 6 | Neutral | 312,632 | 313,559 | 91,448 |
| 6 | Reversed | 304,173 | 316,187 | 86,799 |
| 7 | Intact | 384,503 | 384,503 | 0 |
| 7 | Neutral | 329,717 | 329,717 | 78,665 |
| 7 | Reversed | 375,082 | 375,082 | 92,194 |

All neutral target values were zero. Exposure changes as populations
diverge. In the last 3,600 ticks on the original rank-6 field, intact
had 1,306,749 exposed decisions and neutral had 89, even though both
populations survived. The reversed branch had already gone extinct.
This limits what pooled score changes say about individual behavior.

## Reproduce

From the repository root, set `ROOT` to the archive directory with
`origin_link` and `filters`. Use Python's standard library for verification.

```bash
e=examples/research/duet/experience
python3 -BS "$e/filters/test_vote.py"
python3 -BS "$e/filters/vote.py" "$ROOT/filters/vote" --verify
```

For generation under a root containing the earlier forecast and fields
data, omit `--verify` and use a new `vote` directory with a C++20 g++
compiler. The driver checks score differences against the sum of
targeted changes per action. The verifier compares opening and
source-state hashes, the 24 source observations, independent carrier
counts and all 18 intact challenge trajectories. It rebuilds
`res/episodes.csv` and `res/groups.csv` from `panel.csv` and
checks the bytes. Modes 0, 1, 2 mean intact, neutral and reversed.
