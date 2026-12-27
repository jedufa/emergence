# A change of action can occur without a new distinction

**No pair split a previously identical class into different winning
actions in the primary matched comparison.** One pair distinguished
some histories in its score contrasts. A different pair could also
distinguish histories in its winning actions in the wider comparison,
where the personal balances could conflict with the fixed native
scores.

## Which differences count?

Use both controllers from each [first changed choice](../README.md).
Keep the agent's native scores fixed. Replace its personal balances
with sequences recorded from [124,400 actual agents](data/frames.csv)
in the 243 earlier founder worlds at step 57,600. Match the available
history length. Deduplicate after truncating each sequence to that
length. In the primary context the latest balance must match the
original decision as well.

For each controller, a class contains sequences with the same latest
balance and the same sign on every hidden unit. These always have the
same scores and action on that controller. A split occurs if the
other controller separates at least two sequences **within** a class.
The table starts from Low and asks what High can distinguish. It uses
the full 243-world pool. Reversing the comparison produced no splits
in either score contrasts or actions.

| First agent | Latest balance | Distinct sequences | Changed winner between controllers | Classes with multiple sequences | Classes split in score contrasts | Classes split in winner |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 172781 | 70 | 227 | 70 | 7 | 0 | 0 |
| 170925 | 29 | 168 | 35 | 9 | 0 | 0 |
| 166455 | 26 | 111 | 44 | 7 | 4 | 0 |
| 166257 | 27 | 175 | 13 | 13 | 0 | 0 |
| 161374 | 22 | 1 | 1 | 0 | 0 | 0 |

For 166455, two actual sequences starting with 26, newest first,
were `26 20 20 14` and `26 22 22 26`. Low gave rest a 29-point lead
over gather on both. High gave gather leads of 67 and 355. The score
distinction is real. Both still chose gather. Agent 161374 had only
one past balance at the decision, so matching its latest balance could
never separate two histories.

Restricting to each agent's own founder world left only five, zero,
two, zero and one distinct sequences respectively. Only the first
had a class with multiple sequences and it did not split. These local
checks have limited coverage.

## What changes in the wider comparison?

The wider comparison still matches latest balances within a class
but it lets that balance differ from the original agent's. Across
30,695 distinct six-balance sequences, controller pair 172781
changed the winner on 9,959. Of 1,865 Low classes with multiple
sequences, 22 split in score contrasts and **six** split in winner.
This is the pair whose sensor and motor had
[assembled over several transmissions](../EXAMPLES.md).

The first [witness](reports/witnesses.json) has newest-first sequences
`3 4 5 6 7 8` and `3 8 13 13 13 13`. Low gave gather a three-point
lead on both. High's sixth hidden value was +3 on the first and −2
on the second. Gather won by 99 on the first and rest by 93 on the
second. Both records have a latest balance of three, while the
original native score context came from a balance of **70**. This
demonstrates a possible distinction in the calculation. It does
not establish that those complete contexts occurred or would have
been reachable for this agent.

No other pair had a wider winner split. For 166455 there were
968 score-contrast splits among 1,826 repeated classes, still no
winner splits. The own-founder wider comparisons also yielded no
winner splits. These are selected circuits and reused observations.
The study makes no estimate of the adaptive value of the distinctions.

[Plan](PLAN.md) · [All 40 contexts](reports/contexts.csv) ·
[Input and output hashes](reports/records.json) · [Replay](REPLAY.md)
