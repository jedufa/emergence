# One other carrier used a reading from 193 updates earlier

The six carriers shared the same two controller strands. Three lived
through 394 choices each. The two other long-lived carriers both
missed the [selected timing](../EXPRESS.md), but **one made a different
choice after 193 intervening updates** when we substituted another
reading from its own history. Both predictions held.

## Repeat the eighth reading at update nine

We changed only the private input after choice 9, then supplied the
individual's later recorded inputs until the first different winner.
A strict change requires unique maxima on both sides. A difference at
choice 10 has zero intervening updates.

| Individual | Choices observed | Could compare through 305? | First different choice |
| --- | ---: | --- | --- |
| 176011, selected control | 394 | Yes | 305, strict rest to gather after 295 updates |
| 176236 | 394 | No | 10, strict rest to gather immediately |
| 177123 | 394 | Yes | None. Readings 8 and 9 were equal. |

For 177123 the substitution left the history unchanged. That comparison
supplied no evidence about sensitivity to a different ninth reading.

## Repeat each preceding reading in turn

The other long-lived carrier with a delayed change, 176236, had two
stale-reading changes after at least 64 intervening updates. Both
affected **choice 210**. The longest followed a substitution at
update 16. For 177123, none of 89 unequal substitutions with enough
follow-up first changed an action after at least 64 updates.

Across all six carriers, 938 of 1,278 adjacent pairs were equal, leaving
340 actual changes of input. Of those, 321 first changed a winner, all
strictly, at 314 distinct choices. Each row counts substitutions with
a first change, even if several affected the same choice. The three
threshold columns give counts at or beyond that delay. The final column
is the longest observed delay.

| Individual | Choices | Unequal edits | Changed | Distinct choices | ≥6 | ≥64 | ≥295 | Longest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 176011 | 394 | 87 | 79 | 76 | 4 | 4 | 2 | 317 |
| 176068 | 97 | 26 | 25 | 24 | 1 | 0 | 0 | 23 |
| 176236 | 394 | 115 | 111 | 109 | 2 | 2 | 0 | 193 |
| 177123 | 394 | 106 | 102 | 102 | 0 | 0 | 0 | 1 |
| 178280 | 5 | 3 | 1 | 1 | 0 | 0 | 0 | 2 |
| 178431 | 6 | 3 | 3 | 2 | 0 | 0 | 0 | 2 |

The control's longest delay came from repeating reading 1 at update 2.
The first change was strict rest to gather at choice 320. The 97-choice
carrier showed no winner change for the ninth-reading test. The final
two carriers never reached that test. The [returning carrier](../DESCENT.md)
178431 had only five updates followed by another choice.

## One-unit controls

We separately raised or lowered each reading by one, including the first,
when the result fit a positive signed 16-bit balance. All 1,284 readings
with a next choice qualified in each direction. Each threshold cell gives
strict changes over edits with enough subsequent choices to reach that
delay. No delayed changes involved ties.

| Edit | First changes | Strict | Distinct choices | ≥6 | ≥64 | ≥295 | Longest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| +1 | 836 | 833 | 775 | 31/1,251 | 25/1,019 | 0/294 | 199 |
| −1 | 885 | 881 | 757 | 27/1,251 | 22/1,019 | 0/294 | 200 |

All 58 one-unit changes delayed by at least six updates first switched
**one decision**, choice 202 of 176236, from gather to rest. The two
longest raised reading 2 or lowered reading 1. This concentration is
why counting distinct choices matters.

## Evidence and limits

Both pinned [activation builds](../../../../../activation/native.py)
reproduced the historical frames, parents, transmissions, endpoint
choices and identical records for the six individuals. All 1,290
choices, scores and private updates were checked with sparse and dense
arithmetic. The selected control also matched the original 305 choices
byte for byte and the saved digest of its complete history. Reusing the
original reading on a sham copy always restored the factual state.

The [aggregate receipt](results.json) separates unchanged substitutions,
interventions, distinct choices, tie status, action directions and delay
thresholds for each individual and test. For each longest delay it gives
the number attaining it and the earliest edit. No alternate action was
fed back to a population or body.

These are closely related individuals from one selected history.
The earlier [parentage study](../../../../README.md) examined overlapping
substitutions. A first changed winner alone cannot establish parentage,
learning, selection for retention or lifetime advantage.

## Reproduce

From repository root, reuse the private `work` directory from the
[original witness](../../../../witness/README.md). The native step
requires a fresh private directory outside the checkout. The final
command reuses it and checks the aggregate byte for byte.

```sh
m=examples.research.duet.autopilot.lifetime.retention.parentage.assembly.access.window.own
python3 -BS -m unittest "$m.test_own"
own=$(mktemp -d)
python3 -BS -m "$m.native" --observations "$own"
python3 -BS -m "$m.run" --work "$work" --observations "$own"
```

Append `--record FILE` to the final command to write a separate aggregate
at a fresh path. Keep the two observation directories private.
