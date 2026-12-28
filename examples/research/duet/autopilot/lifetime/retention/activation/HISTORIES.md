# Two recorded histories led to different choices after 36 equal readings

28 December 2026 · [Roadmap D2](../../../../../../../ROADMAP.md#d2-learning-within-one-lifetime) ·
[First study](README.md) · [History plan](PREFIX.md) · [Age plan](AGE.md)

Two individuals with the same controller had each received the
balance **42 on 36 consecutive updates**. One gathered and one rested.
Exchanging their observed private states while retaining each one's
ordinary action scores reversed both choices. Exchanging only the fifth
row's contribution to rest did the same.

This pair had different ages and ordinary scores. Matching both the
recent inputs and age revealed a narrower result in one parent and
child. Their recorded winners were the same. The older history could
still change a decision under the child's ordinary scores.

## The longest observed transfer

| Individual | Choice | Last reading before the 36 | Row 4 | Row 5 | Ordinary rest minus gather | Actual winner and lead | Winner and lead after exchange |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 204461 | 341 | 43 | −238 | +112 | −200 | Gather by 8 | Rest by 184 |
| 208238 | 216 | 42 | −108 | −18 | −210 | Rest by 174 | Gather by 18 |

Both were past their last recorded child. Both ordinary score sets
favored gather over rest. The fifth row took 96 points from rest in
204461 and added 96 in 208238. Moving only that contribution changes
the relative score by 192 in either direction. All seven scores entered
the comparisons. The full histories and scores are in [prefix.json](prefix.json).

## How often did the exchange work?

We kept all 107 births with the exact unordered strands of 216457.
The primary comparison excludes that individual from both sides. Each
pair comes from two different lives, with an older history on each side.
The last *g* private readings, including the latest balance, must be
identical. A transfer requires different unique factual winners and
each winner must move with its private state under the other set of
ordinary scores. Only the original actions occurred in the population.

| Common readings | Decision pairs | Different states | Different private scores | Different factual winners | Two-way transfers | People involved |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 228,940 | 223,481 | 112,223 | 2,452 | 22 | 9 |
| 12 | 101,769 | 100,051 | 50,324 | 1,162 | 14 | 8 |
| 24 | 16,398 | 16,264 | 7,857 | 383 | 11 | 4 |
| 83 | 0 | 0 | 0 | 0 | 0 | 0 |

All 22 transfers worked using the fifth rest contribution alone and
all were gather versus rest. They involved 28 decisions and just six
pairs of people. Eleven matched choice parity. Three had a varying
common suffix. No transfer involved a parent decision, even though
3,051 pairs at depth six included such a decision. Including 216457
raised the depth-six count to 231,694 pairs with the same 22 transfers.

There were **no pairs** with equal ordinary scores, even up to a common
additive offset. Among pairs with gather and rest as the two factual
actions, none had exactly equal ordinary rest-minus-gather differences.
The two-way test addresses this mismatch by checking both ordinary
contexts. The strongest comparison with identical ordinary scores
remains unobserved. Repeated decisions in constant runs make raw counts
especially dependent.

## Matching age

The fourth row can alternate even during a constant input. Matching
age removes differences in the number of such updates. At six identical
readings there were 2,473 same-age pairs. Of these, 1,049 had different
states and 36 had different fifth rest contributions. None transferred
different factual winners in both directions.

The [weaker test](AGE.md) asked whether either person's winner depended
on which history it received. The denominator counts both directions,
including pairs with the same factual winner. A hit requires both the
whole-state exchange and the fifth rest contribution alone to change
the recipient's unique winner to the same unique alternative.

| Common readings | Same-age directions | Hits | Recipients | Same-parity directions | Hits | Recipients |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 4,946 | 3 | 1 | 230,810 | 770 | 28 |
| 12 | 1,750 | 0 | 0 | 102,224 | 408 | 19 |
| 24 | 312 | 0 | 0 | 16,444 | 93 | 8 |
| 83 | 0 | 0 | 0 | 0 | 0 | 0 |

All three same-age hits came from **one parent and one child**.
Parent 211177 and child 211820 both rested at choices 272, 274 and
276. Their last 6, 8 and 10 readings respectively were 46. At choice
272 the parent's fourth and fifth values were −292 and +154. The
child's were +18 and −156. On the child's ordinary scores the parent's
state changed rest by 157 to gather by 35. The reverse exchange left
the parent's choice unchanged. These were three observations of one
persistent difference. The two lives were recorded at different
absolute times.

At 12 and 24 readings the closest same-age replacements still left
the factual winner ahead by 50 and 263 points respectively. At six
readings the more permissive same-parity comparison gave 28 changes
after varying recent readings out of its 770 hits. None of the age
or parity hits occurred when the recipient had a child.

A separate calculation of the recurrence from birth matched the native
states for every exact controller. Its largest absolute value was 827,
below the clipping bound of 1,023. The results show that earlier input
can affect a decision beyond the most recent balances and age. We have
no evidence here that the effect improved the decision.

[All two-way transfers](transfers.csv) · [Recorded prefixes](moments.csv) ·
[All age counts and closest cases](age.json) · [Reproduction commands](README.md#reproduce)
