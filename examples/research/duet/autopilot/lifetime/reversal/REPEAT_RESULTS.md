# Repeated schedules stabilize the margin estimate

The [eight-pair test](REPEAT_PLAN.md) reached every observed calibration
target in the new synthetic panels. The comparison below uses the first
pair in each new panel and then the whole panel on the **same** policy.
Counts are flags out of 100 complete panels per strategy per task.

| Control | Level, first pair | Level, eight pairs | Order, first pair | Order, eight pairs |
| --- | ---: | ---: | ---: | ---: |
| One-shot association | 86 | 100 | 86 | 100 |
| Rule inference | 94 | 100 | 93 | 100 |
| Each of ten negative controls | 0 | 0 | 0 | 0 |

All 12 strategies completed every scheduled exposure. Every panel passed
or failed identically on a separate process with a different worker
count. For 100 successes the per-strategy 95% Wilson interval is
96.30–100%. For no flags it is 0–3.70%. The 12 strategies share schedules
within a family. Counting copies as independent evidence would overstate
precision.

**Use for repeatable policy assessment only.** A paired lifetime can be
lucky. Across eight independent cue orders and assignments the two known
learners reliably beat separately shuffled feedback. This costs eight
times the paired work. The strategy is unchanged between copies and
receives no shared lifetime memory. Synthetic success cannot demonstrate
learning by an evolved individual, ecological value, a valid need
regulation test, or general sensitivity outside these controls.

The original [single-assignment](V1_RESULTS.md) and [paired results](PAIRED_RESULTS.md)
remain unchanged. [Summary](data/repeat-held-out.json), [level panels](data/repeat-level.jsonl)
and [order panels](data/repeat-order.jsonl) include the first-pair comparison,
panel margins and digests for full replay.
