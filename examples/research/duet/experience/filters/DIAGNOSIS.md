# The same older signal can be paired with opposite recent votes

Why did the [false alarm fail in every new field](FIELD_RESULTS.md)?
The saved states reveal a specific difference to test. Two populations
often used the two-step energy loss C−A. In one, another output usually
encouraged rest after a **recent loss**. In the other, it usually
encouraged rest after a **recent gain**. The first failed in all eight
alternative fields, the second survived six.

This is an exploratory calculation made after seeing the results.
For each of the same sixteen populations we take the most common of
[the three comparisons](RESULTS.md) at 57,600, counting agents once per
comparison. Ties favor older, then curve, then gap. The script prints
all sixteen ranks. Here we focus on the two forecast errors and their
neighbors. A is the latest balance, B the previous one and C the one
before that.

| Rank | Origin | Focal comparison | Agents | Units | Weight | Also A−B | Also B−A | Intact successes |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 6 | 4086305674 | C−A | 131 | 133 | 207 | 129 | 1 | 6/8 |
| 7 | 4082144908 | C−A | 192 | 192 | 1003 | 0 | 191 | 0/8 |
| 8 | 4081451447 | C−B | 138 | 161 | 648 | 126 | 0 | 8/8 |
| 9 | 4084418815 | C−B | 102 | 102 | 155 | 102 | 0 | 1/8 |

Weight sums absolute rest-minus-gather weights over exact focal units
before the common multiplier of 96. Opposite focal outputs have total
weight 21 in rank 8 and zero in the other three. The two companion
columns can overlap. In rank 6 one agent has both. The focal comparison
accounts for only 131 of 332 union carriers in rank 6 and 192 of 200 in
rank 7.

## Check the combined vote

We replay the clipped equations with **all** memory outputs. Keep B
and older readings D through F as recorded. Use only focal carriers
with three real readings and B±4 inside [1,1023]. The score here is
the memory contribution to rest minus gather, divided by 96. The CSV
reports summed contrasts along with counts by sign and magnitude.

* For the older contrast, hold A = B. Subtract the score at C = B−4
  from that at C = B+4. A positive contrast favors rest more after an
  older loss than after an older gain.
* For the recent contrast, hold C = B. Subtract the score at A = B−4
  from that at A = B+4. A positive contrast favors rest more after a
  recent gain than after a recent loss.

| Rank | Eligible | Positive older | Positive recent | Negative recent | Larger older magnitude | Equal | Larger recent magnitude |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6 | 130 | 130 | 128 | 2 | 2 | 5 | 123 |
| 7 | 189 | 189 | 0 | 189 | 0 | 3 | 186 |
| 8 | 134 | 129 | 122 | 0 | 114 | 15 | 5 |
| 9 | 101 | 101 | 101 | 0 | 0 | 8 | 93 |

At rank 7 both C−A and B−A decrease as A rises. All 189 eligible
carriers shift the memory score toward gathering on a recent gain.
The direction reverses in 128/130 at rank 6. Ranks 8 and 9 differ in
relative magnitude even though they usually combine the same two
comparisons. The signs of the recent contrasts and the dominant
magnitude in each group also hold for step sizes 1 and 8.

These are synthetic balance histories and memory contributions to
rest relative to gather. They do not measure executed actions. Native
scores, other actions, other agents and ongoing evolution can all
matter. Stronger older sensitivity alone is an unreliable explanation.
For example rank 12 had larger older magnitude in 20/26 eligible
carriers and failed in all eight fields. The [interval exchange](EXCHANGE.md)
changes which balances a comparison uses. A separate causal test
could hold the C−A comparison fixed and change only its companion
B−A vote, with a matched control on the same states.

## Reproduce

From the repository root, let `ROOT` point to the extracted archive
containing `origin_link/forecast`. The standard-library script reads
`res/origins.csv` and the archived source snapshots, checks the counts
and recorded hidden values, then prints CSV. It writes no files.

```bash
e=examples/research/duet/experience
for step in 4 1 8
do
    python3 -BS "$e/filters/diagnose.py" "$ROOT" --step "$step"
done
```
