# The survivor still needed older balances

**The exceptional population survived on all four fields with the
third balance replaced. Replacing the fourth as well killed it on all
four.** Replacing the sixth instead changed thousands of actions in
matched probes, yet the populations survived. The four fields share
one selected history.

## Follow one population past 72,000

We returned to the [output study](../README.md) exception. Founder
key 3869184017 reached 337 agents at 72,000 on challenge field
3820034805 despite receiving the second-most-recent balance in place
of the third at every eligible scoring decision. The
[census](../exceptions/README.md) found a single additional memory
sequence and comparisons involving older dates. It motivated this
[prospective continuation](PLAN.md).

A through F denote actual balances from latest to sixth-most-recent.
We kept C→B, personal charges, high risk and inheritance without new
mutations throughout. Each row below starts with the same population,
clock and history at 72,000. Only the food key differs between rows.
Each column changes scoring alone. D→E means supplying E in place of
D when both observations exist. Young agents never acquire invented
earlier dates. The last column also substitutes B for each observed
D, E and F. We checked its reconstructed state against the two-reading
rule that pads older positions with B.

| Food field | C→B only | Also F→E | Also D→E | Also D,F→E | Also D,E,F→B |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3820034805, unchanged | 325 | 207 | 0 | 0 | 0 |
| 3790000049 | 499 | 226 | 0 | 0 | 0 |
| 3790009770 | 409 | 358 | 0 | 0 | 0 |
| 3790019491 | 367 | 189 | 0 | 0 | 0 |

Counts are [living agents at step 86,400](data/outcomes.csv). All
12 [extinctions](data/episodes.csv) occurred within 1,564 of the
14,400 further steps. On the unchanged field D→E lasted 1,153 steps.
Changing both D and F to E lasted 1,112, as did reducing to two
distinct dates. Their shared extinction time does not imply identical
activity. On 3790000049 the two runs ended two steps apart.

## Which immediate actions changed?

Every 19th tick at offset seven on the baseline, the observer compared
all four alternatives on the same living agents with the same updated
sites and action keys. It checked the baseline choices against the
actions actually executed. These [probes](data/probes.csv) did not
feed the alternative decisions back into the population.

| Additional substitution | Changed score vectors | Changed actions | Rest became gather | Gather became rest |
| --- | ---: | ---: | ---: | ---: |
| F→E | 52,041 | 6,430 | 654 | 3,980 |
| D→E | 71,022 | 34,708 | 3,024 | 31,033 |
| D,F→E | 115,060 | 41,370 | 1,827 | 37,378 |
| D,E,F→B | 115,067 | 41,378 | 1,830 | 37,378 |

Each row uses the same 301,992 sampled decisions on the unchanged
field. Seven actions compete, so the two directions of rest/gather
changes need not sum to all differences. Across all four fields D→E
changed 138,405 of 1,202,932 sampled actions (11.51%) and F→E changed
25,554 (2.12%). Repeated decisions are dependent.

The specific comparison between the fourth and fifth balances was
consequential in these runs. D→E can affect multiple contributions
to the seven scores, and the intervention can change descendants.
We have not isolated one causal output row or established prevalence
across unrelated founder populations.

## Audit and reproduction

The [driver](run.py) builds disposable CPU copies. The [observer](ages.hpp)
computes the original C substitution first, then any additional change.
In the [108 windows](data/windows.csv), `altered` counts score vectors
changed by C→B alone on that branch's current decisions.
`older_scores` counts further changes relative to C→B. In the
intervention arms `available` counts eligible decisions with enough
history and network width, and `different_age` counts unequal inputs.
The [hash receipt](data/records.json) binds the tables and the two
previous frames.

Both main workers reproduced the known 28 windows from zero. The
[verifier](verify.py) checked exact frames at 57,600 and 72,000,
genuine hidden states, all 542,154 inherited copies from 271,077
additional births with no new mutation, and every living ending.
The same-field repeat used the alternate mating implementation and
direct edits of a temporary history buffer in place of the first
chronological reconstruction. Every observation and full frame
matched.

From the repository root with Python 3.10+ and g++ with C++20 on
little-endian Linux, use new output directories. The first two
commands run offline from the retained data.

```bash
d=examples/research/duet/experience/filters/inheritance/outputs/older
python3 -BS "$d/verify.py"
python3 -BS -m unittest examples.research.duet.experience.filters.inheritance.outputs.older.test_older
python3 -BS "$d/run.py" raw-older --jobs 2
python3 -BS "$d/run.py" raw-older-alt --alt
python3 -BS "$d/verify.py" --raw raw-older --alt raw-older-alt
```
