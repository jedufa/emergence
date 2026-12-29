# The same memory row changed two choices in opposite directions

29 December 2026 · [Case selection](CASE.md) · [Decision record](case.json) ·
[All gaps](README.md)

A controller vanished at tick 61,501 and returned at 62,595. During
the **1,094 missing boundaries** not one individual held that sequence
pair. The following two lives had the strongest minimum delay on the
two sides of a complete absence. The second carrier was born 17 ticks
after the return. Several holders can appear in the same episode.

| Observation | Before loss | After return |
|---|---:|---:|
| Born | 59,416 | 62,612 |
| Choices observed | 389 | 396 |
| One edited update | 45 | 55 |
| Original private balance | 133 | 71 |
| Substitute previous balance | 148 | 68 |
| Intervening common updates | **288** | **312** |
| First different choice | 334 | 368 |
| Decision tick | 59,750 | 62,980 |
| Original rest vs gather scores | 260 vs 258 | 104 vs 110 |
| Edited rest vs gather scores | −124 vs 66 | 488 vs 302 |
| Original winner | Rest | Gather |
| Edited winner | Gather | Rest |

The same-transition prediction failed. The common-row prediction
passed. Of six internal rows, **only the fourth changed sign** at each
decision. Moving its contribution alone between the two score vectors
in each direction transferred the winner strictly in both lives.
Neither decision affected parentage in the archived one-tick assay.

Each private state started at zero. The first changed input, score
difference and circumstances were local to each life. The comparison
is selected for a large effect. The time without a living match
measures a population gap. The delays are measurements within two
individuals. They must not be added together.

## Reproduce

Use the [archived inputs](README.md#reproduce). The command with
`--capture` creates two historical recordings and requires byte
agreement. Omit that option to reuse a verified private directory.
Sparse and dense scoring must recover every native action and the
first substituted winner, as well as both margins.

```sh
traces=$(mktemp -d)
python3 -BS -m unittest "$m.test_case"
python3 -BS -m "$m.case" --work "$work" --observations "$observations" \
  --parentage "$parentage" --traces "$traces" --capture
```
