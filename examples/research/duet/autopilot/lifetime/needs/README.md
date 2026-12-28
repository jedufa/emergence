# What changes an individual's first action?

**Visible food stock had the clearest effect on gathering.** At the
same site and history, moving from 8 stock to abundant food turned
861 of 1,008 matched choices into gathering. No comparison went the
other way. Lowering energy gave a mixed result. Twenty-five individuals
gathered more often at low energy, 29 less often and 72 equally often.

These are [one-step substitutions](PLAN.md) on the first observation
of the [living study](../living/README.md), with 512 assigned origins,
384 earlier losses, two entry losses and 126 entrants. Every entrant
contributes the same number of matched comparisons. There are no new
founders. Changing a reading here does not change the body, price,
hazards or past experience. Some combinations may never occur naturally.

## Immediate sensitivity

| Change | Matched pairs | Different winner | Individuals with a change /126 | Gather only at low | Gather only at high |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock 8 to abundant | 1,008 | 921 | 120 | 0 | 861 |
| Energy 16 to 128 | 2,520 | 269 | 88 | 49 | 51 |
| Health 16 to 96 | 2,520 | 372 | 97 | 65 | 151 |
| Scent feature −16 to +16 | 2,520 | 418 | 92 | 31 | 143 |

Each energy comparison matches health, scent and stock, and so on.
The stock contrast uses both native stock inputs. All seven actions
compete. In 76 individuals every factor changed at least one decision.
Another 27 responded to multiple factors, 17 only to stock and six to
none of the four on this grid. Removing the private contribution
changed 298 of 5,040 choices across 35 individuals. Stock sensitivity
remained strong, with 918 of 1,008 winners changing. See [all score,
order, tie and action counts](data/totals.csv) and [per-UID results](data/individuals.csv).

A health-sensitive response need not repair damage. The isolated
[physical action step](../../../../../../engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu)
offers energy from unspoiled food, no second replenishable health
resource and no neighbor to attack. The route also exposes age,
identity and clock parity, other occupancy and local hazards. Direct
upkeep is compensated in the current policy score, then changes actual
energy. The private recurrence can receive the resulting balance on
survival. We cannot infer successful regulation from these contrasts.

## Can one older reading change the winner?

In the [separate follow-up](HISTORY_PLAN.md), keep all current inputs
factual. Change only one historical input to private memory. A wide
contrast uses 16 versus 128. A local contrast uses one unit below
versus one above the original, floored at one. Both preserve the same
subsequent stream. These interventions need not correspond to feasible
energy paths. The most recent private input normally equals current
energy, so the intervention deliberately separates the two channels.

Across all 11 positions, **10 of 126** changed a winner somewhere
under the wide contrast, five switching directly between rest and
gather. Only two changed a winner under the local contrast, one
switching between the task actions. Simply silencing all private
output on the five factual contexts changed 37 of 630 choices across
22 individuals. Removing an entire contribution and varying one
experience answer different questions.

| Recency, newest = 1 | Wide, changed UIDs | Wide, changed choices /630 | Local, changed UIDs |
| --- | ---: | ---: | ---: |
| 1 | 8 | 22 | 2 |
| 2 | 6 | 14 | 2 |
| 3 | 6 | 19 | 0 |
| 4, 6, 8 or 10, each | 4 | 11 | 0 |
| 5, 7 or 9, each | 6 | 19 | 0 |
| 11 | 6 | 17 | 0 |

All six effects at recency 11 extended beyond the individuals' row
counts. With diagonal links disabled, none persisted beyond that
limit. In world 1783887071, UID 165720 had four rows. With ten later
readings held fixed and stock 64, changing the oldest input from 16
to 128 moved its second private value from +2 to −110. Rest fell
from 345 to 153 while gather stayed at 263. This is a causal change
in a score replay. No learning or adaptive advantage follows.

## Verification

The full [input records](data/entries.jsonl) match the living
transcript digests. Both native actors and the dense reconstruction
agreed on all 123,354 updates. The [lag table](data/lags.csv),
[per-UID contrasts](data/effects.csv) and [every changed example](data/examples.jsonl)
keep values, signs, scores and actions distinct. From the repository root

```sh
python3 -BS -m examples.research.duet.autopilot.lifetime.needs.run
python3 -BS -m examples.research.duet.autopilot.lifetime.needs.history --replay
```

Omit `--replay` for scalar verification. Pass `--main` to the first
command with a fresh living study's main transcript directory to
re-extract the original entries.
