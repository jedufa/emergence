# Does an older reading affect the same agents when extra timing is disabled?

We can now ask how a particular stored observation changes an agent's
motor scores. This is separate from changing the observation throughout
a population's future. Here we hold the individual, its inputs, its age
and both inherited strands fixed. We recalculate the same decision four
ways at tick 57,600, before any challenge decision.

## What the earlier histories showed

In the five histories that survived with and without extra timing on both
fields, **364 agents** responded to third-harvest substitution under both
timing rules. **262** of those had exactly the same change in relative
scores. Among the 16 histories that lost both fields when timing was
flattened, **577** agents responded under both rules but only **18**
had the same change.

These are pooled counts of related agents. They do not measure independent
replications. The difference suggested a forecasting rule. It also exposed
a counterexample. In history **1687442348**, one of 512 live agents met
the exact-change criterion, yet the population survived both flattened
challenges. See [all 31 entry rows](data/entries.csv) and the separate
[population interventions](../readings/README.md).

| History group | Founders | Live | Unequal readings | Usual | Flat | Both | Same |
|---|---:|---:|---:|---:|---:|---:|---:|
| Matched, survived both fields and lost both after flattening | 16 | 8,192 | 2,620 | 2,163 | 614 | 577 | 18 |
| Matched, survived both fields under both timing rules | 5 | 2,560 | 855 | 563 | 407 | 364 | 262 |
| Remaining matched entrants | 6 | 3,071 | 842 | 58 | 36 | 35 | 23 |
| Earlier signed reference 1647796272 | 1 | 512 | 136 | 36 | 30 | 30 | 30 |
| Energy-only 1667406903 | 1 | 512 | 256 | 113 | 0 | 0 | 0 |
| Energy-only 1647111814 | 1 | 512 | 285 | 124 | 15 | 13 | 2 |
| Paid sham 1668221172 | 1 | 512 | 274 | 169 | 169 | 169 | 169 |

The three energy histories use the fourth balance. Their [challenge
comparison](../balance/README.md) is separate. As a control, the paid
sham cannot use extra timing and every measured response was unchanged
by disabling it.

## What is counted?

The [reader](audit.py) replaces the third harvest, or the fourth balance
for energy-only histories, with the most recent reading of that same input.
**Unequal** counts agents old enough to have both readings and with
different values. A young agent or an unchanged input contributes zero
responses and stays in the live population denominator.

For each of seven actions we sum the sign of each hidden row times
its two motor coefficients added together. We work per unit of gain and
subtract the first action's score from the other six. A common shift of
all scores cancels. We compare substitution with no substitution under
each timing rule separately.

- **Usual** and **flat** count nonzero changes of this six-number vector
  under normal timing and with extra timing removed, respectively.
- **Both** counts individual agents responding in both comparisons.
  **Same** requires both and exactly equal signed changes on all six
  components. Different underlying calculations can give the same result.
- **Responsive** in the CSV is the earlier synthetic impulse test. It
  asks whether any row with a motor contrast responds to a unit input at
  the target delay when all other inputs are zero. The reader reproduces
  the archived count for every history and also reports it under flat
  timing. A row can respond to the impulse while the agent's real
  observations produce no change.

The score comparison does not account for site constraints or motor
selection. A change need not alter the actual choice. Neither this test
nor the survival forecast can identify learning during an individual's life.

## Forecast on previously unseen outcomes

**Insufficient evidence.** The forecast flagged three of 33 measurable
populations. It found both that survived on both fields without extra
timing. It also flagged one that survived on just the original field.
There were only **two actual positives**, below the minimum of four in the
[forecast plan](PLAN.md). The result offers no basis for filtering
Autopilot assignments or changing the cutoff.

The [plan was published](https://github.com/jedufa/emergence/commit/a24276452fdac11a5261d959451776acf31d6855)
while the separate [signal experiment](../signal/README.md) was running
and before reviewing its outcomes. That experiment's single registered
test, its 128 assignments and both conditions stay unchanged. This
exploratory exercise uses its intake arm. It adds no new founders. All
95 early losses are in the [128-row table](data/forecast.csv). They have
no live controller at entry and contribute no classification credit.

The target required a positive population in **both** challenge fields
with extra timing disabled at scoring. Every entrant had 512 living
agents. The proposed rule required at least 5% with exactly the same
nonzero change under both timing rules. The simpler rule required at
least 5% responding under both, regardless of vector equality.

| Rule | True positives | False positives | True negatives | Misses | Sensitivity | Specificity | Accuracy | Predicted positives also surviving both intact fields |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Same change | 2 | 1 | 30 | 0 | 2/2 | 30/31 | 32/33 | 3 |
| Both respond | 2 | 12 | 19 | 0 | 2/2 | 19/31 | 21/33 | 14 |
| Always loss | 0 | 0 | 31 | 2 | 0/2 | 31/31 | 31/33 | 0 |

Always predicting loss gets 31 of 33 right. The proposed rule gains
one correct classification. Its only false alarm actually had **more**
agents with the same change than one true positive. A higher threshold
would not separate the three. The two positive examples say little about
sensitivity in future cohorts.

| Flagged by the proposed rule | Active | Both | Same | Flattened fields survived |
|---|---:|---:|---:|---|
| 1707229982 | 512 | 108 | 50 | Both |
| 1707772828 | 512 | 77 | 65 | Original only |
| 1708563495 | 512 | 90 | 70 | Both |

The [full forecast](data/forecast.json) lists each miss and false alarm
for all three rules with the observed counts. The classifications for
1707772828 and 1708410082 illustrate why a single field cannot substitute
for the two-field target. See the [signal table](../signal/data/intake-main.csv)
for field-specific endpoints.

## Verification

The [backward reconstruction](../readings/cells.py) checked every live
hidden value and queued transmission before the score comparisons. An
[independent reader](forward.py) then advanced the actual queues from
the oldest retained update to the newest. It compared both builds'
snapshots, the nine counts and a digest over agent IDs, flags and both
six-number changes in native living-slot order. This verified 15,871
live agents from the 31 earlier histories and 16,896 agents in the
33 new entries. These are counts of records within histories.

Replaying all 33 live entrants across both builds, checking every parent
counter and digest and running the independent checks took about 458
seconds on four CPU workers on 28 December 2026. The [input receipt](data/forecast-inputs.json)
records the source and input hashes. The public audit checks canonical
tables, census constraints, predictions and denominators. It cannot
reconstruct private snapshots from the hashes. For that check rerun
[readings](../readings/README.md) and [balance](../balance/README.md) and
supply their raw roots in the second block below.

```sh
d=examples/research/duet/experience/duplication/delay/matched/routes
python3 -BS -m tools.eiel assist investigate routes
python3 -BS -m tools.eiel assist investigate forecast
python3 -BS "$d/test_routes.py"
```

With those two private roots, create new private output directories.
The forecast command runs both CPU builds against the verified signal
tables. It leaves every case snapshot on disk.

```sh
work=$(mktemp -d)
python3 -BS "$d/audit.py" --replay "$READINGS_ROOT" "$BALANCE_ROOT" "$work/entries"
cmp "$work/entries/entries.csv" "$d/data/entries.csv"
python3 -BS "$d/forecast.py" --replay "$work/forecast" --jobs 4
python3 -BS "$d/forward.py" "$READINGS_ROOT" "$BALANCE_ROOT" --signal "$work/forecast"
cmp "$work/forecast/forecast.csv" "$d/data/forecast.csv"
```
