# Does a pause-sensitive choice help over a life?

This [held-out comparison](PLAN.md) starts with selected occupants of the
two [placement screens](../PLACEMENT.md). It asks whether their broader
behavior earns energy and sustains accurate choices in new lives. A
comparison against altered feedback tests the use of payment information
across the whole controller. It does not isolate a particular transition
or demonstrate that a cell learned two reversals.

## Read the evidence

- [Selection and summary](summary.json) lists eligibility in each
  cohort and origin, counts of assigned lives, and mean advantages by
  test ecology, origin and switch group. A group with zero examples has
  no estimated effect. Empty groups are never imputed as a pass or loss.
- [Representatives](selected.csv) gives the full table and ranking digest
  for each selected pool and arm. Occupant counts choose a representative
  within a pool only. The means give each representative equal weight.
- [Whole-life counts](scores.csv) gives the exact integer totals. Empty
  pool and arm fields denote a simple competitor. Fields for first and
  second changes cover up to 12 signed offers after each, including the
  changed one, clipped at the next change or horizon. Divide correct by
  scheduled for accuracy and net by starts for mean income. Divide alive
  by starts for survival. Surviving lives are censored at offer 192.
- [Paired comparisons](contrasts.csv) subtracts each control from the
  intact table. Accuracy differences are in percentage points and net
  differences in energy per start. Standard errors are computed from
  paired life differences. They do not account for selection of the best
  competitor, for related controllers or for common schedules across
  examples. A blank standard error means fewer than two lives. The
  strongest simple policies are chosen separately by metric in each
  test and switch group. Ties use lexical order. The pass flag uses
  unrounded counts and the [registered thresholds](PLAN.md).

The input arm labels are lowercase. **Between** and **After** in the
sampling formula have initial capitals. The group `ge2` means at least
two actual rule changes on the full assigned schedule, including events
after death. The complementary group is `lt2`. A misleading meal is not
a rule change. The first sampled sign supplies the prior, so a change
before offer one never counts. The separate `reached_second` count
records whether the cell was still alive to face the second change.
The all-lives row includes both groups.

An offer's counterfactual payment is drawn before any action. Silence and
death cannot alter the tape. In decoy mode a second independent rule and
payment stream follows the same schedule of pauses. In shuffle mode the
192 potential successes are uniformly permuted once before the start.
This can retain information through the tape's composition. In every
mode, a refusal or a blank supplies no positive signal. Real payments,
lethal losses and blank costs determine survival. The two interventions
can change later actions and hence future exposure. Estimates describe
a finite sample of new lives in the nonspatial food experiment.

## Reproduce

Run from this directory with Python 3.10 or later and its standard library.

```sh
python3 -BS test_utility.py
python3 -BS evaluate.py
```

The [tests](test_utility.py) use synthetic tables, custom schedules and
temporary inputs. They exercise the sample rule, empty groups, rollouts
from raw controller digits, intervention costs, actual switches and
paired comparisons. The [evaluator](evaluate.py) defaults to
the four placement CSV files in each of `../first` and `../repeat`, in that order.
Provide both paths positionally to override them. The default checks
the four evidence files byte for byte. Add `--write` to regenerate.

For a separate diagnostic, supply `--seeds FILE --out DIR --write`.
Each seed CSV row assigns one shared life across all examples and both
test ecologies. Use the header `schedule,payment,decoy,shuffle` and four
distinct nonnegative integers per row, with no reuse across rows.
The registered run uses the exact seed ranges in the plan. The callable
`evaluate(candidates, assignments)` accepts qualifying `Example` objects
and a list of four-integer assignments. It returns file contents in
memory and writes nothing.

## Observed comparison

All four selection strata supplied eight representatives. The
following averages use the 16 drawn from each home ecology, tested
in that ecology. Each faced the same 2,048 new schedules as its
controls. Accuracy counts correct decisions divided by all scheduled
signed offers, including those missed after death. It therefore
depends on survival as well as action quality.

| Home ecology | Feedback or policy | Scheduled accuracy | Survived | Net energy per start |
|---|---|---:|---:|---:|
| After | Actual outcome | 70.79% | 89.82% | 209.62 |
| After | Independent decoy | 16.31% | 7.16% | −56.19 |
| After | Shuffled | 13.98% | 2.80% | −64.63 |
| After | Strongest simple | 73.86% | 92.82% | 239.96 |
| Between | Actual outcome | 68.76% | 88.31% | 183.33 |
| Between | Independent decoy | 15.73% | 6.07% | −59.43 |
| Between | Shuffled | 13.59% | 2.24% | −65.14 |
| Between | Strongest simple | 72.17% | 91.85% | 218.05 |

True feedback helped. The home After advantage over decoy was
54.48 points. This includes the fact that the decoy often killed
the organism earlier. Relative to the strongest simple policy
the evolved examples were 3.07 points behind on average in After
and 3.41 points behind in Between. No representative passed the
joint ten-point accuracy and net-gain test in either test ecology.

The strongest simple policy for After cleared strength on blanks.
The winner for Between kept it. Both have a weak and a strong state
for each food. They begin with different foods. On these schedules
the After examples reached the second switch in 93.78% of all
starts. Their scheduled accuracy was 65.74% in the first change
window and 64.79% in the second, compared with 66.74% and 66.45%
for the best full-life comparator. The corresponding Between means
were 61.91% and 61.20%, compared with 55.84% and 57.26%. Performance
just after a reversal can differ from performance across the whole
life. These window contrasts are descriptive. Averages over the
same schedules or related examples cannot be counted as independent
replications.

[All schedules by group](scores.csv) · [Paired contrasts](contrasts.csv) · [Summaries](summary.json)
