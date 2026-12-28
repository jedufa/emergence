# Evolution found the third reading without a supplied delay

**Six of 96 populations survived after developing in a three-phase
habitat. Each lost survival when the third preceding harvest was
replaced by the latest one. All six survived equivalent disruption
of either adjacent reading.** This pattern carried over to three
new food fields for each selected population. Only one of 96
survived the original four-phase schedule, with dependence on
multiple readings.

The earlier [timing test](../../feedback/timing/README.md) supplied
a useful delay after development. Here each population started with
random native policies and empty additional memory. Every agent could
receive its own signed harvest and energy. No field phase, desired delay or preferred action was provided.
Ordinary features such as age were retained. Development, inheritance and the later
challenge all occurred in the same period, starting from the first
tick. The replacements were separate private scoring tests after
evolution. They were never applied in the intact populations.

## The same 96 starting keys under three schedules

We used the even-indexed half of the [192-key experiment](../README.md).
The two-phase rows are existing results for that subset. We began
the [three-phase run](PROTOCOL.md) after seeing most of that study.
The [four-phase extension](FOUR.md) followed while the three-phase
run was underway. These are exploratory comparisons.

| Period | Alive at 2,400 | At 57,600 | Intact at 72,000 | Replace second | Replace third | Replace fourth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 27 | 22 | 20 | 0 | — | — |
| 3 | 35 | 28 | 6 | 6 | 0 | 7 |
| 4 | 31 | 27 | 1 | 0 | 0 | 0 |

Only the indicated past **harvest** is replaced with the latest for
scoring. The two-phase study's separate third-energy intervention
does not belong in this table. All continuations use true histories,
their own descendants and the original high-risk fees, with mutation
off. A surviving population has at least one living agent after 14,400
such steps. Three keys survived intact under both the two- and three-phase
rules. One survived both the two- and four-phase rules.

More entrants reached the challenge under the longer schedules,
yet survival became rarer. At a fixed site, harvest risk comes from
one of d alternating streams that changes in blocks. Observations d
steps apart share a stream. Increasing d changes realized hazards
and the duration of a block in world ticks as well as the memory
needed to revisit it. The table cannot isolate a single environmental
cause of the decrease.

## Strength and limits of the finding

* The three-phase intact versus third-replacement contrast was six
  gains and zero losses among 96 starts. The raw two-sided exact
  sign probability is 0.03125. The five-test adjustment gives
  **0.15625**. None of the five comparisons on either schedule
  passed its own correction. See the [three-phase tests](data3/tests.csv)
  and [four-phase tests](data4/tests.csv), including the check across
  ten comparisons. We have repeatable cases and limited evidence
  about their prevalence.
* The single four-phase survivor, 2815766213, died under every
  substitution. That result cannot identify a dedicated fourth-lag
  rule. The scoring tests can disrupt combinations of observations.
  The extra three-phase survivor under fourth replacement was
  2815450927. It also features in the additional field checks.
* Replacing the second observation in the three-phase cohort altered
  11,695,161 score vectors across the branches. Replacing the third
  altered 174,087. The latter intervention eliminated survival.
  Counts depend on time at risk, early extinction and the number
  of agents. Frequent score changes alone are a poor indicator of
  which observation the population needs.

## New food fields

The [field replay](fields/PROTOCOL.md) kept all eight source histories
with at least one success under any scoring rule. Each was replayed on
three new food fields with its original number of phases. Only the
seed controlling the food sequence changed. The development, frozen
boundary, non-food randomness and cost rules remained fixed. These
are repeated tests of the same populations.

| Source group | Intact | Replace second | Replace third | Replace fourth |
| --- | ---: | ---: | ---: | ---: |
| Six three-phase intact survivors | 18/18 | 18/18 | 0/18 | 18/18 |
| Additional three-phase case 2815450927 | 3/3 | 1/3 | 0/3 | 1/3 |
| Four-phase case 2815766213 | 1/3 | 0/3 | 0/3 | 1/3 |

The extra case shows how a substitution that helped once can hurt
elsewhere. It would be premature to describe the fourth observation
as harmful. The [per-origin counts](fields/data/summary.csv) and
[96 records](fields/data/main.csv) include failures.

The [connection census](paths/README.md) examines every entrant,
including those that went extinct in the challenge. It separately
measures how often actual decisions used an observation of that age.

## Reproduction and corrections

The first three-phase attempt stopped at an assertion before any
experimental step because a legacy diagnostic stored only two site,
amount and fee readings. Its two-phase control passed. A separate
observer tape now has the required length, preserving the old records
and snapshot format. It checks amounts against the recorded intake.
All analysis uses the corrected driver. The controller never reads
the new diagnostic tape.

The [three-phase](data3/main.csv) and [four-phase](data4/main.csv)
panels executed 2,054,885 and 1,748,747 ticks, excluding repeats.
Both builds reproduced the original two-phase control. Five and four
assignments respectively repeated in alternate builds, including two
entrants per schedule. Every selected field replay matched the complete
original record before contributing its extra branches. These executed
963,285 additional challenge ticks. One example of each of the three
original patterns was repeated under the alternate compiler settings.

Run from this directory. The first two commands audit existing data.
Use empty output directories for new simulations.

```bash
python3 -BS analyze.py
python3 -BS fields/analyze.py
for mode in main alt
do
  python3 -BS study.py /tmp/duet-three --mode "$mode" --jobs 4
  python3 -BS four.py /tmp/duet-four --mode "$mode" --jobs 4
  python3 -BS fields/study.py /tmp/duet-fields --mode "$mode" --jobs 4
done
python3 -BS analyze.py --period 3 --data /tmp/duet-three --record
python3 -BS analyze.py --period 4 --data /tmp/duet-four --record
python3 -BS fields/analyze.py --data /tmp/duet-fields --record
cmp data3/main.csv /tmp/duet-three/main.csv
cmp data4/main.csv /tmp/duet-four/main.csv
cmp fields/data/main.csv /tmp/duet-fields/main.csv
```
