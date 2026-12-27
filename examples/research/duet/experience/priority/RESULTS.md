# Admission priority changes who gets to reproduce

At minimum 60, reversing admission priority added just **52 births**
across 40 matched histories. Yet **386,096 more newborns went on to
become parents** before the food hazard increased. The choice of
parents mattered even where the net number of births barely changed.
Reverse priority also increased the late response to energy gains.
Its survival advantage fell short of the planned test.

## What changed

The [plan](PLAN.md) reuses the 40 origins and 80 native histories
from the [allocation study](../gate/RESULTS.md). It adds lottery and
reverse priority at each of two energy thresholds, giving 160 new
histories. All comparisons use **40** seed-level differences. The
native controls provide no new replication of the threshold effect.

For 57,600 ticks the limit was 512 with four cardinal partners.
The prepared foragers started with empty memory, free storage and a
visible clock. Both parents had to rest, meet the minimum and choose
one another. The price remained 15 per parent. Only after each
contested site had a winner could the intervention change a decision.
When fewer population slots remained than site winners, the rule
selected which winners to admit.

* **Native** takes the smallest leader IDs. The leader is the
  lower-ID parent in a couple.
* **Lottery** ranks leaders by a separate deterministic random draw
  using seed, tick and leader ID, breaking ties by lower ID.
* **Reverse** takes the largest leader IDs.

All selected births still commit in ascending leader ID order. Other
uses of ID priority remain. From 57,600 through 72,000 all populations
use native admission, minimum 60 and spoilage risk 384/1024 in place of
144/1024. All reached the switch. Every challenge copy restricted to
two readings died. Those copies are paired continuations of the same
sources.

## What priority did on the same opportunities

On each intervention's actual pre-birth states we separately computed
whom native priority would admit. The count was identical on every
tick. Only membership could change. Ages are ticks lived by accepted
leaders, measured at admission and averaged over **all** mild births
within each seed. The two age columns use the same opportunities.
The earlier native histories did not measure age.

| Minimum | Rule | Excess ticks | With openings | Births on those ticks | Replaced | Share of all births | Leader age | Same-state native age |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | Lottery | 54,941 | 52,687 | 177,565 | 156,511 | 84.30% | 216.49 | 356.07 |
| 40 | Reverse | 54,985 | 53,004 | 185,574 | 184,069 | 95.11% | 106.94 | 360.16 |
| 60 | Lottery | 33,339 | 31,822 | 104,605 | 79,860 | 46.26% | 206.64 | 281.70 |
| 60 | Reverse | 34,045 | 32,537 | 107,115 | 100,469 | 57.48% | 169.79 | 296.95 |

All entries are means over 40 histories. Excess ticks had more
winners than remaining slots. Only those with at least one opening
offered a choice. Replaced counts admissions that would go to a
different couple under native priority. The percentages average
within-seed fractions over all mild births, including uncontested ones.
A leader can appear more than once. Two IDs assigned on the same
tick can also have the same age.

## What changed over full histories

Each row sums mild births and distinct newborns that had at least
one child by 57,600, including children born in later windows. Late
births have less time to qualify. The percentage is the mean of the
40 within-seed fractions. Response is the mean signed fraction of
probes in the last 7,200 mild ticks that favor gathering after a
gain over gathering after a loss, in percentage points (pp).

| Minimum | Rule | Births | Became parents | Fraction | Response (pp) | Survived / 40 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 40 | Native | 7,506,843 | 3,582,898 | 47.72% | 4.75 | 6 |
| 40 | Lottery | 7,427,475 | 4,336,102 | 58.38% | 6.18 | 4 |
| 40 | Reverse | 7,741,196 | 4,998,335 | 64.57% | 19.82 | 13 |
| 60 | Native | 6,968,824 | 3,540,826 | 50.81% | 17.37 | 18 |
| 60 | Lottery | 6,882,981 | 3,728,852 | 54.16% | 18.39 | 14 |
| 60 | Reverse | 6,968,876 | 3,926,922 | 56.33% | 31.62 | 21 |

The 52-birth difference is a net total. Individual histories
diverged, and a switch in who breeds can change later availability
of food, partners, offspring traits and open sites. The identical
instantaneous counts do not imply identical totals over time.

## Planned tests

The first four outcomes for each rule average its difference from
native across the two thresholds within seed. Only leader age uses
the same-state reference above. The survival interaction subtracts
the native 60-minus-40 contrast from the corresponding intervention
contrast. Plus and minus indicate the sign of the difference,
including negative signs for younger leaders. Exact two-sided sign
tests drop ties and multiply p by ten, capped at 1.

| Rule | Outcome | Mean difference | Plus | Minus | Tied | Adjusted p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Lottery | Leader age | −107.32 ticks | 0 | 40 | 0 | 1.82 × 10⁻¹¹ |
| Lottery | Became parents | +7.00 pp | 40 | 0 | 0 | 1.82 × 10⁻¹¹ |
| Lottery | Response | +1.23 pp | 17 | 23 | 0 | 1 |
| Lottery | Survival | −7.50 pp | 9 | 13 | 18 | 1 |
| Lottery | Survival interaction | −5.00 pp | 9 | 11 | 20 | 1 |
| Reverse | Leader age | −190.19 ticks | 0 | 40 | 0 | 1.82 × 10⁻¹¹ |
| Reverse | Became parents | +11.18 pp | 40 | 0 | 0 | 1.82 × 10⁻¹¹ |
| Reverse | Response | +14.66 pp | 30 | 10 | 0 | 0.0222 |
| Reverse | Survival | +12.50 pp | 15 | 6 | 19 | 0.784 |
| Reverse | Survival interaction | −10.00 pp | 12 | 15 | 13 | 1 |

Both interventions passed the predicted age and parenthood tests.
The lottery failed both response and survival. Reverse priority
passed for response only. **Neither intervention passed the joint
preparedness criterion.** Neither interaction established a change
in the survival effect of the mating threshold. The data do not
establish an optimal priority rule.

## Food, related parents and losses

These are descriptive means per mild history. Food is net signed
harvest per living decision. Full is the fraction of ticks ending
without a vacancy. Denied counts winning proposals turned away for
lack of space. The next two columns count births where one parent
was the other's parent, or both parents shared at least one parent.
The categories overlap. Kin counts either relation once per birth.
Deaths include all causes.

| Minimum | Rule | Food | Full | Denied | Parent–child | Shared parent | Kin | Deaths |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | Native | .645 | 95.2% | 1,510,430 | 72,303 | 32,577 | 49.62% | 187,415 |
| 40 | Lottery | .655 | 95.6% | 2,070,006 | 59,313 | 41,097 | 47.09% | 185,431 |
| 40 | Reverse | .682 | 95.7% | 1,367,109 | 71,813 | 59,926 | 54.74% | 193,274 |
| 60 | Native | .731 | 60.8% | 493,698 | 67,568 | 41,804 | 52.99% | 173,965 |
| 60 | Lottery | .738 | 58.7% | 665,451 | 63,517 | 44,953 | 52.57% | 171,819 |
| 60 | Reverse | .750 | 60.3% | 488,934 | 67,593 | 50,054 | 54.92% | 173,966 |

Reverse priority increased the share of births between close
relatives in both settings. Lottery reduced that share even as more
newborns became parents. All six groups finished the mild period at
512. Consequently mild deaths equal births minus 256 per history.

## Checks and reproduction

The two control tapes matched the allocation panel's native records
at minima 40 and 60.
On all 9,028 sampled mild ticks in the added histories, a separate
full sort reproduced which couples got a slot, their commit order
and the child sites. Window checks account for vacancies, denials,
delivered births, age shifts, and the return to native priority.

From the repository root, use Python 3 and a C++20 g++ compiler.
First produce or extract the [gate panel and controls](../gate/RESULTS.md)
in `results/gate`. For an archive containing both studies, run the
test and analysis only, using a fresh destination for the summaries.

```bash
d=examples/research/duet/experience/priority
mkdir -p results/priority
python3 -BS "$d/test_priority.py"
python3 -BS "$d/run.py" results/priority/controls.csv --controls
python3 -BS "$d/run.py" results/priority/panel.csv --jobs 2
python3 -BS "$d/analyze.py" results/priority results/gate results/priority/res
```

The analysis verifies both controls, imports only the matched
512-limit four-neighbor native histories and writes `origins.csv`,
`arms.csv` and `effects.csv`.
