# A stored twin can become different when the original changes

The [weight transfer](SHARE.md) exactly preserves scores in a newborn
at fixed history. We changed one summed input coefficient on the old
template in both the expanded controller and a reference without a
duplicate. On the main grid the stored twin then changed a pairwise
memory score contrast in **21.69% of proposals**. Every origin had
at least one such case. This is measured exposure under an artificial
challenge. It says nothing about whether the change helps.

## Why this happens

Call the transferred motor vector t. The changed original has sign
u and the stored twin has sign v. The extra score relative to a
controller with the same change but no spare is proportional to
t × (v−u). All later original units are shared between the two
calculations. Only the new terminal unit differs. The effect requires
both a sign difference and unequal entries in t.

In an [archived example](background_1_16_31.json), the second unit
read the previous balance. A negative step at its sensor made it read
previous minus current. With both readings equal to one, its sign
became zero. The stored twin still gave a positive vote. These votes
differed on 486 of the 729 histories.

| Grid | Proposals changing a sign coefficient | Any contrast changes | Mean share of sequences affected per proposal |
| --- | ---: | ---: | ---: |
| 1,16,31 | 82.09% | 21.69% | 20.88% |
| 20,21,22 | 82.09% | 21.43% | 20.93% |
| 100,500,900 | 82.09% | 21.69% | 20.88% |

Each origin has equal weight. On the main grid, 26.42% of effective
changes altered a contrast under the corresponding reweighted sampling
of origins. In the 10 selected endpoint populations 19.89% of all
proposals altered a contrast. Just 33.49% changed an effective sign.
These are conditional properties of the archived sums. Allele phase,
which strand a mate contributes and its actual width are unknown.

## Two exact controls

With no output, the silent copy cannot affect scores. Alternatively,
define the spare's inputs by a reference to the current earlier unit
plus signed deviations, initially zero. With zero deviations the
two computations and their signs necessarily coincide. Both controls
give zero difference algebraically. The implementation uses that
identity for their totals and checks all seven action contributions
explicitly on 1,246 sampled cases per grid. It also checks that a
single incoming edit on the original background has exactly the same
effective sign for a relative copy as for a stored copy.

This relative rule requires an anchor index, stable evaluation order
and a defined response to loss of a partner or reference. If the
duplicate is deleted after physical weight transfer the original
can still lose part of its vote. The study never treats all later
variation as damage. Sometimes a change in response may be useful.

[Plan](BACKGROUND_PLAN.md) · [Code](background.mjs) · [Inputs](inputs.json)

| Grid | Per origin | Results | Examples |
| --- | --- | --- | --- |
| 1,16,31 | [Rates](background_1_16_31.csv) | [Means](background_1_16_31_summary.csv) | [Checks](background_1_16_31.json) |
| 20,21,22 | [Rates](background_20_21_22.csv) | [Means](background_20_21_22_summary.csv) | [Checks](background_20_21_22.json) |
| 100,500,900 | [Rates](background_100_500_900.csv) | [Means](background_100_500_900_summary.csv) | [Checks](background_100_500_900.json) |

Run `node examples/research/duet/experience/duplication/access/background.mjs`.
The analysis ran in JavaScript using public Git inputs. The filesystem replay later passed under Node.js 24.24.0.
