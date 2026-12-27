# Two wirings, one step of energy memory

**Both evolved wirings can compare the current energy with the previous one.** One unit can simply store the last reading. The other solution contains a feedback loop whose older influences cancel after two updates. In late decisions, setting just the comparison unit to zero removed 98.99% of all gain-only gather responses with centered input and 99.96% with raw input. These percentages describe sampled choices. The replay does not add independent populations or test survival under a new intervention.

## How two different wirings implement one delay

The two units begin with zero alleles and zero state. Each receives only the latest ending energy, either raw or centered by subtracting 32. Both self-connections and both cross-connections can evolve. Input and internal coefficients take values −1, 0 and +1. State clips at ±1,023. The motor layer reads the sign of each state and adjusts the seven native action scores.

Call the comparison unit h, the partner k, the current reading x and the preceding reading y. Before clipping, the two updates are

    h′ = u x + a h + b k
    k′ = v x + c h + d k

The [exhaustive check](enumerate_paths.py) tried all 729 signed choices of the six coefficients. It asked whether either unit computes ±(x − y) independently of both older state values. Eight choices work by direct storage and eight use a loop, counting sign conventions and exchanges of the units. These counts say nothing about how often evolution visits each configuration.

| Wiring | Required coefficients | Comparison after two readings | Partner after two readings |
|---|---|---|---|
| Direct | a = c = d = 0, b v = −u, u = ±1 | u(x − y) | v x |
| Loop | v = 0, a = −1, d = 1, b c = −1, u = ±1 | u(x − y) | c u y |

The loop has a simple interpretation. Define p = h + c k in the loop and p = −b k in the direct circuit. In either case p′ = u x and h′ = u x − p. Both implement the same one-step delay in different coordinates before clipping. A cycle in this graph does not imply longer memory. The two wirings can still behave differently because their partners represent different readings and the motor layer acts on the two original signs.

## What the replay holds fixed

The [descriptive plan](ANATOMY_PLAN.md) selected the two unrestricted signed models after seeing partial results of the [larger comparison](FLEXIBLE_PLAN.md). We replayed all 96 origins in both models, including failures, with no additional development origins. Regular hosts used eligibility 31, eight-tick hazard blocks and risk 384 per 1,024. New mutation was disabled. Mating and segregation continued.

Every nineteenth tick we examined surviving individuals with two completed updates and a previous harvest of magnitude A greater than one. At fixed current energy E, the two prior energies E + 1 − A and E + 1 + A account for the one-unit metabolic debit. One was factual. Both replays kept native inputs, earlier internal state and action tie breaking fixed. Alternative histories need only satisfy the energy equation.

A gain-only choice means the agent would gather after the gain and decline after the loss. Loss-only reverses that pairing. The two interventions changed the scores of this one decision without feeding any result back into the world.

- **Comparison off** sets h to zero, retaining the replayed partner k.
- **Partner fixed** retains h and gives k its signed response to the current reading for both alternatives.

## Where the two wirings occurred

Early covers the first 1,800 host ticks. Late covers the next 5,400. At the end of each window, a majority requires more than half of all living individuals in a world to have that type. We classify the genotype even if its output would not change the winning action.

| Reading · window | Living worlds / 96 | Direct majority | Loop majority | Neither majority | Direct / loop / other individuals |
|---|---:|---:|---:|---:|---:|
| Centered · early | 76 | 35 | 23 | 18 | 17,167 / 11,137 / 2,941 |
| Centered · late | 63 | 35 | 25 | 3 | 17,760 / 12,506 / 1,038 |
| Raw · early | 41 | 30 | 10 | 1 | 15,230 / 4,747 / 272 |
| Raw · late | 40 | 30 | 10 | 0 | 15,290 / 4,677 / 17 |

The replay matched all 1,536 reference rows across the six donor windows and two host windows, including every demographic, harvest and decision counter shared with the original assay. Of 3,366,450 matched decisions, 2,881,698 carried a classified comparison. **Neither unit disagreed with its predicted numerical value on either history** in any of those classified pairs. This check covers the sampled values. Clipping can still break the identities elsewhere.

## Did the comparison cause the switch?

Each pair of counts below gives gain-only / loss-only gather choices. Other pairs either gathered in both replays or in neither. Removed counts the original gain-only responses that ceased to be gain-only when the comparison was set to zero. This last number is measured within the same decision. Partner-fixed counts are aggregate results of a separate intervention.

| Reading · window | Wiring | Matched pairs | Intact | Comparison off | Partner fixed | Removed |
|---|---|---:|---:|---:|---:|---:|
| Centered · early | Direct | 221,604 | 198,196 / 97 | 0 / 0 | 198,196 / 97 | 198,196 |
| Centered · early | Loop | 124,055 | 105,296 / 93 | 2,011 / 2,692 | 105,521 / 33 | 103,285 |
| Centered · late | Direct | 834,775 | 753,362 / 1 | 0 / 0 | 753,362 / 1 | 753,362 |
| Centered · late | Loop | 527,614 | 454,125 / 8 | 7,866 / 11,494 | 454,058 / 3 | 446,259 |
| Raw · early | Direct | 206,298 | 185,714 / 38 | 0 / 0 | 185,714 / 38 | 185,714 |
| Raw · early | Loop | 59,893 | 51,266 / 100 | 0 / 0 | 51,266 / 100 | 51,266 |
| Raw · late | Direct | 705,505 | 642,486 / 25 | 0 / 0 | 642,486 / 25 | 642,486 |
| Raw · late | Loop | 201,954 | 177,418 / 1 | 0 / 0 | 177,418 / 1 | 177,418 |

**The centered loop has a second source of prior information.** Its partner represents the previous energy relative to 32. The two histories can land on different sides of that threshold. After removing the comparison, 7,866 late gain-only choices survived and 11,494 choices became or remained loss-only. With raw energy both possible previous readings are positive, so the partner's sign cannot distinguish them in the verified pairs. The direct partner always represents the fixed current level.

The following denominators include every matched decision, including circuits outside the classifier. The last column divides removed responses by all matched pairs **within each origin**, assigns zero to origins without pairs and averages over all 96. This prevents a large surviving population from accounting for most of the estimate.

| Reading · window | All pairs | Unclassified gain-only / loss-only | Removed / all gain-only | Origins with removals | Mean fraction of all pairs removed |
|---|---:|---:|---:|---:|---:|
| Centered · early | 568,663 | 10,968 / 3,980 | 301,481 / 314,460 | 72 | 41.21% |
| Centered · late | 1,438,407 | 4,375 / 1,537 | 1,199,621 / 1,211,862 | 60 | 53.29% |
| Raw · early | 444,426 | 2,784 / 1,135 | 236,980 / 239,764 | 51 | 32.74% |
| Raw · late | 914,954 | 337 / 0 | 819,904 / 820,241 | 40 | 36.96% |

Unclassified choices were left alone. Some still respond to previous energy, so these two exact wirings do not exhaust the possible strategies. The observations include repeated decisions by related individuals and depend on prior survival, gathering and endogenous state.

## Four actual decisions

For each reading and type we show the lowest-index origin with a verified late example in which removing h broke a gain-only response. Each is the first such recorded decision for that origin and type. All four happened at host tick 1,812. The native action was rest after the hypothetical or actual loss and gather after the gain. Fixing the partner preserved this distinction in each example. Off indicates what the agent would gather with h set to zero.

| Reading · wiring | Source / host / individual | h index | (u, v, a, b, c, d) | Factual energy · intake | (h, k) after loss / gain | Off |
|---|---|---:|---|---|---|---|
| Centered · direct | 1300009413 / 1310009435 / 5027 | 1 | (−1, −1, 0, −1, 0, 0) | 54 → 48 · −5 | (6, −16) / (−4, −16) | Both |
| Centered · loop | 1300000081 / 1310000071 / 5706 | 0 | (1, 0, −1, 1, −1, 1) | 49 → 53 · +5 | (−6, −27) / (4, −17) | Neither |
| Raw · direct | 1300000081 / 1310000071 / 4860 | 0 | (−1, 1, 0, 1, 0, 0) | 82 → 84 · +3 | (4, 84) / (−2, 84) | Neither |
| Raw · loop | 1300011746 / 1310011776 / 5004 | 1 | (−1, 0, −1, 1, −1, 1) | 23 → 26 · +4 | (5, 31) / (−3, 23) | Neither |

For the centered loop, the real gather increased energy from 49 to 53 after paying one unit. Losing the same five units would require starting at 59 to finish at 53. The comparison unit therefore read +4 versus −6. The partner read −17 versus −27, both negative, so its sign alone could not separate these cases. Removing the comparison eliminated gathering on the good history. In the centered direct example the same intervention instead allowed gathering on the bad history.

## Reproduction

The archived replay used `d083b0b17e5475013488db24fb0aa42b2cb6efa3`. Use the complete `flexible.csv` and `anatomy.csv` from the two studies. From this directory run

```sh
python enumerate_paths.py > table.csv
python anatomy.py anatomy.csv --flexible flexible.csv --score-only
python interpret.py anatomy.csv --flexible flexible.csv > summary.csv
python interpret.py anatomy.csv --flexible flexible.csv --examples > examples.csv
```

The example file contains all 242 recorded cases and the predicted internal values under both matched histories. Model 0 is centered and model 1 raw. In the two modified gather masks, bit zero denotes gathering after loss and bit one after gain. The [plan](ANATOMY_PLAN.md) includes the command to recreate the replay.
