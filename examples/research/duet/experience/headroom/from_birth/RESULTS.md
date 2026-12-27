# Two populations found a useful seven-tick delay while paying for it

With a personal charge from the first decision, **2 of 24** move
populations survived to 72,000. Both started with empty memory strands.
Both still survived when we replaced just the sixth or just the eighth
sign during high risk. Replacing the seventh instead killed them in
817 and 696 ticks. This is a demonstration in two specific histories.
**None of the eight planned population tests passed.**

The foraging policy, predictive sign, visible clock and growth operation
that can delay an existing output were supplied. This is a separate
experiment from the random-policy energy histories. One energy was due
per decision with probability equal to current width divided by 128.
The first decision was assessed, but empty circuits owed nothing.
[Plan](PLAN.md) · [reproduction and data guide](README.md)

## A comparison on fresh initial conditions

All five histories on each of the 24 keys reached the risk increase
at 57,600. The late arm kept storage free until that point, then paid
the same rate as the others. Width, depth fraction and signed response
are means giving each key equal weight. Depth counts agents with a
structural path from an input to contrasting outputs at least as long
as the predictive delay. The response is the net increase in gathering
under a positive seventh sign on matched decisions in the final 7,200
mild ticks. It includes movers who may have changed sites.

| Lag seven | Width at switch | Depth ≥7 | Signed response | Intact survival | Mean hard ticks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blank | 1.71 | 0% | 0% | 0/24 | 752 |
| Link | 1.61 | 0% | 0% | 0/24 | 747 |
| Move | 2.83 | 9.43% | +0.82% | 2/24 | 1,896 |
| Move capped at six | 2.03 | 0% | 0% | 0/24 | 799 |
| Move, late fee | 6.45 | 42.11% | +3.25% | 7/24 | 5,023 |

In the [trajectory comparison](TRAJECTORY.md), the paid move arm had
at least one such path at some mild census on **17 keys**. By the
switch only **nine** still had one. On two it had reached at least
half the population. Those were the two survivors. The late arm had
24, 22 and nine keys at those stages. A census can miss temporary
paths. The difference leaves room for both difficulty reaching the
delay and difficulty keeping it. The comparison cannot identify the
selective mechanism responsible.

The paid and late successes were **disjoint**. Starting from the same
random keys did not preserve the same families under a changed price.
Free development produced more survivors in this sample but lost both
of the paid arm's successes. A larger paired panel would be necessary
to resolve the survival difference at these rates.

## Complete primary test family

Each test uses the paired initial key, ignores ties in its two-sided
exact sign test and multiplies p by eight, capped at one. Wins favor the
first condition. Recent and older replace ages six and eight in paid
move challenges. The target replaces age seven. Each replacement uses a
fair sign which may equal the original. The private branches start at
the same switch state. They can diverge thereafter.

| Endpoint and comparison | Wins | Losses | Ties | Raw p | Adjusted p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Survival, move vs blank | 2 | 0 | 22 | 0.5000 | 1 |
| Survival, move vs link | 2 | 0 | 22 | 0.5000 | 1 |
| Survival, move vs six | 2 | 0 | 22 | 0.5000 | 1 |
| Survival, late vs move | 7 | 2 | 15 | 0.1797 | 1 |
| Survival, intact vs target | 2 | 0 | 22 | 0.5000 | 1 |
| Survival, recent vs target | 2 | 0 | 22 | 0.5000 | 1 |
| Survival, older vs target | 2 | 0 | 22 | 0.5000 | 1 |
| Signed response, move vs blank | 6 | 8 | 10 | 0.7905 | 1 |

The positive mean response in paid move hid eight keys with negative
responses, six positive and ten zero. Across 4,460,772 late mild probes
at cap six, changing the seventh sign never changed the chosen action.
No blank or link population changed a choice in the same comparison.
See [all outcomes](seven/origins.csv), [summary](seven/summary.csv),
[tests](seven/contrasts.csv) and [time series](seven/trajectory.csv).

## Two successes and a failure

After seeing the results, we selected the three largest signed
responses among the paid move histories. The table gives the number
of living agents with sufficient structural depth at tick 57,600,
their population's late signed response, and durations after the
increase in risk. Each of these populations had 512 living at the
switch. A check mark means the full challenge ended with agents alive.

| Seed | Depth ≥7 | Response | Intact | Replace 6 | Replace 7 | Replace 8 | Late fee |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4248554432 | 499 | +13.64% | ✓ | ✓ | 696 | ✓ | 693 |
| 4248525253 | 428 | +4.94% | ✓ | ✓ | 817 | ✓ | 928 |
| 4248437716 | 113 | +1.13% | 597 | 721 | 724 | 679 | ✓ |

In seed 4248525253, 14 of 507 agents had the structural depth at
14,400. The next two censuses found none. Seven had it at 21,600,
364 at 33,600 and 428 at 57,600. Across the intact challenge the
whole population paid 571,300 units of energy, produced 37,712 births
and finished with all 512 living agents carrying a path. Seed
4248554432 also ended with 512 such agents after 612,787 payments and
41,252 births. Their signed responses during high risk were +23.85%
and +23.23% respectively. The [six original case files](seven/examples)
include each matched late control. Run `check_examples.py` to verify
selection, counts and hashes against the full table.

## Shortening the delay changed which limits mattered

We repeated all five arms at a predictive lag of five on the same
24 keys. This predeclared descriptive panel moves the target within
the six-position cap. The risk levels, fees, arm definitions, point
proposal rule and temporal schedule stayed fixed. Changing the lag
also changes which site signs predict individual spoilage events.
The resulting histories need not share the same ecological paths.

| Lag five | Width at switch | Depth ≥5 | Signed response | Intact survival | Mean hard ticks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blank | 2.00 | 0% | −0.00004% | 0/24 | 810 |
| Link | 3.39 | 21.01% | +2.90% | 6/24 | 4,273 |
| Move | 4.22 | 48.52% | +7.35% | 14/24 | 8,856 |
| Move capped at six | 4.14 | 54.07% | +7.55% | 17/24 | 10,435 |
| Move, late fee | 6.66 | 85.15% | +11.78% | 22/24 | 13,294 |

**All 14 intact paid move survivors failed when the fifth sign was
replaced.** All 14 survived the sixth-sign substitution and 13 survived
the fourth-sign substitution. No intact failures were rescued. All 14
had a positive late response to the fifth sign. Three other keys also
had a positive response and failed. The two paid move successes at lag
seven also survived at lag five.

The six-position arm went from zero survivors with the delay outside
its reach to 17 with the delay inside. This is a useful control against
the idea that the cap always prevents survival. We only ran private
substitutions on the twelve-position move arm. We have no equivalent
test of fifth-sign dependence for the six-position survivors. No test
of superiority of a narrower cap or of either lag was planned.

See [the shorter-delay observations](five/origins.csv), [summary](five/summary.csv)
and [census trajectories](five/trajectory.csv). All 120 histories
also reached the risk increase here. The small negative blank response
comes from changes within a 7,200-tick window despite zero target depth
in the final census.

## Counts and verification

| Predictive age | Intact histories | Ticks | Decisions | Births | Decisions assessed for price | Units actually debited |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven | 120 | 7,133,217 | 3,477,586,026 | 20,450,422 | 2,793,123,392 | 38,584,849 |
| Five | 120 | 7,816,012 | 3,841,003,925 | 22,667,470 | 3,154,996,570 | 65,939,887 |

These totals include one development and one uninterrupted challenge
per treatment history. They exclude the 144 additional scoring branches
and all verification replays. The 24 initial keys recur across arms
and lags. The unassessed decisions are the free developmental windows
of the late arm. All 7,296 raw window records were validated against
the scheduled keys, populations, timings, mutations, price accounting
and decision counts. The full compact tables were regenerated and
checked. Six synthetic tests passed, including impossible responses
at the short cap and a failed establishment carried through all rows.

The [historical check](README.md) verified the 16 earlier panel
hashes, found no overlap with their 2,296 keys and reproduced all
28 comparable windows for seed 4140000019 under late pricing. That
run ended with 504 living. For new key 4248000031, index zero,
the alternate build matched all 40 move windows per lag, including
the extinction at lag seven and the 512 living at lag five.
No interrupted cases, replacement keys or technical retries were
required for these panels.
