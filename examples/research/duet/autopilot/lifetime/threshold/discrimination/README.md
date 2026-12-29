# One private value changes a decision nine shared meals later

[Roadmap starting point](../../../../../../../ROADMAP.md#start-here) ·
[D2](../../../../../../../ROADMAP.md#d2-learning-within-one-lifetime) ·
[Prior selection](../feasibility/README.md) · [Isolated body](../TRANSPLANT.md)

One selected Duet circuit retained a difference from the first two
meals across **nine more earned meals**. Transferring its private
state between matched bodies redirected the later decision. One
timing rule made the circuit correct on **90 of 90** completed
histories. Reversing the rule made it correct on **zero of 90**.

The original fixed probe failed. The favorable timing test came
later, after studying the circuit. When success instead required
remembering which scent predicted good food after a reversal, the
circuit changed **zero of 338** matched decisions at the acquisition
stock. A rule using the last outcome at that scent solved every
one of those two-sided comparisons.

This is evidence for a specific memory mechanism. It gives no
evidence that the donor evolved for these tasks or learned a new
scent meaning. All observations come from one historical donor
on the same isolated body. There are no new populations or founder
replicates here. D2 remains open.

## What was tested first

The [initial design](PLAN.md) used the policy, strands and initial
private state of UID 169945 from origin 1782119077. The live fixture
had UID 1, energy 16, health 96 and site zero. Each balanced order
was assigned anew. Earlier work informed lengths six and eight.
Ten and twelve were new lengths. A good gather earned 6 net and a
bad gather lost 8 net. Rest cost zero. No upkeep fee occurred on
this tape. Stock 75 was available at every original training step.
All training actions were chosen by the circuit. The first refusal
or death ended that path.

The even law made the terminal meal good if more good training meals
fell on even steps than on odd steps, counting from one. The odd
law reversed that assignment. Ties split weight equally. Each
quality was tested on a separate copy. Scores below sum energy
changes on the terminal offer over completed histories. Negative
ending balances on death remain in the ledger.

| Meals | Orders | Deaths | Refusals | Complete | Even law at stock 38 | Odd law at 38 |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | 20 | 6 | 0 | 14 | −6 | −20 |
| 8 | 70 | 28 | 0 | 42 | +46 | −108 |
| 10 | 252 | 162 | 0 | 90 | 0 | 0 |
| 12 | 924 | 654 | 190 | 80 | 0 | 0 |

At the original stock 38 and scent 0, every ten- and twelve-meal
completion rested. Neither length beat both constant actions.
Two additional probes came from the
[boundary control](CROSSOVER.md). One repeated training stock.
The other minimized the absolute gap between rest and gather with
private output silent. At a given length the stock was fixed before
using any history's private value. The circuit did not choose it.

The range column covers every native stock where complete histories
gave different choices on scent 0. Energy totals use the same orders
as the original probe.

| Meals | Crossover stock | Range | Even at 75 | Odd at 75 | Even at crossover | Odd at crossover |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | 29 | 18–40 | −14 | −14 | −6 | −20 |
| 8 | 41 | 30–53 | −42 | −42 | +46 | −108 |
| 10 | 54 | 43–66 | −230 | +50 | −110 | −40 |
| 12 | 66 | None | 0 | 0 | 0 | 0 |

At ten meals stock 38 still separated 75 gathers from 15 rests on
the secondary scent −15. The same split appeared on scent 0 at
stock 54. Under the even law the latter produced 50 correct choices
and 50 survivors. Resting always gave 55 correct and 90 survivors.
A strict even-majority rule gave 90 correct, all alive and +210
energy. Equal weighting of good and bad opportunities changes the
circuit's mean query gain from −110/90 to +1/11. Only 35 of the 90
actual offers were good.

## Why one common meal matters

The [phase test](PHASE.md) was designed after observing the above
conditions. The first private value stayed zero. The second started
at −18. Each surviving decision replaced it by minus the new energy
minus its old value. No clipping occurred in the completed prefixes.
After 2k balanced meals the second value was exactly

`h = −18 + 8k − 14g`

where g counts good meals on even steps. This identity follows
by subtracting each even-step balance from its preceding odd-step
balance. The circuit contributes −96 times the sign of h to gather
and nothing to rest. All seven scores were checked.

After ten meals h was 22 − 14g. Every one of the 90 survivors earned
one further good meal at maximum supply. The latest outcomes were now
bad then good for every history, energy was 12, and h became
**−34 + 14g**. At the new crossover stock 59, rest scored 277 and
gather scored 278 with private output silenced. The circuit gathered
exactly when g was at most two. The odd law made exactly those 55
offers good. The terminal assignment always used the ten-meal prefix.

| Rule after the common meal | Correct under odd law | Query energy | Energy change from start | Correct under even law | Query energy |
| --- | --- | --- | --- | --- | --- |
| Circuit, analytic reconstruction or strict odd majority | 90 | +330 | −30 | 0 | −440 |
| Gather, last quality or silent output | 55 | +50 | −310 | 35 | −230 |
| Rest or penultimate quality | 35 | 0 | −360 | 55 | 0 |
| Strict even majority | 0 | −280 | −640 | 90 | +210 |

All 90 survived every rule here. With equal label weights the
circuit's mean gain was +3 under the odd law and −4 under its
inverse. Even the favorable result failed to recover all energy
spent since entry. The extra meal changed age, energy and the
chosen test stock. To isolate private memory we intervened earlier
and compared bodies at the **same** age.

## Early transfer and delayed consequences

The [transfer design](EXCHANGE.md) kept all 176 pairs differing
by one adjacent swap before the last two training meals. Only 87
swaps changed which timing law predicted good food. Each body
kept its own earlier ledger. Immediately after the swapped pair
we left its private values alone, wrote them back, copied its
peer's values or reset both to zero. All copies earned the full
remaining sequence, including the common extra meal.

| Transfer on the 87 crossing pairs | Correct under odd law | Query energy | Correct under even law | Query energy |
| --- | --- | --- | --- | --- |
| Untouched or sham | 174/174 | +522 | 0/174 | −696 |
| Peer | 0/174 | −696 | 174/174 | +522 |
| Zero | 87/174 | −134 | 87/174 | −134 |

Under exchange 87 decisions shifted each way. All 174 survived
and all 16 present inputs matched. At the longest delay, all 14
crossing pairs switched both decisions. The remaining delay ranged
from three to nine meals. None of the 178 decisions on the 89
noncrossing pairs changed under exchange after the extra meal.
Before it, all 87 crossing pairs gathered on both sides, while
60 of the 89 noncrossing pairs distinguished the sides. The pairs
reuse orders. Their totals describe contrasts among 90 histories.

One longest-delay example used orders `1001011010` and `0101011010`,
where 1 denotes good food. After two meals both balances were 14.
The private states were (0, −10) and (0, −24). The next nine
balances matched step for step at 6, 12, 4, 10, 16, 8, 14, 6, 12.
The final private values −6 and +8 gave gather scores 374 and 182
against rest 277. Early exchange reversed both readouts. Reset
gave gather on both. The [full record](results.json) includes
the seven scores and the trajectory in each arm.

## Why the twelve-meal contrast vanished

Every original completion had h = +2 and exactly two good meals
on even steps. All 80 terminal labels were bad under the even law.
There is no two-class accuracy estimate here. Raising only training
stocks 11 and 12 to their caps of 127 and 113 retained those 80.
Among the 190 refusals this produced **175 further completions and
15 further deaths**. Total completion rose to 255 of 924. The
six observed private values ranged from −40 through +30.

On the even law at stock 66, the circuit earned +195 and the strict
even-majority rule earned +300. They tied on weighted accuracy at
202.5 of 255. The circuit gathered on the 105 parity ties, costing
one energy unit per tie in expectation and leaving 202.5 weighted
survivors against 255 for the strict rule. After the common meal
all 255 completed again. The circuit then matched strict odd
majority at stock 71, earning +600 under the odd law and −800
under the even law. Acquisition can remove a memory contrast.
More abundant training food can expose a body to more harm.

## The scent test

The two training scents 39 and 41 had opposite meanings in two
copies, then both mappings reversed halfway through training.
The quality order stayed fixed. All three copies, including the
neutral scent 40 control, had exactly the same completion and loss
patterns. On complete paths each step's energy and private update
matched. This circuit's updater reads energy and old private values.
When actions coincide, the updater has no additional input carrying
the identity of the predictive scent.

Across the new lengths 89 ten-meal and 80 twelve-meal orders saw
both qualities after reversal. Each supplied two scents and two
opposing mappings. At each tested stock policy, the 338 paired
choices had zero correct shifts, zero opposite shifts and 338
unchanged choices. There were 676 individual decisions.

| Rule | Correct | Query energy | Survived |
| --- | --- | --- | --- |
| Circuit or neutral history at stock 75 | 338 | −296 | 528 |
| Circuit or neutral history at 38 or crossover | 338 | 0 | 676 |
| Last outcome at the same scent, any probe | 676 | +2,028 | 676 |

Including the single ten-meal completion missing a final scent
still gave zero shifts across 340 pairs per probe. The external
rule defaulted to rest for unseen scents and got 678 of 680 right.
This comparison does not address training paths that encode a
cue by taking different actions, natural prevalence or repeated
learning across two reversals.

## Reproduce

From the repository root run

```sh
python3 -BS -m examples.research.duet.autopilot.lifetime.threshold.discrimination.run
python3 -BS -m examples.research.duet.autopilot.lifetime.threshold.discrimination.run --replay
python3 -BS -m unittest examples.research.duet.autopilot.lifetime.threshold.discrimination.test_discrimination
```

The first command reconstructs the archived rows from the strands
and [calibration](calibration.json). The second builds two disposable
native decision fixtures and compares every byte against the scalar
reference. Each build produced 93,683 order decisions and 38,320
transfer decisions, plus 14 calibration steps. No winning motor
scores tied. This is an isolated native CPU check, separate from
population execution. The engine is unchanged.

- [Orders](orders.csv) includes every assignment. A path records
  status, energy, second private value and available intact and
  silent action strings separated by slashes. C means complete.
  D and R include the first death or refusal step. The probe order
  is fixed, same, cross. Within each probe the neutral scent order
  is 39, 41, 0, 62, −15. A and B use 39 and 41. Abundant and extra
  branches use only crossover scent 0. A rest is 0 and a gather is 5.
- [Scores](scores.csv) records both timing laws and both scent
  subsets. Columns ending in 2 store doubled totals for half-weight
  ties. Delta starts before the query, change starts at entry.
  Equal columns weight the two terminal classes equally and stay
  blank when a class is missing.
- [Pairs](pairs.csv) lists every transfer time and the status of each
  side in untouched, sham, peer and zero order. [Effects](effects.csv)
  gives ordinary totals by delay and across delays. Action shifts
  compare each arm to its untouched copy. The order and pair tables
  contain SHA-256 digests of the full native transcripts.
