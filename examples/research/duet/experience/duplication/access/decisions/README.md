# When can a single edit change a real choice?

The archive omits the native part of the controller scores. Two observed
choices with a common native state still constrain those scores. In one
case they prove that a private edit would turn an attack into gathering.
We tested possible edits on the recorded inputs. The edits did not occur
in these runs. No action was chosen as an evolutionary target.

## Worked case

[The record](examples.json) concerns agent 171456 in field 4082144908,
step 57,605. It had three balances, most recent first, of 34, 28 and 36.
The two actual branches chose attack (6) and gather (5). In the second,
the memory terms for 5 and 6 were −192 and 288. The common native score
for 5 therefore exceeded that for 6 by at least 480. Give the first
controller a [relative spare](../CROSS.md) of zero-based unit 1 and
decrease the spare's sensory input by one. The new terms for 5 and 6
are 0 and 288. Gathering now beats attack by at least **192 points**.
Relative to the second branch, gathering gains strictly against every
other competitor too. It must win. Nothing here determines what the
agent or its offspring would have done later.

## How often could we prove a change?

One selected origin, nine fields, 27 pairs, 54 decisions. All 18 at
the width ceiling are retained as ineligible. On the other 36 we tried
five templates, 13 positions and both directions, including clipped
proposals. The initial [strict test](../CHOICES_PLAN.md) forced 72
changes with relative correction. Sixty are repeats of ten proposals
on 171456 at step 57,605 across three fields and two comparisons.
The 72 cover five field/step/identity events, three distinct inputs
(phased strands, balances, scores and action), and two agent IDs.

A [follow-up](TIES_PLAN.md) used the first maximum in the host
[controller](../../../../../../../engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu)
and the [mask assertion](../../../assembly/linkage.hpp). For every
potential winner we solve the integer inequalities of both observed
choices and the proposed one. A positive cycle excludes a winner.
Every surviving candidate has a checked assignment of native scores.
The actual native features could narrow the set further.

| Growth rule | Guaranteed change | Guaranteed same | Unresolved |
| --- | ---: | ---: | ---: |
| Blank | 0 | 4,680 | 0 |
| Silent copy | 0 | 3,600 | 1,080 |
| Random signs | 0 | 3,599.875 | 1,080.125 |
| Relative correction | 117 | 4,389 | 174 |
| Fixed transfer | 117 | 3,329 | 1,234 |

Random signs average equally over all sign patterns per template.
The [integer totals](totals.csv) are in units of 1/32. A zero lower
bound leaves open any unresolved effects. A motor edit on relative
correction changes both terms of the difference. Physical transfer
changes the spare output while leaving the old debit fixed.

The relative 117 include 76 certain switches to the paired action.
They span 23 record sides, 11 field/step/identity events, ten distinct
inputs, eight fields and six agent IDs. Sixty-six of the 76 refer to
171456 at 57,605. The other ten refer to the same ID one step later.
See [each forced proposal](changes.csv), [all sides](tight.csv), and
the [weaker bounds](bounds.csv). These are counts of edits on a
selected archive. They do not estimate the chance of a natural birth,
the advantage of any action or a benefit to survival.

Run `node check.mjs` and `python3 -BS tighter.py` here to check input
digests, reconstruct memory scores independently and compare both
tables. The first Python attempt rejected adjacent lines as pairs.
The archive interleaves comparisons. Group by field and comparison
in the order of the audit, checking step, slot, agent and history.

## Replay resolved all the open choices

A subsequent [protocol](REPLAY_PLAN.md) returned to the original
source population. We replayed the same site, private energy history
and controller through the first different decisions. We measured
the six missing native margins by comparing each action to rest and
finding the smallest integer adjustment that wins. Both builds
reproduced all 54 archived decisions. Both sides of every pair
had identical [native values](native.csv). For the example above,
gather's native margin over attack was 577. Attack originally won
by 95. Under the edit, gather beats attack by **289**, and the
next closest action is also attack.

| Rule | Changed via input | Changed via output | Total changes | Switched to the other recorded action |
| --- | ---: | ---: | ---: | ---: |
| Blank | 0 | 0 | 0 | 0 |
| Silent | 0 | 230 | 230 | 150 |
| Random signs | 0 | 232.75 | 232.75 | 152.75 |
| Relative | 202 | 0 | 202 | 120 |
| Physical transfer | 202 | 224 | 426 | 270 |

Each row covers 2,160 sensory or incoming proposals and 2,520
output proposals. Random signs are an average. Every replay fell
within its candidate set. The earlier inequalities guaranteed **none**
of the silent changes even though 230 occurred. This reverses an
impression one might get by comparing only lower bounds. The mechanism
also differs. Silent copies can immediately use a new motor weight.
The relative rule can immediately use a new input. A change to its
output multiplier alone still multiplies zero. See [measurements](measured.csv)
and [per-record winners](scored.csv) in units of 1/32.

From this directory run `python3 -BS probe.py` and add `--alt` for the
second native build. Run `python3 -BS actual.py` to verify scores
without compiling. The [next test](RESIDUAL.md) allows both routes.
