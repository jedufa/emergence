# What changed when evolution could change the timing of a connection?

W32 CPU study, 28 December 2026. [How to reproduce](REPLAY.md) ·
[Prior evidence](../DISCOVERY.md) · [Autopilot test](../../../autopilot/checks/README.md)

**With signed harvest available, 13 of 96 populations survived with
mutable delays, compared with two paying the same price per slot but
unable to use the delays.** Six survived with ordinary inheritance.
The clearest result concerns survival against the paid control in this
particular three-phase habitat. No production change follows from it.

## A small change to inheritance

An existing connection can acquire or lose one tick of delay at a birth.
Either a sensory input or a link from an earlier row can change. Each
connection can store at most two extra values. No mutation reads the
environmental period, picks a favored action or knows what the stored
value means. Offspring inherit the timing settings and begin with empty
memory. The row limit stays at six. Every extra value costs the same as
one row. The original, temporary opening assistance remains in place.

The ordinary arm uses the earlier model. The sham arm evolves, stores
and pays for delays but always reads the current source. Only the delay
arm can use the older source. The price schedule is shared. The actual
bills diverge as selection changes the populations.

## The first fresh comparison

After a [12-founder pilot](data/summary.csv), the [registered test](PROTOCOL.md)
used 96 different starting populations in all three arms. Each starts
with 256 independent policies, senses energy and signed harvest and
experiences three interleaved food streams from birth. At tick 57,600,
mutation stops, individual memory billing starts and the risk of bad
food rises. The endpoint is any agent alive at 72,000. The sensor itself
remains unpriced. Every early extinction counts.

| Worlds out of 96 | Ordinary | Paid sham | Usable delay |
| --- | ---: | ---: | ---: |
| Alive at tick 2,400 | 27 | 27 | 27 |
| Entered challenge | 21 | 22 | 22 |
| A sampled choice used the third harvest | 19 | 18 | 22 |
| Survived intact | 6 | 2 | 13 |
| Survived replacing the third harvest with the latest | 0 | 0 | 0 |
| Survived with extra timing removed only at scoring | 6 | 2 | 1 |
| Survived intact on another field | 7 | 2 | 13 |
| Survived there with extra timing removed | 7 | 2 | 1 |

[Founder pairs](data/paired.csv) · [Exact tests](data/tests.csv) ·
[Challenge outcomes](data/challenges.csv) · [Individual histories](data/main.csv)

* **Survival passed.** Thirteen pairs favored delay and two favored sham.
  None survived in both. The difference was 11.46 percentage points,
  two-sided exact p = 0.00739, adjusted p = 0.01477.
* **Any changed winner missed.** Four pairs favored delay and none
  favored sham, adjusted p = 0.25. One changed decision was enough to
  meet this endpoint. The more striking differences in frequency below
  are descriptive. Neither primary test compared delay to ordinary.
* **Most successes depended on timing.** The same 13 delay populations
  survived both fields. The same 12 died on both when we removed extra
  timing only at scoring, retaining real queues and charges. The exception,
  1647796272, survived both flattened branches but still died when the
  third harvest was substituted on the original field. These are repeated
  challenges of the original populations.

## From mutation to a winning action

Across the 96 delay histories there were 7,225,170 strand opportunities.
Of 225,438 proposals, 95,899 had an eligible site, 58,163 changed an
allele, and individually reversing 47,792 would change a resolved delay
at that birth. These totals count events, including related births.

| Measurement | Ordinary | Paid sham | Usable delay |
| --- | ---: | ---: | ---: |
| Agents with a third-harvest response at entry | 2,451 / 10,752 | 1,860 / 11,264 | 5,575 / 11,264 |
| Average extra slots per agent at entry | 0 | 0.90 | 1.93 |
| Energy paid per 1,000 developmental choices | 13.93 | 16.85 | 23.28 |
| Late developmental winners changed by substituting the third harvest | 1.74% | 0.92% | 6.77% |

In the delay arm, removing all extra timing privately changed 406,988
of 4,268,714 sampled developmental decisions. Substituting just the third
harvest changed 288,781. Both probes changed the winner on 214,266 of
the same decisions. That overlap alone does not establish a shared path.
In the last 3,600 challenge ticks, removing extra timing still changed
281,417 of 1,247,213 sampled decisions. All 6,592 final survivors expressed
at least one delayed connection. This measures continued use and storage,
not descent of a particular timing allele. See [totals](data/totals.csv).

## What one inherited tick did

The [selected history](TRACE.md) was 1647277028. At decision 50,415
agent 150971 had collected +5 three ticks earlier, then zero twice.
Its first row negated each harvest. The link from that row into row
two negated it again, with one extra tick of delay. Row two thus saw
the third harvest minus the most recent one. Its value was +5.

| Private scoring on the same decision | Rest | Gather | Winner |
| --- | ---: | ---: | --- |
| Actual | 590 | 833 | Gather by 243 |
| Substitute the latest harvest for the third | 590 | 257 | Rest by 333 |
| Remove just the extra tick on the first-to-second link | 590 | 257 | Rest by 333 |
| Remove just the two extra ticks on the first-to-third link | 590 | 833 | Gather by 243 |

The useful extra tick let two rows do something that previously
required a path through three rows. The controller had four rows in
total. We independently decoded the strands and reconstructed the
seven memory votes and winners from [captured inputs](data/decisions.json).
The [full scores](data/scores.json) also include two late choices.
For agent 203765, removing every delay changed the winner while no
individual removal did so. For 203785, either of two individual
removals changed it. Which connection matters depends on the decision.

## What evolved with only a balance reading

One three-phase pilot history, 1647111814, survived on both fields
with just energy available. Both continuations died when timing was
flattened. Supplying the latest balance for the fourth caused a loss
on the original field. These are selected replays of one founder.

At decision 68,408, agent 200657 had recent balances A = 135,
B = 136, C = 136 and D = 136, newest first. Its fourth row received
B directly with a one-tick delay, D through row one with a two-tick
delay, and the negative of B + C from row two. On this history no
clipping intervened. The two copies of B canceled.

**B + D − (B + C) = D − C.** The row compared two older balances
without a dedicated change sensor. Replacing D with A moved the row
from zero to −1. Rest had led gather 1,545 to 415. The changed vote
reduced rest by 576 and increased gather by 576. Gather then won
991 to 969. The same choice switched when only the direct energy
delay into row four was removed. Removing just the delay on the link
carrying D left the choice intact because B and D happened to agree.

An earlier agent, 148916, used B + D − 2C in its fourth row at
decision 50,415. Removing only the two-tick delay on the first-to-fourth
link switched gather to rest. A shared physical address can participate
in different computations. See [balances and genes](data/energy-decisions.json)
and [all individual interventions](data/energy-scores.json).

## Could other computations substitute for the subtraction?

The [direct vote test](VOTES.md) used the same selected pilot state.
We classified each row by a pulse from rest across all 18 possible ages.
A difference row responds only at three and four with equal and opposite
coefficients. The sign and scale may vary. Each newborn was classified
afresh. We substituted the latest balance for the fourth in the final
votes of selected rows, keeping the true history and upstream computation
for the other votes.

| Direct votes receiving substituted history | Original field, living at end | Alternate field, living at end | Of these, carriers on the two fields |
| --- | ---: | ---: | --- |
| None | 512 | 512 | 512 and 508 |
| Difference rows only | 512 | 465 | 0 and 0 |
| Other rows only | 512 | 512 | 512 and 512 |
| Both sets | 0 | 0 | 0 and 0 |

**Only 23 of 512 agents had a voting difference row at entry.** With
intact scoring, the calculation became nearly universal. When its direct
vote received the substitute, it disappeared from both final populations,
yet both populations survived. Conversely, preserving just that class of
factual votes among the affected readouts was enough for survival too.
Substituting both sets caused extinction after 1,060 and 1,226 challenge
ticks. See [measurements](data/votes-main.csv) and [alternate build](data/votes-alt.csv).

This separates dependence on an old observation from dependence on one
particular way to use it. The intervention acts at the final votes.
Indirect paths still exist. Counts of carriers do not trace one lineage.
With mutation off, inheritance and recombination can still change which
computations are expressed.

## The energy-only pilot did not replicate

After seeing that example, we [registered a second test](ENERGY.md)
with **96 new founders**. This time only energy was available, still
in the three-phase habitat. All arms entered the challenge on the
same 23 keys. The 1% criterion was chosen after the pilot and before
the new cohort. It differs from the signed-harvest endpoint.

| Worlds out of 96 | Ordinary | Paid sham | Usable delay |
| --- | ---: | ---: | ---: |
| Had a fourth-balance response at entry | 6 | 8 | 13 |
| Any sampled winner changed by fourth-balance substitution | 7 | 7 | 18 |
| At least 1% of sampled winners changed | 0 | 1 | 1 |
| Survived on original field | 0 | 1 | 0 |
| Survived on alternate field | 0 | 1 | 0 |

Neither scheduled comparison passed. Both adjusted p-values were 1.
The one delay history exceeding 1%, 1667406903, supplied 9,553 of
12,312 changed developmental decisions and died 2,504 ticks into the
challenge. That was the longest any delay history lasted here. The
sham survivor, 1668221172, survived on both fields and failed when
its fourth balance was replaced on the original field. Ordinary
ordered paths can carry an older balance even without usable delays.

[All energy histories](energy/main.csv) · [Outcomes](energy/summary.csv) ·
[Tests](energy/tests.csv) · [Totals](energy/totals.csv) · [Fields](energy/challenges.csv)

## What I would test next

Replicate the three-phase signed-harvest result with survival against
**both** ordinary and paid sham as primary comparisons. Use the same
fresh founder keys for the energy-only comparison and test the interaction
directly. The two 96-key studies used different cohorts. They cannot
establish that a signed receptor is necessary or estimate a randomized
sensor-by-timing interaction within the same founders. Include the
exceptional survivor that tolerated flattening as a separate diagnostic.
Keep the six rows, developmental price pooling and mating rule fixed.

Across the pilot and both panels we retained 792 assigned histories
on 204 founder keys, 12,297,933 world ticks and 5,483,525,742 agent
decisions. Each development counts once per arm, followed by its five
branches. These totals exclude controls, alternate builds, selected
vote tests and the independent autopilot survey. They are workload
counts. Agents and replays are not independent replicates.

[Protocol commit](https://github.com/jedufa/emergence/commit/cc192272140fd36875c5b259696cae21aa7b4c47) ·
[Model and selection](https://github.com/jedufa/emergence/commit/3a021309eff614e95d0ffa28b4b5cde32f2940cb) ·
[Energy registration](https://github.com/jedufa/emergence/commit/870995397aa275aeefbf173f3cba2c6e807ae765) ·
[Vote registration](https://github.com/jedufa/emergence/commit/3bc2ecadbad4fcc7d4f7d6c46083e259c053763a)
