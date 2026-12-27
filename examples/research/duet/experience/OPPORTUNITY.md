# How memory evolved from random policies

27 December 2026 · W32 host research · series following [The price of memory](PAID.md) at 6180c5a.

**We can now replay a whole history from 256 random policies to a
population that uses an inherited energy comparison.** At tick 72,000,
488 of the 508 living agents carried a circuit that subtracted one
past balance from another. We traced how it formed, tested when it
helped, and used what we learned to predict survival in new populations.
It was rare. Across three batches under the same law, just 18 of 1,024
populations survived to that point.

This is conditional adaptation in a designed world. It does not show
open-ended evolution or the spontaneous appearance of intelligence.
A separate experiment tests whether our representation made useful
memory needlessly hard to evolve.

## Start with one history

From the repository root on little-endian Linux, with Python 3.10+
and g++ supporting C++20, run

```bash
e=examples/research/duet/experience
python3 -BS "$e/origin_link/replay.py"
```

This compiles a temporary CPU driver, starts **seed 4130827752 at tick
zero**, and advances a single population to 72,000. It does not load
an evolved policy, a checkpoint or a successful child. It simulates no
competing branch. After the run it checks the observations and ten
tables. To keep raw records, use `--out` with a new directory. See
[the replay and independent audits](origin_link/README.md).

The seed was the first success in file order in one arm of the first
comparison. It is an existence example. The replay starts with this
study's rules, not a reconstruction of every earlier version of
Emergence. The research drivers use a disposable build of the W32
host model. They do not change production initialization, production
mutation rules or any accelerator job.

## What we supplied

* A 32 × 32 world, up to 512 living agents, resources, movement,
  seven actions, mating and inheritance. In the random starts each
  founder has its own action matrix, 30 energy and no extra memory
  units. Direct clock parity is masked. Other native signals remain.
* Food quality follows two alternating streams. A site's outcome can
  be informative about its next turn two steps later. New memory
  units can read an agent's own energy. No subtraction rule or
  policy using this past outcome is supplied.
* In the S2400 arm both gathering and resting qualify for mating
  through step 2,400. Then both parents must rest. Each still needs
  60, pays 15 and the child gets 30.
* Each decision can cost one additional energy with probability
  expressed width divided by 128. Through step 57,600 the total
  bill is reassigned uniformly among the living agents without
  replacement. After that each pays for its own storage. Spoilage
  risk rises from 144 to 384 per 1,024 at that boundary. Agents,
  resources, clocks, history, mutation and hereditary material
  continue through both switches. No observer rewards an action.

## Work plan and findings

### 1. Separate making babies from surviving

We first [reproduced all 96 pairs](gate/FUTURE_RESULTS.md) from an
earlier study of **prepared foragers**. Thresholds for parenthood could
differ before and after the increase in risk. All 192 populations had
reached the capacity of 512 before risk rose.

| Development threshold | Challenge threshold 40 | Challenge threshold 60 |
| --- | ---: | ---: |
| 40 | 25/96 | 9/96 |
| 60 | 47/96 | 34/96 |

Easier eligibility helped during the crisis in aggregate. The history
of a tougher developmental threshold mattered under either later
threshold. All corresponding high-risk challenges with only two
readings failed. These crossed histories rule out a single answer
about how easy mating should be.

Why can the earlier threshold matter at capacity? In a [separate
matched study](gate/RESULTS.md), applying a lower threshold to the
same sampled states retained only 1,920 of 6,735 admitted couples.
A [change of priority](priority/RESULTS.md) at minimum 60 added 52
births across 40 histories, yet 386,096 more newborns later became
parents before the shock. Its survival advantage failed the planned
test. Count who contributes descendants and separate that from the
total number of children.

### 2. Remove the prepared forager

[Random founders](opening/RESULTS.md) faced an early bottleneck.
Under personal costs, [the longer comparison](opening/LONG_RESULTS.md)
had 53/256 populations alive at 57,600 with temporary eligibility
for gatherers, versus 2/256 without it. With shared early costs the
counts were 46 and 1. The advantage in establishing ordinary mating
was clear. **No planned comparison established a 72,000 survival
advantage of the opening or a superior payment scheme.**

* With [mutations off](assembly/RESULTS.md), one inheritance rule
  combining parts of parental copies gave 37/256 survivors at 4,800
  versus 3/256 transmitting whole copies. Starting variation alone
  can get some populations through the early bottleneck.
* In [a single early birth](families/RESULTS.md), cancelling a child
  and reusing its number led to extinction. Cancelling it and skipping
  its number left 512 living. Random draws keyed by identity complicate
  ancestral claims. In a separate 256-key test the opening advantage
  persisted with the policy's ID parity input removed.
* [Stationary eligibility rules](opening/LOCAL_RESULTS.md) under
  personal fees gave 0, 3, 13 and 25 entrants in four arms of 96,
  and zero final survivors. In [one follow-up](opening/CLOSURE_RESULTS.md),
  four extinctions accounted for 99.5% of the difference in birth counts.
  The populations had unequal time to reproduce.

The [interactive replay](cockpit/README.md) shows both beginnings of
seed 4120010332 through 4,800 or extinction. It is a different history
from the 72,000-step calculation. The grid recordings end when the
recorded population ends.

### 3. Reconstruct the computation and try to break it

Call the latest energy observation A, the previous B and the one
before that C. A direct and a slower route to the same unit can bring
−B and C together. The sign of C−B then tilts gathering versus resting.
The supplied circuit operations include addition, signed connections
and clipping. Which links, sensors and outputs survive is up to the
population.

* The [inheritance record](origin_link/RESULTS.md) covers 204,175
  births in the selected replay. The first two appearances of the
  comparison left no final descendants. It returned at 43,944. Four
  related carriers acquired the last link separately on material with
  the same four earlier contributions. A genealogical ancestor can
  be universal while its particular copy is absent from the whole
  final population. [An earlier family](origin_link/EARLIER.md)
  illustrates why the distinction matters.
* The promising two-link chain alone failed. In [24 other food
  fields](origin_link/USE.md) the intact world survived 17, and keeping
  just the three inter-unit links of the triangle survived 22.
  Removing any one of the three left no survivors. Removing other
  connections could also be fatal. These results concern a specific
  population, with no established advantage of a smaller network.
* The [other survivors](filters/RESULTS.md) often used different
  wiring. Eight of eleven ended with a majority carrying C−B and
  three with a majority carrying A−2B+C. We therefore tested behavior
  without requiring a particular circuit.

### 4. Test who gathers and predict the outcome

In [the allocation experiment](origin_link/USE.md), a group kept
the same number of gatherers, their potential intake, mating type,
threshold status and most recent direction of energy change. We
reassigned who gathered without checking spoilage. All 11 selected
populations survived their original fields intact and none survived
reassignment. On two other common fields it was 21/22 versus 0/22.
These are conditional branches. After a perturbation, later states
and group sizes can change.

A stricter test exchanged two actions either way on the **same**
state. Among 1,049,973 eligible opportunities, preserving the sign
of the older energy change improved immediate intake by 0.696 units
per exchange on average. Crossing signs cost 3.769. This is measured
relative to the evolved assignment. It was imperfect. On repeated
swaps survival was 8/11 versus 4/11. Neither the decisions nor the
fields count as independent origins. There is no need to posit
cooperation to explain an individual response.

[Two prospective panels](origin_link/REPLICATION.md) record the failed
original circuit test and the improved forecast. On the final 512 new
starts, 126 reached the challenge and seven survived. A rule fixed in
advance, one third of the population carrying an oriented C−B,
A−2B+C or C−A output, caught six with one false alarm. A second
rule based on the observed signed response caught five with no false
alarm. Both passed their planned tests of association. In each repeat
the paired intact-versus-restricted survival tests **missed** their
adjusted cutoff at p = 0.0625. We have kept those conclusions separate.

### 5. Follow the forecast errors

The same [sixteen populations on eight new fields](filters/FIELD_RESULTS.md)
gave 54/128 intact successes versus 0/128 with the third reading
replaced. The same missed population survived eight times. The same
false alarm failed eight times. Rank refers to carrier fraction before
the challenge in the final 512-origin forecast.

* In [the missed population, rank 8](filters/EXCHANGE_RESULTS.md),
  substituting the two-step interval C−A for C−B at those outputs
  changed survival from 9/9 to 0/9, including the original field.
  The converse change alone did not rescue rank 7.
* [The score audit](filters/DIAGNOSIS.md) found a companion term B−A
  in 191 of 192 rank-7 agents carrying C−A. [Reversing the companion
  alone](filters/VOTE_RESULTS.md) helped on one field and hurt on five
  in a different population at rank 6. Neither reversal nor muting saved
  rank 7 anywhere.
* [Changing both at once](filters/JOINT_RESULTS.md) made the difference
  at rank 7. We classified agents before changing their score, including
  newborns. True history remained intact. The interventions affected
  contributions to all actions. Counts below are survival on nine food
  fields for **one selected population**, seed 4082144908.

| Interval for the targeted outputs | Keep the companion | Mute it | Reverse it |
| --- | ---: | ---: | ---: |
| Original C−A | 0/9 | 0/9 | 0/9 |
| Substitute B for A, giving C−B in the linear range | 0/9 | 7/9 | 8/9 |

The original field under the combined reversal finished with 512
living agents and 37,742 births during the challenge. But [stopping
the intervention](filters/WITHDRAW_RESULTS.md) after 3,600 challenge
ticks left **zero of 18** joint continuations alive by the end.
Of the 16 still alive at withdrawal, all died within 2,017 ticks
despite 7,506 additional births. This is a causal interaction in
the scoring rules of one selected population. We imposed both changes.
We did not observe their acquisition as a heritable pair of mutations.

### 6. Test the engine's ceiling separately

We switched to a **different experiment**. The agents have a prepared
foraging policy, a visible clock, a site sign predictive of risk seven
ticks later, and empty added strands. The study supplies storage and
the circuit interpreter. Its [four growth rules](headroom/RESULTS.md)
hold the point-edit proposal budget fixed per transmitted copy.

| Mutation on growth | Ceiling | Survived out of 48 |
| --- | ---: | ---: |
| Blank unit | 12 | 1 |
| Add one link from a unit with nonconstant action weights | 12 | 2 |
| Add that link and move its seven action weights to the new unit | 12 | 22 |
| Same move | 6 | 0 |

All three planned survival comparisons against move at width twelve
passed. The operator does not consult the desired lag, sign, action
or payoff. It **does** provide an easy way to delay an existing output.
The [construction argument](headroom/ACCESS.md) shows how the minimum
number of point changes can fall from eight to two. The [blank survivor](headroom/BLANK_RESULTS.md)
demonstrates reachability without the added link. A [supplied shift
register](headroom/REGISTER_RESULTS.md) delivered 17/24, without
establishing superiority over move.

* [Withdraw new mutations](headroom/FROZEN_RESULTS.md) when risk
  increases and all 22 earlier successes persist, joined by four
  other populations. Replace just the seventh sign under that rule
  and none survive. Segregation, recombination and selection continue.
* In [a separate cost challenge](headroom/TOLL_RESULTS.md), personal
  charges beginning at the increase in risk left 19/48 alive versus
  0/48 with the seventh sign replaced. All 8,396,424 debits on
  120,030,498 intact decisions were checked. This tests immediate
  tolerance of a charge. Storage during development was still free.

To replay the blank case from empty strands, run

```bash
python3 -BS "$e/headroom/replay.py" --arm blank --index 22
```

## Audit trail

See [release verification and file hashes](OPPORTUNITY_RELEASE.md) for
the standalone archive and the byte comparisons after packaging.

The [measurement receipt](OPPORTUNITY_MEASUREMENTS.json) hashes every
data file in the accompanying evidence archive. The [verifier](verify_opportunity.py)
recomputes those hashes, totals and analyses. From the repository
root, supply the extracted archive's data directory as the argument.

```bash
python3 -BS "$e/verify_opportunity.py" /path/to/extracted/data
```

Sixteen main panels contain **12,232 histories on 2,296 distinct seed
values**, 96,593,259 world ticks, 41,502,638,996 agent decisions and
254,408,310 births. These totals count the developmental and intact
windows, including failed starts. A common prefix counts in each
treatment. These are logical histories, not independent samples or
a hardware throughput measure. Verification replays, earlier paired
origins, changed futures and intervention copies are outside the
totals. The branches are retained separately in the archive.

| Stage | Earlier decision or protocol | Record |
| --- | --- | --- |
| Reciprocal futures and subsequent allocation | 91d7839, bbd57d5, 90388b8 | [Gate](gate/RESULTS.md), [priority](priority/RESULTS.md) |
| Screen, confirmation and permanent rule | 30b043d, a3b9974, 0addea0 | [Opening](opening/README.md) |
| Inheritance and linkage | 1b613df, aa93b24 | [Assembly](assembly/README.md) |
| Single line, links and assignment | c3a8091, 1b8e1b9, cf0950a, c7be950 | [Inherited comparison](origin_link/README.md) |
| Independent repeat and prospective forecast | 5c5cdb6, 5ba27fd | [Replication](origin_link/REPLICATION.md) |
| Error checks, interval, companion, both, withdrawal | 24399dd, 3e6a324, 81da2fa, e44d2f8, de1e42c | [Interaction](filters/JOINT_RESULTS.md), [withdrawal](filters/WITHDRAW_RESULTS.md) |
| Delay, stopping mutations and charging | f72a4e7, 82cbaaf, f802236 | [Growth](headroom/README.md), [cost](headroom/TOLL_RESULTS.md) |

The order matters. We selected mechanisms from observed successes.
Later checks reuse populations unless they explicitly name new founders.
The archive includes COMMITS.txt, unaggregated observations, source,
checksums, standalone verification, a guide and the two recordings.
Git stores source, plans, outcome summaries and the data fingerprints.

## Next work plan

1. **Can the two changes persist through inheritance?** Examine whether
   small edits to the actual inherited network can implement both
   changes while retaining native scores on unrelated inputs. Compare
   measured single edits, pairs and matched perturbations. Separate
   any introduced edit from a demonstration that it arises spontaneously.
   Test the rule on new populations before generalizing from rank 7.
2. **Can the longer delay evolve while it costs something?** Charge from
   step one, compare blank, link and move with the six-position control
   on fresh paired seeds, and vary the predictive lag. Require both
   takeover of the relevant behavior and loss of its benefit when the
   corresponding sign is replaced. Count failed establishments.
3. **Can we remove the timetable?** Compare a local eligibility rule
   with a gradual end to the opening, testing payment separately.
   Preserve random policy founders. Use survival after the risk change
   and unmodified reproduction as endpoints. A large number of births
   alone cannot answer either question.
