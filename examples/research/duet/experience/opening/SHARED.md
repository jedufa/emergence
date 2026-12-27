# A surviving family lost the first memory mutation

Seed **4130827752**, index 79 of the [independent panel](LONG_PLAN.md),
was its first shared-cost survivor in file order. We chose to trace this
case while the panel was running. At completion the planned fallback
pointed to the same origin. It adds no replication to the panel. Every comparison
below starts with this seed, with no imported agents, adjacent policy
copies, assigned actions or added memory loci. Memory growth, a balance
reading, a designed food process, an opening for reproduction and the
six-unit ceiling are supplied by the experiment.

| Mating and payment | Births over intact life | Alive at 2,400 | At 4,800 | At 57,600 | At 72,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary, personal | 6 | 0 | 0 | 0 | 0 |
| Ordinary, shared | 6 | 0 | 0 | 0 | 0 |
| Opening, personal | 164,603 | 344 | 512 | 512 | 0 |
| Opening, shared | 204,175 | 448 | 441 | 512 | 508 |

Both ordinary histories died at 416 without a child ever reproducing.
Both openings let each parent gather or rest through 2,400. All mating
afterward required simultaneous rest. Both entered the challenge at
capacity. The personally charged population died 839 steps later.
Sharing over the first 57,600 steps charged 412,345 storage fees, of
which 58,207 fell on agents with no expressed units. Every bill from
the challenge onward was personal. Sharing changes who pays and,
over time, which agents exist and the size of the bill.

## Who left descendants?

The branchless shared replay included all 204,175 births and 203,923
deaths. We rebuilt every living pedigree from those events. The first
generation extends back to 256 named founders. Of those, exactly the
same 18 are common ancestors of everyone alive at all four checkpoints.
They were IDs 11, 18, 45, 71, 84, 90, 106, 118, 126, 133, 162, 170,
195, 197, 198, 201, 209 and 211. No founder personally survived to the
first checkpoint. Maximum generation among agents alive at the end
was 933, counting founders as zero.

| Observation | Step | UID | Parents | Children over life | Descendants alive at 72,000 |
| --- | ---: | ---: | --- | ---: | ---: |
| First birth, both parents gathering | 6 | 257 | 197 and 198 | 1 | 508 |
| First added memory unit | 19 | 264 | 162 and 195 | 0 | 0 |
| First structural path reaching at least three readings | 10,599 | 29,257 | 28,635 and 28,805 | 9 | 0 |
| First sampled switch from older information | 28,090 | 79,038 | 78,342 and 78,895 | 0 | 0 |
| First such switch at higher risk | 57,616 | 167,342 | 166,278 and 167,157 | 0 | 0 |

The first added unit died with its carrier at step 32. The first deep
carrier's family had no remaining members by step 57,600, despite nine
direct children. Hence neither first appearance can be the source of a
transmission path to the endpoint. A parent of one of those agents
might still have supplied material down a different branch. The
family counts follow both parents at every birth and include the tracked
person if alive. They do not identify transmitted alleles or unique
functional contributions.

## A changed decision can still hurt

At audit steps with zero-based tick modulo 19 equal to seven, the
observer compares actions on the same updated site, with identical
native inputs and action key. The unaltered action is checked against
the kernel. The first observed change at 28,090 had previous balances
**110, 102, 102**, oldest to latest. Substituting 102 for 110 or limiting
the history to two led to rest. The actual choice to gather took in −7
before the one-unit action debit. At 57,616 the readings were **65,
69, 69**. Both substitutions again gave rest. The actual gather took
in +5 and the agent nonetheless died on that step. Neither observation
was chosen by its sign.

In the 14,400 high-risk steps, sampled intact versus two-reading
actions differed 38,583 times. For direct gather/rest switches, 34,685
yielded more immediate food net of action cost and 2,612 yielded less.
These are dependent observations, and the score ignores changes in
future life or parenting. The copies restricted from 57,600 provide
a different test. The two-reading copy died after 814 steps. The copy
substituting only the third balance died after 856. The full history
ended with 506 of 508 agents having a structural path of depth three
or more.

The preset 25% signed response threshold **missed** this survivor.
The last three mild windows pooled 7,709 probes favoring gathering
after a gain and 93 favoring the opposite, among 34,522 eligible
probes. The signed difference was 22.06%. The final window by itself
reached 28.25%. We keep the original three-window score.

## Replay

From the repository root on little-endian Linux, with Python 3.10+ and
g++ supporting C++20.

```bash
o=examples/research/duet/experience/opening
python3 -BS "$o/replay.py" --shared
python3 -BS "$o/replay.py" --shared --alternate --out shared-check --tapes
```

Each command runs a single uninterrupted history. The second uses a
separate implementation of eligibility and retains binary output in
a new directory. No stored agents or tapes are inputs. Each checks
[the published fingerprints](shared.json), 28 measurements, 29 state
and event boundaries, observed choices and a separate reconstruction of
founder ancestry at every boundary. The state record follows
[the earlier recorder](../bias/replay.cpp), including the native row,
live chromosomes, hidden states and recent balances, sites and intakes.
It omits some observer state and fee history and cannot restart the run.
The two builds matched on every measurement and boundary. The additional
family table was calculated afterward from the first tape, checking each
event block against both ledgers. Replays now calculate it directly.
