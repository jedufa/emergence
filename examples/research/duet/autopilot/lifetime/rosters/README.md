# A full census of young W32 controllers

**A different member scored better in 73 of 128 populated worlds. No
member got three of four paired cues right at even one gap.** We checked
all 34,215 eligible individuals on the original detached reversal task.
The original [one-agent sample](../reversal/README.md) missed many
examples of history affecting choices. Expanding to every eligible
individual left the learning screen at zero.

The [plan](PLAN.md) and [additional paired check](PAIRS.md) reused the
same origins, ages, private states, cues, prices in development, reversal
times and control streams. Every member received its own world's original
assessment schedule. There were 512 assignments. Of these, 384 worlds
were lost before the census, and all 128 populated worlds had eligible
individuals. The 34,087 additional members share developmental histories
with the 128 ranked subjects. Their relatedness varies. This is a fixed
historical panel with exploratory best-of-many comparisons.

## What the single draw missed

After each interruption we asked all four cues separately from the same
state, then repeated the queries from a copy trained under the opposite
association. Joint success means **both** actions were correct for a cue.
Counts below are individuals. A single individual can qualify on many
rows. The final column counts distinct originating worlds with at least
one such individual, out of 128.

| Paired observation | Level | Order | All individuals | Worlds |
| --- | ---: | ---: | ---: | ---: |
| Eligible at tick 57,596 | 18,620 | 15,595 | 34,215 | 128 |
| Hidden values differed | 1,685 | 1,437 | 3,122 | 124 |
| Action scores differed | 1,445 | 989 | 2,434 | 118 |
| Winning action differed | 337 | 206 | 543 | 89 |
| At least one jointly correct cue | 261 | 147 | 408 | 72 |
| At least one at each gap | 144 | 33 | 177 | 38 |
| Three or more at either gap | 0 | 0 | 0 | 0 |
| Full v1 flags | 0 | 0 | 0 | 0 |

Only one of the original 128 ranked individuals ever switched a probe
action across histories. That individual also gave a jointly correct
response. The other 542 individuals with a switch, and the other 407
with a joint success, emerged in the all-member check. In 44 of 70
populated level origins and 29 of 58 populated order origins, an
additional individual strictly exceeded the ranked member under the
ordered performance criteria. Sampling many alternatives gives a strong
selection advantage. This comparison cannot estimate out-of-sample yield.

### A history-dependent choice that ignored the cue

In level origin 1784801034 the ranked UID 169716 gathered on every
post-gap query. Another member, UID 169886, switched winners on all
eight paired queries. After the first gap it gathered for every cue
under the informative history and rested for every cue under the
opposite history. The second gap reversed those responses. Each balanced
cue map therefore gave exactly two jointly correct choices. This UID
also scored 10/16 and 6/8 in both post-change windows in both histories.
It fell short of the required 12/16 and the paired gap criterion.

### Twenty-two attractive single-history results

Twenty-two individuals met both 12/16 and 6/8 thresholds on both
changes in the informative branch. They all came from two order origins,
21 of them from 1792883326. None met those thresholds in both histories.
An [exploratory control check](data/countercheck.json) replayed all 22
using the independent reader. Each made exactly the same 64 choices
when the mapping stayed unchanged. Twenty-one still met the accuracy
thresholds with random feedback. For example, UID 168255 scored 14/16
and 12/16 in the informative branch, 2/16 and 4/16 under the opposite
association, and 14/16 and 12/16 with noise. High accuracy on one
schedule can be misleading here.

## What can be ruled out?

We retained the original [frozen scores and controller](../reversal/PLAN.md).
The [filters](screen.py) use necessary conditions for paired correctness.
The first five rows are disjoint exclusions. The last two retain every
unresolved case for full replay.

| First applicable result | Code | Level | Order | Total |
| --- | --- | ---: | ---: | ---: |
| Both task actions unavailable as a pair even with relaxed signs | N | 16,487 | 13,648 | 30,135 |
| Both cannot coexist after the common gap | G | 793 | 875 | 1,668 |
| Certified scalar restriction | S | 85 | 1 | 86 |
| Fewer than three cues admit both actions under interval bounds | I | 669 | 546 | 1,215 |
| Subdivision excludes a required history | B | 158 | 13 | 171 |
| Budget exhausted on at least one unresolved query | U | 376 | 142 | 518 |
| Relaxed witnesses for all four queries | W | 52 | 370 | 422 |

The structural bound left 2,412 members admitting both task actions
under a common-gap relaxation. The remaining filters left 940 in
105 origins, all previously untested members. A relaxed witness can
be unreachable from the actual feedback stream. Budget exhaustion
leaves the mathematical question open. The 940 failed on their actual
schedules. We make no universal exclusion claim for these individuals.

Both development builds reproduced every populated census, original
ranked capture, endpoint and prior-state hash. The two native actor
builds checked every paired history, plus all eight arms for the
940 unresolved individuals and all 128 ranked controls. The 20,419,494
checked scalar updates per build include overlap between these two
passes. The independent reader agreed on all 1,068 full replays.
The detached test holds motor base scores and gain fixed, uses synthetic
scalar inputs and does not model death or resource balance. The result
cannot determine how a different individual, ecological setting or cue
encoding would perform.

## How to inspect and reproduce

Use Python 3 and g++ from the repository root. The first command
checks the parent panel, frame references, all compact snapshots,
ranked members, ledger counts, examples and file digests. The native
option independently replays all paired scores in two builds and
repeats the eight diagnostic arms where required.

```sh
python3 -BS -m examples.research.duet.autopilot.lifetime.rosters.run
python3 -BS -m examples.research.duet.autopilot.lifetime.rosters.countercheck
python3 -BS -m unittest examples.research.duet.autopilot.lifetime.rosters.test_rosters
python3 -BS -m examples.research.duet.autopilot.lifetime.rosters.run --native
```

To reconstruct even the full post-birth reading histories, start
with an empty private scratch directory outside the checkout.
The transient cache is needed only for these three commands.

```sh
scratch=$(mktemp -d)
export TMPDIR="$scratch"
python3 -BS -m examples.research.duet.autopilot.lifetime.rosters.capture "$scratch/worlds" --mode main
python3 -BS -m examples.research.duet.autopilot.lifetime.rosters.capture "$scratch/worlds" --mode alt
python3 -BS -m examples.research.duet.autopilot.lifetime.rosters.run --work "$scratch/worlds"
```

With a fresh output directory, `--work DIR --record --folder OUT`
creates immutable receipts. Main and alternate development use the
[review engine](../reversal_review/replay.cpp). The main pass keeps
a private compressed copy of the complete population readings. The
alternate pass checks the exact raw bytes too. [Capture](capture.py)
checks the final frame and prior state, all roster draws, the original
ranked capture and counters against the original census. [Packing](records.py)
replays every eligible member from birth and verifies private state and
the action taken in the development world. Large native input and output
streams are checked in batches, with digests recorded in the summary.

### Reading a receipt

[Per-origin results](data/origins.csv) retain all assigned starts.
Blank counts indicate no eligible snapshot. For a populated origin,
`best_other` is the strongest additional member on the paired assessment.
`best_exact` is the strongest additional member still requiring full
replay after the mathematical exclusions. Ranking uses the weaker of
the two joint gap counts, total joint hits, weakest post-change score,
weakest last eight, then the original draw and UID. The `better` field
counts only strict advantage on the four performance criteria.

The family JSONL pages contain up to 16 populated origins in assignment
order. Within each, `members`, `result.codes` and `result.measures`
follow the exact slot order of the [original roster](../reversal/data).
The archival UID, slot and age are the join keys. Members store site,
actual action, the two local strand indices, seven native base scores,
factual hidden vector, seven-lag prefix and last seven readings. The
vector width follows the larger strand. Gain is 96 throughout.
The per-member measures are ordered as in [the summary](data/summary.json).
An individual full-replay receipt includes both replay digests and the
independent reader digest. The `best` example retains both complete
action and feedback strings and all gap probe summaries.
