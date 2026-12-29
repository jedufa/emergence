# Distinguishing a learned gap rule from a remembered sign

[Design](PLAN.md) · [Repetition](REPEAT.md) · [Specificity](SPECIFICITY.md)
· [State requirements](BOUNDS.md) · [Archive census](results.json)
· [Controls](controls.json) · [Original populations](../../extra/README.md)

**No archived resident passed all eight paired contexts.** The old
ecologies favored reversing at every interruption. Those histories
gave no reason to infer whether a new environment reverses or preserves
the paying sign. The result concerns generalization to this assessment.

## What reached the decision?

Every earned comparison uses a stable and a reversing copy with opposite
initial paying signs. The first gap brings both to the same payer.
Before the next gap they must have acquired that preference voluntarily
and share the final two cue, action and energy-rise observations.
At the next gap they need opposite responses. Each query is detached.
The reader compares at the lower surviving balance. This has no direct
input to the policy. Natural matches are counted separately.

Final active residents, one blank per interruption. The uniform draw
and complete-resident results are separate. Counts within populations
include relatives. Each row has 512 assigned populations. The last
two schedules share their starting pools.

| Population | Occupied | Residents | Ready on all eight pairs | Distinct pre-gap states on all eight | Correct on at least one pair | Pools with at least one correct pair |
|---|---:|---:|---:|---:|---:|---:|
| Initial even | 57 | 14,592 | 13,640 | 0 | 241 | 20 |
| Fresh even | 79 | 20,224 | 18,768 | 0 | 471 | 27 |
| Fresh mixed | 86 | 22,012 | 20,568 | 7 | 1,345 | 64 |

In the mixed arm the seven distinct-state residents came from two
pools. None expressed different responses on all eight pairs. The
best resident answered four pairs correctly. Among 4,315 correct mixed
pairs, 550 had equal physiological balances without intervention.
Omitting the first gap while matching elapsed time left 4,301 eligible
and 441 still correct. The omitted gap is replaced by extra food
opportunities, so this is a specificity probe with changed exposure.

Over 168,564 eligible mixed pairs, factual choices scored 332,284 hits
against 337,128 from replaying just the last two events and 341,972
after exchanging the two pre-gap states. The latter exchanges winners
under opposing targets. Together the factual and swapped totals equal
four per eligible pair by construction. The aggregate provides no
evidence of better use of older information. A weaker test counting
only four correct final answers in at least one pair would nominate
1,585 active and 28 masked mixed residents. None of the masked cases
survived the matched requirements.

The complete [census](results.json) covers all 340,894 resident
observations across three checkpoints, both state masks and all three
panels. No full hit appeared on any of the five length combinations,
even when ignoring acquisition requirements. Each observed controller
can contribute repeatedly. Extinct populations remain in the denominator
as misses. No controller qualified for the additional repetition or
independent-change checks.

## Why a future positive still needs controls

Each cell faces both starting signs and both cue orders in each block.
The later target after two gaps equals the original payer. Merely
retrieving the first profitable sign can therefore pass. Counts below
are correct choices out of all scheduled probes for external controls.
Both starting preferences gave the same totals.

| Diagnostic control | Two gaps / 32 | Three / 64 | Four / 128 | Independent block / 128 |
|---|---:|---:|---:|---:|
| Persist, reset, toggle, or switch once per gap | 16 | 32 | 64 | 64 |
| Retrieve first profitable sign | 32 | 32 | 128 | 64 |
| Four-state hypothesis tracker | 32 | 64 | 128 | 64 |
| Infer and reuse the first relation | 32 | 64 | 128 | 128 |
| Six- or eight-state witnesses | 32 | 64 | 128 | 128 |

The four-state control passed with either initial preference. Exchanging
its pre-gap states gave zero of 32. Replaying only two recent events
gave 16. The same control missed all 64 probes when the extra block
changed the payer. The [state argument](BOUNDS.md) explains why this
last result warrants a separate test with more available states.

## Reproduction

From the repository root, run the fast tests and controls, then the
complete ledger recount. No native rerun is needed. The third command
can take about half a minute on a single core.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.archive
python3 -BS -m unittest "$m.test_archive"
python3 -BS -m "$m.calibrate"
python3 -BS -m "$m.run"
```

The two gap lengths form each schedule key, learning first. Within a
schedule, pairs counts directed context pairs, any_pair and all_pairs
count residents, pool_any and pool_all count founder pools, and draw
and draw_all describe the separately sampled resident. Joint query
energy sums four separate one-step changes per eligible pair. These
are local differences, not projected survival or lifetime benefits.
