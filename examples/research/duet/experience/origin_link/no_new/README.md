# Third-reading dependence persisted without new mutations

**Twelve populations survived 14,400 high-risk steps with new mutation
disabled. All twelve died when the third-most-recent balance was
replaced with the second. All twelve survived replacing the fourth
with the third.** Both [planned comparisons](PLAN.md) passed.
These outcomes show that inherited material could support continued
reproduction and survival under this challenge. The effect of substituting
a balance depended on which age was changed.

## What survived

Each of 1,024 new S2400 worlds started with 256 random policies, energy
30 and no added memory. Gatherers could become parents for 2,400 steps.
Then both parents had to rest. At step 57,600, charges for memory
became personal and food risk rose. We kept each world's population,
field, clock and real histories. We changed only the mutation switch
and, in two copies, which balance was used for scoring.

[All starts](data/origins.csv) count. There were 291 living populations
at 2,400, 243 at 4,800 and 243 at 57,600. The 781 earlier failures
remain paired ties. Survival required at least one living agent at
72,000. The minimum surviving population under the unmodified scoring
rule with mutation disabled was 454.

| Challenge | Living worlds | Births during challenge across all entrants |
| --- | ---: | ---: |
| Ordinary, mutation continues | 10 | 480,620 |
| Frozen, no new mutations | 12 | 581,293 |
| Frozen, replace third with second | 0 | 80,811 |
| Frozen, replace fourth with third | 14 | 640,510 |

| [Paired contrast](data/tests.csv) | First only | Second only | Both | Neither | Two-sided p | Adjusted p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen vs frozen third | 12 | 0 | 0 | 1,012 | 0.00048828125 | 0.0009765625 |
| Frozen fourth vs frozen third | 14 | 0 | 0 | 1,010 | 0.0001220703125 | 0.000244140625 |

All ten ordinary survivors survived without new mutations. Two more,
3860460236 and 3863005896, survived only after mutation stopped, with
either intact scoring or fourth replacement. Two others, 3864435382
and 3867362891, survived only with fourth replacement. These
[other pairings](data/descriptive.csv) were descriptive. This study
does not establish that switching off mutation or replacing the fourth
balance generally improves survival.

## Was the fourth intervention active?

In the [branch records](data/branches.csv), the third replacement
changed scores in 108 entrants and the fourth in 52. **Both changed
scores in all 14 worlds that survived fourth replacement.** In each
of these 14, both restricted copies already differed from frozen on
non-audit measurements by the first reporting boundary. Third-replaced
copies lasted only 686 to 1,476 steps after the risk increase. Fourth
replacement changed scores in at least 6,876 decisions per surviving
copy. A score change can leave the chosen action unchanged.

Exposure differs because the fourth reading requires greater network
width and longer experience, and because copies die at different
times. These tests establish a difference between the two specified
substitutions. They cannot establish that the fourth balance is
irrelevant, or isolate one circuit as the cause.

## What was inherited

The [counters](data/summary.csv) show zero new native mutations,
memory point changes and size edits or attempts in all three frozen
continuations. Across their 1,302,614 births, the observer checked
2,605,228 parental copies, including the native policy and trait
blocks, both memory strands per birth and silent loci. Selection and
recombination continued. Development before the challenge included
ordinary mutation in every world.

At the [living boundaries](data/states.csv), every one of the
25,642 final memory strands in the frozen arms matched a strand
present in its own world at 57,600. All 9,406 terminal strands in
the ordinary survivors differed from their respective source sets.
This compares the entire signed sequence and width, counting repeats.
An altered sequence can preserve the same function. The observed
turnover alone cannot establish that new edits were necessary.

## Verification

The [replay guide](REPLAY.md) includes checking the [hashes](data/records.json),
repeating any origin and reproducing the CPU study. No assigned key
overlapped the 5,085 earlier origin, field and draw-stream keys checked.
All 40,960 scheduled observations, 16 [unmodified controls](data/control.csv)
and 279 native frames passed. The raw audit reconstructed hidden
states for 141,924 agent records.

The first build failed on a const qualifier in the frame writer
before any world ran. After the fix all 1,024 histories completed.
The separate control compiler was killed on its first attempt.
We retried only the 16 controls, with the original driver and keys.
No experimental worlds were dropped or replaced.

As a technical check after analysis, we also replayed the first
assignment and the first example of each successful combination.
The [alternate implementation](crosscheck.py) reverses private copy
order, substitutes directly in a temporary history buffer and changes
the mating predicate implementation. All 40 windows per origin and
every available native digest matched. These are repeat measurements
of the same four worlds.

```bash
g=examples/research/duet/experience/origin_link/no_new
python3 -BS "$g/crosscheck.py" 0 29 47 453 --jobs 4
```
