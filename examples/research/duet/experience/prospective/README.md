# Does an early promising mutation predict survival?

In **14 of 32** fresh worlds, preventing a single edit in one newborn
changed whether the population survived. The direction went both ways.
Keeping the edit favored survival nine times and preventing it favored
survival five times. None of the four planned comparisons established a
consistent advantage after adjustment.

This test addresses selection of the [earlier case](../edge63/README.md)
from a successful family. We chose the first qualifying edit in each
world by inspecting the newborn before its first decision. We never
looked ahead to choose a carrier. The [plan at ad4d427](PLAN.md) fixes the
test, seeds, eligibility and stopping rule. We used the prepared forager
with no added memory genes and ordinary spoilage blocks. These favorable
starts differ from the native founder example.

## What happened to the selected changes?

All 32 intact worlds produced a qualifying birth by step 36,782. The
first was at step 6,592 and the median first step was 14,508.5. Fourteen
of the edits changed an input weight, nine changed a connection between
units and nine changed a motor weight. Each went from zero to +1 or −1.

The test at birth used six synthetic pairs of balances. A switch on a
synthetic history might have no opportunity to change a real choice.
We therefore rescored each carrier throughout its life on its own
experienced history, with just the selected weight reverted. In 30 of
32 carriers this would have changed at least one action. It changed
1,258 of 4,460 decisions overall. Those are repeated decisions by 32
individuals. The two remaining cases also had identical ordinary window
measurements on the intact and first-prevention paths.

| Milestone in the intact path | Origins out of 32 |
| --- | ---: |
| Positive newborn decision test dependent on one edit | 32 |
| At least one choice changed on experienced inputs | 30 |
| Carrier reproduced | 20 |
| Its marked physical address was transmitted at least once | 15 |
| That address still had any tagged copy at the shock | 0 |

The marker follows a physical address through copying and subsequent
allele changes. Losing the row ends its descent. A later addition does
not inherit the marker. Families can still have descendants through
their other chromosome. The same computation can arise elsewhere.

## Outcomes after the risk increase

Each arm had all 32 populations alive at 57,600. Risk then rose from
144 to 384 per 1,024. Mutation continued without intervention until
72,000 or extinction. The counts include every branch, including ties.

| Measure | Intact | Prevent the first | Prevent repeatedly |
| --- | ---: | ---: | ---: |
| Qualifying births through the mild period | 8,853 | 8,156 | 4,984 |
| Point changes prevented | 0 | 32 | 4,984 |
| Mean signed response, final three mild windows | 0.287 | 0.232 | 0.109 |
| Eligible probes in those windows | 1,050,261 | 1,053,587 | 1,045,218 |
| Populations alive at 72,000 | 19 | 15 | 12 |
| Births over all 28 windows | 6,543,083 | 6,356,282 | 6,228,398 |

Signed response is the fraction gathering only after a gain minus the
fraction gathering only after a loss on paired decision probes. We pooled
counts within each origin and averaged origin-level ratios equally.
Each contrast counts intact wins, losses and ties across the same keys.

| Intact compared with | Wins | Losses | Ties | Exact p | Adjusted p |
| --- | ---: | ---: | ---: | ---: | ---: |
| First, survival | 9 | 5 | 18 | 0.4240 | 1 |
| Repeated, survival | 11 | 4 | 17 | 0.1185 | 0.4739 |
| First, signed response | 18 | 12 | 2 | 0.3616 | 1 |
| Repeated, signed response | 23 | 9 | 0 | 0.0201 | 0.0802 |

The strongest direction was a weaker response after repeated prevention.
Its adjusted p value exceeded 0.05. Repeated prevention targets only
edits that cross a particular six-pair test. It leaves growth,
alternative behaviors and combinations of inherited strands available.
The intact rate also varied materially between panels. The [earlier
32 ordinary origins](../empty/RESULTS.md) yielded nine survivors
under the same prepared conditions.

## Three changes with no direct offspring

Twelve first carriers remained childless in both the intact and first
prevention branches. The following three still changed the survival
outcome. This is a retrospective subgroup.

| Seed | Carrier | Choices, intact / prevented | Alive at 72,000, intact / prevented |
| --- | ---: | ---: | ---: |
| 3670079193 | 109452 | 80 / 80 | 496 / 0 |
| 3670134626 | 66109 | 86 / 86 | 0 / 456 |
| 3670150464 | 98034 | 5 / 4 | 455 / 0 |

These outcomes show why a sensitive population history does not by
itself demonstrate transmission. The [short-life follow-up](CHILDLESS.md)
selects the shortest example to trace the intervening events. The
[assembly audit](ASSEMBLY.md) separately asks whether a child can
express a response through unchanged memory strands from its two parents.

The [family replay and dosage check](FAMILY.md) show how easily a
stronger readout can be mistaken for a newly assembled computation.
The first family carried two nearly identical memory strands.

## Reproduce

From the repository root with Python 3.10+ and a C++20 g++ on
little-endian Linux, write to a new directory. No GPU is required.
For a single matched triplet add `--one 0` to each command and use
new filenames. The matched index ranges from 0 to 31.

```bash
p=examples/research/duet/experience/prospective
python3 -B "$p/study.py" panel.csv --jobs 3 > effects.csv
python3 -B "$p/study.py" panel.csv --read --carriers > carriers.csv
python3 -B "$p/study.py" panel.csv --read | cmp - effects.csv
```

All 28 measurements of the development trajectory 1050000013 matched
the prior intact empty-start simulator. The fresh panel has 2,688 rows,
6,258,216 actual world ticks and 19,127,763 births across 96 paths.
The sampling units are the 32 matched origins.
The implementation checks the first selected newborn's score by writing
the hypothetical energies directly into a private copy of the native
row as well as by adjusting the energy feature at scoring.

| File | SHA-256 |
| --- | --- |
| panel.csv | `6f153a300ae53a09d6938cb6fe11d0cc1f5fd3a83c5ed611bce6b657d10ea1ca` |
| effects.csv | `1a1de26ec3774ca64abf9d488299fdfcce999b2c7bb18efceebc43cd6773ad73` |
| carriers.csv | `692e6eff0d5533c5f58e3594388dc2fd2cac7ba67e52c4480d944e96a966cfa6` |

## Check the full evidence

With all eleven CSV files together, run the following command and
substitute that directory for DATA. This standard-library check reads
the original panel, all 32 intact replays, the two selected histories
and the single-origin dosage audit. It verifies the identities across
those files, recomputes six derived summaries and prints fingerprints.
It never chooses a different case or runs another simulation.

```bash
python3 -B examples/research/duet/experience/prospective/verify.py DATA
```
