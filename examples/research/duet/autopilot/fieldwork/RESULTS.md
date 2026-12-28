# Duet Autopilot 1.0.0 · What it found

The pilot found a case in which blocking one parent's mating for one tick changed extinction to 512 survivors. The same two agents went on to reproduce two ticks later. It also found two cases where switching a single stored energy reading reversed survival in both directions. All seven events that triggered follow-up were sensitive to identifier allocation. **The new study found no birth whose cancellation consistently caused extinction under both numbering controls while both ways of keeping it survived.**

Read the [ranked fresh results](fresh/release.json), [family comparisons](fresh/paths.json) and [separate historical investigation](history/RESULTS.md). The historical newborn motivated the design and does not count in the new trial.

## What ran without intervention

The [plan](fresh/plan.json) fixes the 1,536 founder indices from 10,000 through 11,535. The earlier cohort supplied the design examples. During initial collection, while the new outcomes were sealed, tests of the first stored energy reading and a parent's later mating were added using the old example. Wording and independent checks were refined before the new follow-ups. The [policy](../inquiry/PROTOCOL.md) selected every founder, event, comparison, repeated field and rank. No result was read to direct a new experiment. No new founder was added. The machine report and a read-only audit agreed before the outcomes were opened.

| Stage | Result |
|---|---:|
| Random W32 founder populations | 1,536 |
| Extinct during development | 1,176 |
| Entered the challenge | 360 |
| Survived the intact challenge and received a trace | 20 |
| Births recorded in the first 3,000 challenge ticks | 136,095 |
| Eligible births with capacity remaining | 114,941 |
| Births selected and screened | 80 |
| Screens with unchanged survival in all four arms | 73 |
| Screens receiving the full investigation | 7 in 3 founding histories |
| Follow-up challenge runs including traces | 707 |
| Logical world ticks including development | 31,234,485 |
| Agent decisions | 13,846,443,108 |

These are simulation counts from the audit. They exclude repeated development for worker initialization and engineering checks. The 80 nominations deliberately represent several kinds of births. Seven out of 80 is not an estimate of the prevalence of consequential births.

## First in the automatic ranking

In founder **2418815315**, child **170508** was born at challenge tick **1,493**. It died at tick 1,581 without reproducing. The intact branch ended with 481. Keeping the child while skipping one number left 497. Removing the birth while reserving its identifier left zero. Allowing immediate number reuse instead left 411. This disagreement rules out a simple claim that the child was essential.

The pilot noticed a subsequent mating of parent A, agent 170218, with 170139. In the intact branch their first subsequent mating together occurred at 1,537. In the failed cancellation branch it occurred at 1,497. The pilot selected that earlier tick for an intervention and chose a nearby control.

| Intervention in the failed cancellation branch | First later mating of A | Final population |
|---|---|---:|
| None | 1,497 with 170139 | 0 |
| Exclude A at 1,496 | 1,497 with 170139 | 0 |
| Exclude A at 1,497 | 1,499 with 170139 | 512 |

The same exclusion at 1,497 restored survival in the only one of four altered food sequences where the intact arm survived and the corresponding cancellation failed. It left 470 agents and the pair again reproduced at 1,499. The adjacent control was tested only in the original sequence. In contrast, blocking A at 1,537 in the intact branch caused extinction in the original sequence and in none of the four alternatives.

## Other findings in the automated experiments

The pilot ran 11 targeted exclusions with adjacent controls. Eight restored survival when the adjacent exclusion did not. It repeated one rescue per eligible event. Among five alternate comparisons with a surviving intact branch and an extinct matching base, one restored survival. Across all 28 alternate event and food combinations, 11 intact arms failed and only one reproduced all six core survival decisions.

Two of nine paired reading tests reversed survival in both directions. In each row below, only the first stored parental energy reading changed between the two runs. The physical transaction stayed fixed.

| Founder and event | Parent B balance | Usual reading → altered reading | Final population before → after |
|---|---:|---|---|
| 2418815315 · 168953, no child, both charged | 47 | 47 → 62 | 0 → 512 |
| Same event, no child, only A charged | 62 | 62 → 47 | 449 → 0 |
| 2406759876 · 170898, intact birth | 49 | 49 → 64 | 492 → 0 |
| Same event, child kept and B refunded | 64 | 64 → 49 | 0 → 509 |

The favorable reading switched direction between the examples. These are local effects of a stored value. They do not establish that higher readings are beneficial or that the agent understood the signal. These particular reading swaps were not repeated in other food fields.

## Interpretation after opening the report

After the report was sealed, the [read-only family comparison](../inquiry/paths.py) was added to expose the next mating on every measured branch. In seven of the eight successful exclusions with a failed adjacent control, the same previously living partner appeared again one to fifteen ticks later. Several tests share a birth or a founder. The delay is a useful lead. The experiments also change possible pairings, later identifiers and subsequent random choices. They cannot isolate timing as the only cause.

The original policy generated the probes, ranked the cases, identified the rescues and classified the reading swaps. The comparison of partners after an exclusion and this cross-case synthesis are later analysis of those records. No extra simulation was run to obtain them. The next open question is whether the effect persists when later random choices can be matched independently of numerical IDs.

## Reproduction

The full machine report has SHA-256 `19b04f35521fd59ffa819f36f4bf5239bc0a367247e2af4109c1c0fa0fe5790c`. See [the operating guide](../inquiry/README.md) to regenerate it. The public record includes the ordered outcomes and fingerprints of the decompressed observations. The offline evidence edition includes the measurements, journals and both interactive reports. The version applies to the CPU birth investigator. No production simulator or GPU path changed.
