# Investigating a consequential birth

The earlier search could show that canceling a birth coincided with extinction. Cancellation also changes who pays, who gets the next identifier and what happens later. The earlier follow-up rule bought one extension per founder and favored conflicts over identifiers. A case that ranked first in the final review could already have missed that extension.

This investigator makes each selected event eligible for its own follow-up. It uses the same W32 CPU world and never rewards a founder, alters the development run or sends a job to a GPU.

## Start or resume

Run commands in the autopilot directory on a little-endian Linux CPU. Use Python 3.11 or later and a C++20 g++. A public checkout also needs GNU patch. Run `python3 -B prepare.py` there once. The offline evidence edition includes the staged files already.

```sh
WORK="$(mktemp -d)"
python3 -B pilot.py start "$WORK" --first 12000 --starts 512 --index 13 --limit 8 --jobs 6
python3 -B pilot.py status "$WORK"
python3 -B pilot.py audit "$WORK" --jobs 6
```

Use the same settings for reproduction. For exploration, choose an unused founder range and field index. The pilot flags overlaps with the original development, commissioning and release ranges. It has no global registry of later runs. Keep your own list. Use `--until survey` to pause after initial collection and `python3 -B pilot.py resume "$WORK" --jobs 6` to continue after a pause or interruption. The same operations work under `python3 -B lab.py investigate`.

The survey keeps all early extinctions. Up to 10,000 starts are allowed per run. Each entrant receives two challenges. A limit of eight reserves room for up to 2,120 follow-up branches. Actual work depends on survival and the number of cases that change it. With up to 16 jobs, each investigator processes a single founding history at a time. This can leave one long-running history near the end. Progress counts are file counts. An audit verifies their contents.

Use a new local directory for each study. A writer holds an exclusive lock. Resume reuses completed observations and verifies the recorded plan, source and previous decisions. Keep the matching source revision. An interrupted native operation may need to run again. A read-only audit requires all expected evidence and cannot start a simulation.

## Investigate a completed survey

An older paired mission can supply the survey directly. In the evidence edition the following reconstructs the historical example in a separate folder.

```sh
OLD="$(mktemp -d)"
python3 -B pilot.py from-survey "$OLD" --survey blind/D/samples/run --index 11 --limit 2 --jobs 2
python3 -B -m inquiry.release "$OLD" --compare fieldwork/history/release.json
```

The pilot checks and copies the original survey. These imported worlds are always historical. A historical replay can test a new mechanism in a known world. It cannot supply an independent discovery.

## What the pilot decides

1. Pick surviving founders from the intact challenge, giving one slot to a missed survival prediction if available. Trace the first 3,000 challenge ticks and the final ancestry. Select up to four distinct births using transmission, coverage and descendant rules. This samples births and deliberately oversamples particular kinds.
2. Keep the birth, remove it with or without reserving the identifier, and keep it while skipping an identifier. A change in whether anyone survives opens the investigation. A change only in the population count stops after the screen. Every triggered birth gets the same opportunity.
3. Vary the child's presence and each parent's final charge independently. The eight combinations give twelve comparisons where one thing changes at the event. Test enforced rest, excluding the child or either parent from mating, and specific later ticks when warranted. Test a parent's first stored energy reading separately from the physical payment. Look for an additional later mating on a failed branch, with a nearby timing control.
4. Repeat the six core controls, up to two selected contrasts and up to one rescue with its matching base in four changed food sequences. Count a strict repeat only when the survival decisions agree on all six core controls. Preserve failed intact branches. The core repeat count alone says nothing about whether an additional intervention worked again.
5. Rank the original cases, write the timeline and explanation, and ask the next unresolved question. Stop at the [published boundary](PROTOCOL.md). The pilot cannot invent a new native intervention, identify a unique cause or establish a population frequency from these selected histories.

## Read and check

Open `Investigator.html` locally. Its data are embedded. The historical and fresh studies have separate reports. `report.json` holds the automatic order, every endpoint and the questions. `audit.json` contains the independent counts. The journal for each founder records why the next measurement was requested. Each event's directory has its original arms under `0` and the repeated arms grouped by food key. The [native guide](../causal_native/README.md) defines each operation and the family record.

The event clock starts at the challenge following 57,600 development ticks. Survival means one or more agents remain after 14,400 challenge ticks. A newborn can matter despite leaving nobody at the end. A preserved identifier aligns the immediate allocation only. A fee without a birth removes energy and a refund with a birth supplies it. Later decisions can change many other pairings. A different offspring identifier alone need not mean a different mating. A repeat at a fixed tick may find a different pair or no eligible agent.

```sh
python3 -B verify.py
python3 -B -m why_check "$WORK"
python3 -B -m inquiry.release "$WORK" --write "$WORK/my-results.json"
python3 -B -m inquiry.release "$WORK" --compare "$WORK/my-results.json"
```

The independent checker derives the expected branches and costs from raw evidence, checks the primary classification and redoes all twelve comparisons. It does not interpret prose. The full audit also regenerates the report and HTML and checks the journal. Compact results include fingerprints of the decompressed measurements and the complete ordered endpoint list, including nulls. Use an unused file for `--write`.

To see who mated next after a targeted exclusion, or compare the physical and stored balances side by side, run `python3 -B -m inquiry.paths "$WORK" --jobs 6`. This read-only analysis was added after the release trial. It audits first, reads every triggered case in the original order and writes JSON to standard output. It cannot change a choice or order new experiments. A partner is treated as the same known individual only if it was a parent or in the cohort alive before the birth. The delay compares first subsequent matings. In a changed food field a parent may already have mated before the tested tick.

## Reproduce the release

```sh
REPLICA="$(mktemp -d)"
python3 -B pilot.py reproduce "$REPLICA" --jobs 8
```

This repeats the published 1,536 starts and follow-ups and checks the measurements, ranked cases and report against `fieldwork/fresh/release.json`. It can take substantial CPU time. If interrupted, use `resume` and then `python3 -B pilot.py compare "$REPLICA" --jobs 8`. Reproduction preserves the original study label for exact comparison. It adds no new evidence. To check the supplied evidence without a simulator, use `python3 -B pilot.py compare fieldwork/fresh --jobs 8` inside the offline edition.
