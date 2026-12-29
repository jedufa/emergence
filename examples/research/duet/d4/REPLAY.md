# Reproduce the D4 CPU evidence

Run from the [repository root](../../../../README.md) with Python 3.14
and GCC 14.2 or a compatible C++20 compiler on a little-endian 64-bit
host. Native builds use the established W32 serial CPU path. They copy
sources into new private work directories. No CUDA runtime, external
service, private founder registry or reference genome is needed to
replay an assigned world. For fresh work, check the
[reservation procedure](reservations/README.md) first.

## Review and verification

```sh
export WORK="$(mktemp -d)"
P=examples.research.duet.d4
D=examples/research/duet/d4
python3 -BS -m tools.eiel assist regress --suite d4
python3 -BS -m "$P.verify" "$WORK/verification"
python3 -BS -m "$P.calibration" "$WORK/calibration" --jobs 6
cmp "$WORK/calibration/main.csv" "$D/data/calibration/trials.csv"
python3 -BS -m "$P.witness" "$WORK/witness-0" --panel 0
python3 -BS -m "$P.witness" "$WORK/witness-1" --panel 1
```

See [witness replay](data/witness/README.md) for conditional history
interruptions. The isolated reference binaries never run inside the
evolutionary executable. The portable checks reconstruct the reference
prefix, both historic entry and terminal archives, and the added
checkpoint payload independently of the files in the authors' work area.

## Original evolutionary assignments

```sh
for cohort in pilot discovery; do
    python3 -BS -m "$P.run" "$WORK/$cohort" "$cohort" --jobs 6
    python3 -BS -m "$P.run" "$WORK/$cohort-alt" "$cohort" --mode alt --jobs 6
    cmp "$WORK/$cohort/results.csv" "$WORK/$cohort-alt/results.csv"
    sed '1s/,emit,/,attack_attempts,/' "$D/data/$cohort/results.csv" |
        cmp - "$WORK/$cohort/results.csv"
    python3 -BS -m "$P.describe" "$cohort"
done
```

The v1 action-6 header has been corrected for new runs. Normalization
above touches only that label. For the unmodified v1 bytes use source
`fe5710f`. Each work directory includes the actual transformed-source
manifest, executable hash, receipt, exact native frames, full endpoint
counters, per-assignment errors, sealed living saves, review and timing.
The release checksum list binds the published files. Reruns use new
directories and never silently overwrite earlier evidence. Do not mix
the alternate build's images with a primary executable.

Use [run.simulate](run.py) with a new destination, the original executable,
seed, arm, field and period. Pass the original private assignment directory
as `parent` and stage 1 for tick 4,800 or 3 for tick 57,600. Only surviving
worlds can supply the corresponding save. A normal continuation checks
its loaded state, counters and endpoints against the uninterrupted parent.
[verify.py](verify.py) exercises these calls and the failure controls.
The final reporting frame is not a request for open-ended continuation.

## Follow-ups

```sh
for cohort in pilot discovery; do
    parent="$WORK/$cohort"
    python3 -BS -m "$P.follow" "$parent" "$WORK/$cohort-challenge" "$cohort" --jobs 6
    python3 -BS -m "$P.subjects" "$parent" "$WORK/$cohort-individuals" "$cohort" --jobs 4
    python3 -BS -m "$P.subjects_audit" "$parent" "$WORK/$cohort-individuals" "$cohort"
    python3 -BS -m "$P.histories" "$parent" "$WORK/$cohort-histories" "$cohort" --jobs 5
    for test in challenge individuals histories; do
        python3 -BS -m "$P.audit" "$parent" "$cohort" "$WORK/$cohort-$test" "$test"
    done
done
python3 -BS -m "$P.placement" "$WORK/pilot" "$WORK/discovery" "$WORK/placement"
```

The describe command audits the published rows. Use
`describe.describe(Path(path), cohort)` to summarize a newly created
directory. The cohort names here refer to replay of existing evidence. The
64 additional replication founders now have a separate [replay](#replication).
Tests across histories and interventions are dependent within a founder.
The [preliminary control error](data/pilot/challenge/README.md) has its
own superseded rows. Do not concatenate those with corrected outputs.

## Transfer and geometry

Use the work directories created above. The garden and transplant
read the separately verified history entry frames. The exception
diagnostic reads a verified geometry table from a subdirectory named
`structure`. The two independent calibration builds have already run.
No production campaign is dispatched by these commands.

```sh
for cohort in pilot discovery; do
    parent="$WORK/$cohort"
    history="$WORK/$cohort-histories"
    python3 -BS -m "$P.garden" "$history" "$WORK/$cohort-garden" "$cohort" --jobs 3
    python3 -BS -m "$P.transplant" "$parent" "$cohort" "$history" "$WORK/$cohort-transplant" --jobs 5
    python3 -BS -m "$P.structure" "$parent" "$parent/structure" "$cohort" --jobs 5
    python3 -BS -m "$P.exceptions" "$parent" "$cohort" "$WORK/$cohort-exceptions" --jobs 3
    mkdir "$parent/exceptions"
    cp "$WORK/$cohort-exceptions/"*.csv "$WORK/$cohort-exceptions/receipt.json" "$parent/exceptions/"
    python3 -BS -m "$P.feedback" "$parent" "$cohort" "$WORK/$cohort-feedback" --jobs 5
    mkdir "$parent/feedback"
    cp "$WORK/$cohort-feedback/"*.csv "$WORK/$cohort-feedback/receipt.json" "$parent/feedback/"
    python3 -BS -m "$P.meals" "$parent" "$cohort" "$WORK/$cohort-meals" --jobs 5
    for study in garden transplant structure exceptions feedback meals; do
        source="$WORK/$cohort-$study"
        if [ "$study" = structure ]; then source="$parent/structure"; fi
        cmp "$source/$study.csv" "$D/data/$cohort/$study/$study.csv"
    done
    python3 -BS -m "$P.comparisons" "$cohort"
done
python3 -BS -m "$P.comparator" "$WORK/pilot/structure" "$WORK/discovery/structure" "$WORK/comparator"
for name in carrier.json development.csv discovery.csv pilot.csv interventions.csv audit.json; do
    cmp "$WORK/comparator/$name" "$D/data/comparator/$name"
done
```

The [original development driver](https://github.com/jedufa/emergence/blob/baf6a8f76ee712282d7df24b82afcec720846887/examples/research/duet/d4/histories.cpp)
was factored into [shared code](upbringing.hpp) after the first history
runs. Source lists and binaries are expected to differ. The stored
assignment rows and canonical state digests are the replay targets.
The growth adjustment, sensor plumbing, observation and simulation model
are unchanged. Timings and source receipts are run-specific. Transplants
copy exactly bytes 2,240 through 23,743 inclusive and header words 6–9
and 19–21 from a within-origin donor. The Python supervisor independently
reconstructs the expected byte string. Occupancy stays with the recipient.

The normal D4 model supports sealed local continuation. The extra history,
geometry, isolation and transplant drivers are bounded diagnostic replays
from their recorded parents. Their boundary frames are verification data,
not mid-intervention restart points. The `history` arm and test schedule
are required to reproduce them. No raw image may be silently substituted
for a sealed normal save.

## Model boundaries and fields

- [Configuration and schedule](ecology.hpp) hold the independent
  switches. The disposable [build adapter](build.py) inserts renewal
  before the capacity cap. [Environment](native.hpp) preserves the
  original sensor channels. The native interleaved hazards use the
  founder key. The additional `field` key drives only D4 geography.
  A worker owns one world at a time. Calls are not thread-safe within
  one process. Python parallelism launches separate native processes.
- The [observer](observe.hpp) never chooses an action. Counts cover
  all phases unless specified. `paid` counts processing charges. `risk`
  is the number of decisions on a harmful site before movement. `good`
  and `bad` count nonempty harvests, `empty` counts unproductive gathers.
  `earned` and `lost` sum the signed intake magnitudes separately.
  `relocated` requires a successful move and surviving the tick.
  `sites` counts distinct harvested cells, pooled across inhabitants.
- A revisit matches that UID's previous nonempty harvest site. A return
  also requires a departure between those harvests. Intervening harvest
  elsewhere starts a new pair. Rates after good and bad food require a
  next decision by the same individual. `max_depth` tracks the longest
  observed parental path, adding one to the greater parental depth.
- The established developmental assay samples ticks congruent to 7
  modulo 19. `different`, `favors`, `avoids` use the private lag-three
  balance probe after eligibility checks. Other readings and current
  observations are fixed. `memory_changes` compares the actual action
  to scoring with zero private contribution. `immediate_gain` and
  `immediate_loss` consider only gather/rest changes before mating.
  None of these scores affect populations. Challenge `altered` counts
  changed score vectors, including cases with unchanged winners.
- The historic rule includes implicit delayed costs of consumption
  through pending impact and waste. Movement and failed sampling already
  consume time and energy. These facts motivate the initial focus on
  renewal and quality. Separate organs, a new observation action, a
  second physiological currency and cooperation incentives are absent.

For the second build of the fast-rotation readout test, repeat
`feedback` in a new directory with `--mode main`. Its default build is
`alt` to cross-check the intact and latest-only paths previously run by
the primary comparison executable. The other comparison drivers default
to `main`. Both versions of the garden run in one invocation.

## Replication

Start a fresh [Assist CPU campaign](commands.md) for new studies.
Reproduce the published four arms with the following commands. Use
an absolute private directory in WORK. The historical interventions
are independent replays of the same founders and never change the
reference panel.

```sh
set -e
P=examples.research.duet.d4
D=examples/research/duet/d4
python3 -BS -m "$P.run" "$WORK/replication" replication --jobs 6
cmp "$D/data/replication/results.csv" "$WORK/replication/results.csv"
python3 -BS -m "$P.structure" "$WORK/replication" "$WORK/geometry" replication --jobs 6
cmp "$D/data/replication/structure/structure.csv" "$WORK/geometry/structure.csv"
python3 -BS -m "$P.replication.assess"
python3 -BS -m "$P.functional" "$WORK/geometry" replication "$WORK/readings" --jobs 4
python3 -BS -m "$P.functional_audit" "$WORK/geometry" replication "$WORK/readings"
python3 -BS -m "$P.replication.contrast" "$WORK/contrasts" --jobs 4
cmp "$D/data/replication/contrast/cases.csv" "$WORK/contrasts/evidence/cases.csv"
python3 -BS -m "$P.recovery" "$WORK/interruptions"
```

Append `--mode alt` to the run, structure or functional command in
another directory for an independent build. The last two commands
that run native interventions and interruptions already use both.
The live recovery test kills its own child processes.

## Expansion and causal tests

These commands start from the root with a new external `WORK` and
the `P` and `D` values set above. To verify the stored work without
repeating evolution, run the following.

```sh
python3 -BS -m tools.eiel assist d4 evidence
python3 -BS -m "$P.expansion.archive" restore "$D/data/expansion" "$WORK/ledgers" > "$WORK/summary.json"
for assay in isolated_loop held_loop; do
    python3 -BS -m "$P.$assay" --verify "$D/data/$assay"
done
```

The restored tables can drive additional native replays. These are
optional, potentially long CPU jobs. For example, to repeat one whole
block and compare its trajectories with the stored table, run this.
The blind review reads no outcomes. Rebuilds can have different source,
timing or model receipts.

```sh
b=b05
python3 -BS -m "$P.paired" "$D/expansion/$b/assignments.csv" --blind-only > "$WORK/$b-blind.json"
python3 -BS -m tools.eiel assist d4 run "$b" "$WORK/$b" --jobs 4
python3 -BS -m tools.eiel assist d4 audit "$WORK/$b"
python3 -BS -m "$P.expansion.ledger" "$b" "$WORK/$b" "$WORK/$b-analysis"
for file in results.csv circuits.csv paired.json; do
    cmp "$WORK/$b-analysis/$file" "$WORK/ledgers/$b/$file"
done
python3 -BS -m "$P.expansion.causal" "$WORK/ledgers" "$WORK/interventions" "$b" --jobs 2
for kind in narrow wide; do
    for file in cases.csv census.csv development.csv audit.json; do
        cmp "$WORK/interventions/$b/$kind/evidence/$file" "$WORK/ledgers/$b/$kind/$file"
    done
done
```

The original expansion used the default plan at `f743b8f`. Preserve
that identity when resuming an existing run. A new run with paired
Autopilot enabled has a different plan and receipt. The separate
intervention command needs the restored tables and original block
specifications. It reconstructs the physical state from founding.
Zero-carrier blocks omit empty case tables.

## Older observations

Use new directories for these optional CPU reproductions. Both
isolated assays run two native builds and verify the private traces.

```sh
python3 -BS -m "$P.residual" "$WORK/residual" --jobs 1
cmp "$D/data/residual/readouts.csv" "$WORK/residual/readouts.csv"
for assay in isolated_loop held_loop; do
    python3 -BS -m "$P.$assay" "$WORK/residual" "$WORK/$assay"
    python3 -BS -m "$P.$assay" --verify "$WORK/$assay/aggregate"
    for file in populations.csv summary.json; do
        cmp "$D/data/$assay/$file" "$WORK/$assay/aggregate/$file"
    done
done
cmp "$D/data/held_loop/sensitivity.json" "$WORK/held_loop/aggregate/sensitivity.json"
```

## From isolated survival to direct reproduction

[The selected subjects](focal.md) are drawn within a particular
structural class. Their intact replays return to the original
population states. This command uses only the restored expansion
tables and fresh CPU builds.

```sh
python3 -BS -m "$P.focal" "$WORK/ledgers" "$WORK/focal"
cmp "$D/data/focal/communities.csv" "$WORK/focal/communities.csv"
```

[The second panel](second_panel.md) samples irrespective of controller
structure. The [in-community test](parents.md) uses those same
subjects and restores their sealed development state. Use **fresh
ledgers from the matching executable** for this replay. The archived
model hashes identify the original binaries. A different build cannot
authenticate their checkpoints. The following example repeats a single
block. The build commands are needed only once per new directory.

```sh
b=b09
python3 -BS -m tools.eiel assist d4 run "$b" "$WORK/$b" --jobs 4
python3 -BS -m tools.eiel assist d4 audit "$WORK/$b"
python3 -BS -m "$P.expansion.ledger" "$b" "$WORK/$b" "$WORK/new/$b"
cmp "$WORK/new/$b/results.csv" "$WORK/ledgers/$b/results.csv"
for test in second_panel parents; do
    python3 -BS -m "$P.$test" build "$WORK/$test"
    python3 -BS -m "$P.$test" run "$WORK/new" "$WORK/$test" "$b" "$WORK/$b" --jobs 2
done
```

Retain private tapes and checkpoints outside Git. Only the derived
community and map tables and digests belong in the public evidence.
The individual scoring changes have no role in the evolutionary run.
