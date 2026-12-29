# Run a D4 CPU campaign with Assist

From the repository root on Linux, use Python 3.11+, Git, g++ with C++20
and private local storage outside the checkout. The command builds the
[serial Duet model](world.cpp) locally. It never draws founders, starts
a GPU job or publishes results.

## Read the evidence without running a simulation

```sh
python3 -BS -m tools.eiel assist d4 evidence
python3 -BS -m tools.eiel assist --full d4 evidence
```

These commands restore and verify the [paired expansion](data/expansion/README.md)
in temporary storage. They check the assignments, physical counters,
reconstructed Autopilot reports, circuit counts and intervention tables.
`complete` means all 16 blocks and their interventions are present.
The positive direction is rotating scattered minus fixed clustered.
The full report adds exposure, turnover, behavior and intervention
components. This audit cannot replay the native frames from aggregates.

To check related experiments separately, use the same command with
one of the following study names. Both use local evidence only.

```sh
python3 -BS -m tools.eiel assist d4 evidence --study pressure
python3 -BS -m tools.eiel assist d4 evidence --study feedback
```

- `pressure` verifies how the calibrated difficulty was chosen, the
  second set of 512 assignments and the joint transfer results for
  two speeds. Positive differences favor permuted over ordered exposure
  in that last comparison.
- `feedback` checks isolated energy and direct parental contributions
  for 161 entrants among 1,024 assigned populations. Positive values
  favor keeping the original private observations. The selected
  single-row tests have their own denominator. Sign balance in
  percentage points is the fraction of winning minus losing origins,
  including ties in the denominator. The totals are in physical units.

## Try a short replay

This published pilot founder went extinct early in all four arms.
The complete replay should report 1,817 ticks and 67,719 decisions.
The limit here pauses after two assignments and leaves the plan intact.

```sh
set -e
work=$(mktemp -d)
request="$work/request.json"
study="$work/study"
echo '{"schema":"duet.d4.cpu.v1","cohort":"pilot","origins":[1130115396]}' > "$request"
python3 -BS -m tools.eiel assist d4 validate "$request"
python3 -BS -m tools.eiel assist --full d4 plan "$request"
python3 -BS -m tools.eiel assist d4 run "$request" "$study" --limit 2
python3 -BS -m tools.eiel assist d4 status "$study"
python3 -BS -m tools.eiel assist tracks --cpu "$study"
python3 -BS -m tools.eiel assist d4 resume "$study" --jobs 2
python3 -BS -m tools.eiel assist d4 audit "$study"
cat "$study/join/results.csv"
```

`validate` and `plan` check assignments without building or running.
`plan` shows the first matched schedule and maximum logical work.
Use `assist --full d4 plan` for every assignment. Run in a **new**
directory. Only resume a trusted directory you created, as resume
executes its preserved binary.

## Replay a complete living population

This is a selected [discovery case](data/comparator/README.md).
The first request above is faster if you only want to check installation.
With the same external `work` directory, replay one population through
development and challenge using the original scattered eight-tick clock.

```sh
echo '{"schema":"duet.d4.cpu.v1","cohort":"discovery","origins":[1141044428],"arms":["combined"],"layout":"rotating_scattered"}' > "$work/rapid.json"
python3 -BS -m tools.eiel assist d4 plan "$work/rapid.json"
python3 -BS -m tools.eiel assist d4 run "$work/rapid.json" "$work/living"
python3 -BS -m tools.eiel assist d4 audit "$work/living"
```

Expect 72,000 ticks, 35,227,739 decisions, 218,374 births and 493
individuals at the end. The plan reports `reused origins` because
the layout differs from the original four arms. For an independent
comparison to the [geometry table](data/discovery/structure/structure.csv)
check all 21 matching fields, including five frame hashes.

```sh
python3 -BS - "$work/living" <<'PYTHON'
import csv, sys
from pathlib import Path
def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))
records = rows(Path("examples/research/duet/d4/data/discovery/structure/structure.csv"))
expected, = [x for x in records if x["seed"] == "1141044428" and x["layout"] == "rotating_scattered"]
actual, = rows(Path(sys.argv[1])/"join/results.csv")
keys = expected.keys() & actual.keys()
assert len(keys) == 21 and all(expected[k] == actual[k] for k in keys)
print("Reproduced all 21 shared fields")
PYTHON
```

## Choose a request

Use a JSON object with `schema` set to `duet.d4.cpu.v1` and exactly one
of `cohort` and `experiment`. Every world starts under its chosen ecology.
The maximum is 57,600 developmental ticks followed by 14,400 challenge
ticks with mutation frozen. The default risk threshold rises from 144
to 384 per 1,024 at that boundary. Each matched set shares one field key.

| Option | Meaning |
| --- | --- |
| `cohort` | `pilot`, `discovery` or `replication` reuses a published panel. `b01` through `b16` select reserved expansion blocks. |
| `experiment` | Name of an existing CPU study in a separate Assist registry. |
| `origins`, `arms` | Optional nonempty lists of assigned founder IDs and labels for published panels only. Order follows the reservation. |
| `layout` | `fixed` (default), `scattered`, `rotating` or `rotating_scattered`. Changes the hidden quality addresses in `hidden` and `combined`. |
| `rate` | Ticks per step around the 256-patch ring, 1–72,000, default 8. Only specify this for a rotating layout. |
| `period` | 0 disables seasons. A positive integer up to 72,000 swaps growth bands and redraws persistent qualities at that interval, across every selected arm where applicable. Independent of rotation. |
| `development_risk` | Integer 0–1,024 for the entire developmental phase, or a list of exactly 24 such integers, one per 2,400-tick block. Default 144 throughout. |
| `challenge_risk` | Integer 0–1,024 for the 14,400-tick challenge. Default 384. |
| `mode` | `main` (default) or `alt` for the alternate CPU build. |
| `autopilot` | Defaults to true for a complete four-arm panel of at least two founders. The complete `combined` and `rotating_scattered` pair also supports explicit `true` for two or more founders. |

The four standard arms are `baseline`, `regeneration` (slower recovery
at low stock), `hidden` (persistent quality) and `combined` (both).
A reference replay checks every counter and frame digest against the
published table. Changing the schedule, layout or threshold labels a replay
`reused origins`. For example, this [layout experiment](STRUCTURE.md)
uses the same founder with fast dispersed quality changes.

```json
{"schema":"duet.d4.cpu.v1","cohort":"pilot","origins":[1130115396],"arms":["combined"],"layout":"rotating_scattered","rate":8}
```

To vary challenge pressure on an origin known to reach entry, compare
the following request with a separate run omitting `challenge_risk`.
This is one reused founder. Each arm in a request receives the same
threshold.

```json
{"schema":"duet.d4.cpu.v1","cohort":"pilot","origins":[1130280209],"arms":["combined"],"layout":"rotating_scattered","challenge_risk":0}
```

Quality ranks below the threshold spoil. At 0 no bites spoil. At 1,024
all bites spoil. A finite field and an organism's actual encounters can
differ from the nominal fraction. The historical `structure.csv` column
`challenge_risk` counts decisions at spoiled sites. The existing
CPU rules support both endpoints. For a schedule that changes only the
last developmental block, add this property to the request.

```json
{"development_risk":[144,144,144,144,144,144,144,144,144,144,144,144,
                     144,144,144,144,144,144,144,144,144,144,144,0]}
```

Block 1 starts at tick 0 and block 24 at 55,200. The challenge begins at
57,600. Seasons and rotation keep their own clocks. `d4 plan` reports
the developmental and challenge values in `risk_per_1024`. For a changed
developmental schedule, each task includes the full list of thresholds.

Default development retains version 1 or 2 checkpoint headers, or
version 3 with a changed challenge. Nondefault development uses version
4 from founding. A restart must match the full schedule, including
thresholds for blocks the world has yet to reach.

The [expansion](expansion/README.md) fixes both arms, every origin and
the schedule. The label `rotating_scattered` runs `combined` with
scattered addresses and an eight-tick rotation. Keep the default layout
and period. Omit both risk options on all blocks and on any plan with
the named `rotating_scattered` arm. The layout of the same name on
`combined` or `hidden` supports a custom risk as shown above.
Each expansion rerun compares the complete counters and state hashes
with the shipped block. For a registered block the short name also works in place
of a JSON file, e.g. `python3 -BS -m tools.eiel assist d4 plan b01`.
If that name exists locally, use an explicit path like `./b01` to read
the file, or specify `"cohort":"b01"` in a JSON request for the block.
Coordinate study admission and stopping rules before execution.

## Run a separately reserved experiment

First coordinate founder and field keys with other tracks. Use an
[Assist reservation](../../../../tools/assist/README.md#register-a-matched-experiment-and-analyze-every-founder)
outside the checkout. Specify `backend` as `cpu`, a disjoint
`field_first`, the default phase lengths, two or more D4 arm labels
and planned survival contrasts. The special expansion arm is also
available with its fixed layout. Preserve every assignment.

For an existing reservation named `example`, set `registry` to the
registry directory and `excluded` to a nonempty file of additional
excluded IDs, one per line. The file is optional when no extra ledger
is available. Keep run directories outside the registry.

```sh
echo '{"schema":"duet.d4.cpu.v1","experiment":"example","period":2400}' > "$work/custom.json"
python3 -BS -m tools.eiel assist d4 plan "$work/custom.json" \
    --registry "$registry" --reserved "$excluded"
```

Use the same options on `run` and `resume`. Before admitting custom
work, Assist verifies the stored artifacts and checks registry conflicts,
all D4 reservations, known public inventories and supplied exclusions.
For repository cohorts, `--reserved` checks the selected founder and field
keys against additional exclusions. Other hosts' private ledgers remain
unknown unless supplied.

Keep an immutable copy of the exclusions for the duration of a run.
`model.json` records the SHA-256 digest. To admit more worlds, `resume`
requires the same bytes, including line endings, or the continued absence
of `--reserved` if you began without it. A relocated copy is fine.
If coordination identifies a new conflict, pause the run and record it
before deciding whether any remaining work is appropriate.

## Stop, recover and inspect

- `--jobs 1` through `--jobs 9` bound concurrent serial worlds. The
  default is one. A free slot takes the next assignment immediately.
  `--limit N` bounds new attempts for that invocation.
- While running, use `d4 status "$study"` for committed counts or
  `d4 stop "$study"` to stop admission and drain active worlds.
  Resume clears the pause marker. A worker error also stops admission.
- After interruption, `resume` checks completed cases and starts a
  separate attempt for each unfinished world. It uses the latest
  verified sealed stage across attempts, at 57,600 or 4,800 ticks,
  or starts from founding if neither exists. Damaged seals fail closed.
  Keep the original sources and binary. Restore the original checkout
  on dependency drift. Git revision changes alone do not invalidate a run.
  Use the original build's source revision for older campaigns, including
  `9145d9f`,
  [cf1a18b](https://github.com/jedufa/emergence/tree/cf1a18b) and
  [f743b8f](https://github.com/jedufa/emergence/tree/f743b8f).
  The last of these predates ledger pinning and additional physical checks.
- `audit` checks the native reports, physical bounds and frame digests
  and reconstructs the join. It needs no private exclusion file.
  Exit 1 indicates an incomplete join. Invalid evidence or arguments
  exit 2. `status` only counts directories.
- `assist tracks --cpu "$study"` also reports the campaign's writer
  lock. This lets you monitor a D4 run alongside other CPU or GPU
  studies without opening individual result files.

The study retains the frozen `plan.json`, `reservation/`, local build,
`model.json` with source and binary identities, earlier `attempts/`
and per-world native evidence and receipts in `cases/`. A complete
`join/` contains plan-ordered `results.csv` including early losses,
a `receipt.json` with matched contrasts and, when enabled, an
[Autopilot review](review.py) in `review.json`. Totals count the
successful trajectories once and exclude extra work on retries.
Survival and nominated follow-ups do not establish learning.

Use `assist d4 audit` for these tables. Their `ticks` column records
elapsed time since founding, including early stops. The generic
`assist analyze` command expects a planned challenge length there.
To save the [paired Autopilot review](paired.md) at the join and recheck
it during audit, request it explicitly before starting a complete paired
run. The short block name preserves the original study plan with separate
analysis. This example validates a 256-world request without executing it.

```sh
echo '{"schema":"duet.d4.cpu.v1","cohort":"b01","autopilot":true}' > "$work/pair.json"
python3 -BS -m tools.eiel assist d4 plan "$work/pair.json"
```

For completed blocks with separate analysis, run the read-only
[paired review](paired.md) with `study` set to its work directory.

```sh
python3 -BS -m tools.eiel assist d4 audit "$study"
python3 -BS -m examples.research.duet.d4.paired \
    "$study/reservation/assignments.csv" "$study/join/results.csv"
```

Run the CLI regression checks with
`python3 -BS -m unittest -v tests.assist.test_d4`.

## Validate an integration

After a change to shared headers, check all CPU experiments in a
disposable copy, including research-only callers. The native check builds
the main executable and performs a syntax check on every D4 translation
unit. The suite also audits archived counters and CPU replay receipts.

```sh
python3 -BS -m examples.research.duet.d4.native_check "$work/headers" --jobs 2
python3 -BS -m tools.eiel assist regress --suite d4
```

The ecology portion of each default save occupies 24 bytes or 32
with layout metadata. A custom challenge alone uses 36 including layout, rate and pressure.
A changed development schedule uses 132 bytes. These sizes are
independent of population and map occupancy.
