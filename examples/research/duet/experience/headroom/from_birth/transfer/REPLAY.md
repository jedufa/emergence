# Reproduce the price experiments

Both experiments use the CPU research drivers. From the repository root
with Python 3.10+ and its standard library, check the existing evidence
without simulation.

```bash
d=examples/research/duet/experience/headroom/from_birth/transfer
python3 -BS "$d/../forecast/test_forecast.py"
python3 -BS "$d/test_transfer.py"
python3 -BS "$d/test_overlap.py"
python3 -BS "$d/switch/test_switch.py"
python3 -BS "$d/checkpoints.py"
python3 -BS "$d/describe.py"
python3 -BS "$d/audit.py"
python3 -BS "$d/switch/audit.py"
python3 -BS "$d/crosscheck.py" --switch "$d/switch/data"
python3 -BS "$d/sensitivity.py"
python3 -BS "$d/sensitivity.py" --switch "$d/switch/data"
```

The [transfer audit](audit.py) splits the window tables back into raw
cases, matches eight alternate replays, reconstructs the forecasts and
recalculates every derived file. The [switch audit](switch/audit.py)
uses those same retained rows to reconstruct the repeated challenge
records. It checks the separately recorded run digests, every developmental
prefix and each slot on the first high-risk step. The [independent
check](crosscheck.py) reads raw windows without importing the study
modules. It recomputes both flags, calibration, errors and all 14
test decisions. It counts placements of flags at fixed outcomes
and sums the probability of equally or more imbalanced signs.

The CSV key check has a known limitation. It missed [one earlier
assignment](OVERLAP_PLAN.md) in executable source. [sensitivity.py](sensitivity.py)
recalculates the tests after dropping exactly that assigned key
from all four treatments. It uses independent raw-window readings
and checks both exact probability calculations. To regenerate the
sensitivity tables in a new directory, add `--build --out DIRECTORY`
to each of the last two commands using a separate path per command.

For the optional historical key check, add `--archive` followed by the
path to `Emergence_How_Memory_Evolved_Evidence.zip` to the transfer
audit or the [launcher](panel.py). The [earlier inventory](../../../HANDOFF_FILES.md)
locates the archive. Every archived data CSV is checked against the
[release digests](../../../OPPORTUNITY_MEASUREMENTS.json) before
reading any of its identifiers. The historical data are not required
to simulate fresh trajectories.

## Fresh simulations

The original run used Linux x86-64, GCC 14.2.0 and Python 3.12.16.
Use g++ with C++20 and support for `-ftrivial-auto-var-init=pattern`.
Choose an unused path outside the source tree. Set the number of jobs
to the available CPU and memory budget. The main panel can be resumed
using `--resume` after interruption on identical inputs. It skips files
already written and the subsequent checks still require every assigned
case. Preserve any incomplete outputs separately before rerunning them.

```bash
d=examples/research/duet/experience/headroom/from_birth/transfer
w=$(mktemp -d)
python3 -BS "$d/panel.py" "$w/raw" --jobs 2
python3 -BS "$d/forecast.py" "$w/raw" "$w/flags.csv"
cmp "$w/flags.csv" "$d/predictions.csv"
python3 -BS "$d/checkpoints.py" --raw "$w/raw" --folder "$w/blocks"
python3 -BS "$d/checkpoints.py" --folder "$w/blocks" --predictions "$w/flags.csv"
diff -r "$d/checkpoints" "$w/blocks"
python3 -BS "$d/audit.py" "$w/data" --build --raw "$w/raw" --predictions "$w/flags.csv"
diff -r "$d/data" "$w/data"
python3 -BS "$d/switch/run.py" "$w/raw-switch" --jobs 2
python3 -BS "$d/switch/audit.py" "$w/switch" --build --raw "$w/raw-switch" --main "$w/data"
diff -r "$d/switch/data" "$w/switch"
python3 -BS "$d/crosscheck.py" --flags "$w/flags.csv" --data "$w/data" --switch "$w/switch"
```

The first launcher uses the [same C++ source](../world.cpp) as the
original paid study. The cheaper run builds a temporary copy with
two substitutions, the charge denominator 128 becomes 256 and the
check mask 127 becomes 255. See `source()` in the launcher. Each
personal debit is checked against the random draw and actual change in
energy. The alternate compiles use `-O2` and patterned initialization
instead of the primary `-O3`. Both keep assertions enabled.

The [crossover driver](switch/world.cpp) separately replays each of the
128 developmental histories in the matched set. Each challenge starts
from a full copy. The first high-risk step also runs on two disposable
copies. A shadow resource update produces the reference controller
choice before payment, followed by a native step with the applicable
personal debit. Every living slot must execute the expected action.
The main simulations never use these diagnostic states. Aggregate
records cannot recover every intermediate controller state. Replaying
the drivers is necessary to inspect those states.

## Evidence map

* [predictions.csv](predictions.csv) contains a SHA-256 digest of the
  header and 24 developmental rows per case. Probes, counts, flags and
  the switch census all precede challenge analysis. Printed fractions
  are rounded to 12 significant digits. Decisions use exact counts.
* In [data](data), `cheap` means width / 256, `standard` means width / 128.
  The two folders each have up to 32 cases per numbered window file.
  A case has 24 mild windows followed by four windows apiece for sign
  six, sign seven, sign eight and the intact challenge. See the [earlier
  column guide](../forecast/REPLAY.md). The last three mild windows
  supply the source response counts. The substitution arms have zero
  probes by design. `altered` counts scoring changes, which may leave
  the chosen action unchanged. Controls are separate repeats.
* [cases.csv](data/cases.csv) joins each forecast to its four endpoints,
  with all false alarms and misses retained. [attrition.csv](data/attrition.csv)
  counts populations exposed and lost in each window. [calibration.csv](data/calibration.csv)
  compares observed success rates to the original 256-key rates for
  each flag group. [scores.csv](data/scores.csv) compares mean squared
  probability error against applying the earlier overall rate to every
  key. An empty denominator leaves a rate blank.
* [enrichment.csv](data/enrichment.csv) and [paired.csv](data/paired.csv)
  retain the six transfer tests. The two paired accuracy tests count
  individual origins classified correctly. The price comparisons use
  only the 64 shared keys. Positive differences favor the first column.
* In [switch/data](switch/data), directory names give the developmental
  price. Each numbered file contains the same 24 developmental windows
  followed by challenges at **the other price**. Same-price records
  are in the main panel. [replays.csv](switch/data/replays.csv)
  retains hashes and bill counts. The raw digest covers 24 development
  lines, one slot check, 16 repeated challenge rows and 16 changed-price
  rows without a header. The two case digests each include the original
  header and the 40 corresponding windows.
* In [first.csv](switch/data/first.csv), columns hold 512 slots each.
  A dot denotes an empty slot. Action codes run from 0 to 6. A fee
  of 1 denotes an actual debit. In [pairs.csv](switch/data/pairs.csv)
  and [patterns.csv](switch/data/patterns.csv), the two letters stand
  for development then challenge, `c` cheap and `s` standard.
  Differences are cheap minus standard with the named other period
  fixed. [tests.csv](switch/data/tests.csv) retains all eight decisions.
