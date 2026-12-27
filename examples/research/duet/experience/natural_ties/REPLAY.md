# Reproduce the conditional memory studies

Run from the root of the research branch on little-endian Linux with
Python 3.10+ and a C++20 g++ compiler. These are private CPU builds.
Use fresh directories. The scripts need no GPU, installed Python packages
or saved native frames. First check the prior [measurement](README.md)
and [forecast](measurement/forecast.csv).

```bash
g=examples/research/duet/experience/natural_ties
python3 -BS "$g/forecast.py"
node "$g/explore.mjs"
python3 -BS "$g/test_natural_ties.py"
```

The Python checks cover the original windows, field assignment, matched
response calculations and forecast rule. The optional Node command
independently checks the decision summaries. The full historical key
check additionally accepts the earlier [evidence archive](../OPPORTUNITY_RELEASE.md)
data directory via `--archive` on each study verifier.

## Unrestricted and conditional replacements

```bash
mkdir fresh-ties
python3 -BS "$g/run.py" measure fresh-ties/probe --jobs 2
python3 -BS "$g/run.py" measure fresh-ties/probe-alt --alt --jobs 2
python3 -BS "$g/forecast.py" --raw fresh-ties/probe
python3 -BS "$g/run.py" test fresh-ties/test --jobs 2
python3 -BS "$g/run.py" test fresh-ties/test-alt --alt --jobs 2
python3 -BS "$g/verify.py" --raw fresh-ties
python3 -BS "$g/verify.py"
```

The first verification command reads every raw reporting interval,
compares controls, checks state frames and digests, and rebuilds all
tables. The final command verifies the compact data alone. To start
with the committed measurements, omit the two measurement runs and
their raw forecast check. Pass `--reuse-measurement` to the raw
verifier. That mode still compares the sealed measurements, all 532
prior reporting intervals and the new runs' 38 entry hashes with
the original panels. It skips rechecking the native measurement
endpoints and the two alternate measurement builds.

The [driver](run.py) builds a temporary copy of
[the original experiment](../opening/long.cpp) instrumented by the
[no-new-mutation observer](../origin_link/no_new/inherit.hpp).
The [branch launcher](paths.cpp) regenerates each uninterrupted
history from founders. The [observer](gate.hpp) counts opportunities
before applying any gate. Mode −1 denotes prior history, −2 the
3,600-step decision study. Modes zero through six are control,
D→E on all eligible choices, ties only and non-ties only, followed
by the corresponding C→B arms. In test windows `eligible_age`
counts choices admitted by the gate. `unequal_readings` also
requires unequal replacement values. `altered` additionally requires
a changed score vector. These are successive filters. The action
itself can remain unchanged. After extinction the clock stops and
the remaining scheduled windows have zero new activity.

## Matching the interventions

```bash
python3 -BS "$g/matched/foraging.py" fresh-pairs fresh-sequences --jobs 2
python3 -BS "$g/matched/run.py" fresh-pairs-alt --alt --jobs 2
python3 -BS "$g/matched/controls.py" --raw fresh-pairs --alt fresh-pairs-alt
python3 -BS "$g/matched/verify.py" --raw fresh-pairs --alt fresh-pairs-alt
python3 -BS "$g/matched/verify.py"
python3 -BS "$g/matched/controls.py"
python3 -BS "$g/matched/check_foraging.py" --raw fresh-sequences
python3 -BS "$g/matched/check_foraging.py"
```

The [second study](matched/PLAN.md) uses 57 different fields.
[Single-step advancement](matched/step.hpp) permits synchronized
matching. Each world computes proposed actions at updated sites
before either advances. The step resets the observer's within-window
breeder flags, which are excluded from this study. Cumulative native
life-cycle totals, actual memory, energy and action choices persist.
The two calibration origins each repeat one old field in three arms,
including two unrestricted-dose replays. The new runner must reproduce
the regular runner's active population, width, depth, time, choices
counted, births, charges, parental copies, harvests and energy
accounting at all four boundaries and the full living endpoint digests.

The paired arms record living-agent steps as `decisions`, one choice
per living agent per tick. The `paired_ticks` column counts steps with
both worlds alive, `common` counts those with a potential changed action
on both sides, and `applied_ticks` counts those with a match under the
specified rule. The `applied` column counts individual changes.
Transition records give the original and revised action numbers.
Zero means resting and five gathering. Positive and negative amounts
are the potential harvest at the pre-action site, regardless of choice.
Original and revised immediate payoffs include actual signed harvest
when gathering, and the action and movement costs where applicable.
To price one actor's original movement keep all peers' selected
actions fixed, then resolve occupancy and minimum-ID priority.
The realized post-action energy before reproductive transfer must
match the priced revised action after deducting the current memory bill.

The [passive observation plan](matched/FORAGING_PLAN.md) adds separate
measurements on the ordinary controls. For this replay, the primary
driver with the [observer](matched/foraging.hpp) writes the same
state and intervention records as the paired driver without it.
The alternate build is always uninstrumented for this additional
measurement. The raw verifier requires both versions to agree on the
two calibration origins, including all six fresh control histories.
Each observation row spans a 3,600-step reporting window. The
`actual` and `opposite` columns count signed energy before the current
action cost only for cases of gathering privately switched to resting.
An intervention-only replay may use
`python3 -BS "$g/matched/run.py" fresh-pairs --jobs 2` instead of
the first command and omit the two passive observation checks.

The [paired controls](matched/controls.py) compare the raw byte
streams first. The reader groups interleaved paired windows by
trajectory and part for the compact tables. Running without raw files
checks that the assigned control windows, transition totals and
terminal state hashes reproduce the alternate-build receipt. Empty
endpoint digests denote extinction. Six trajectories repeat earlier
fields and are excluded from all new outcome analyses.

For descriptive summaries `contrasts.csv` gives one row per origin.
For each rule, positive differences in survival, population, births
and living agent-steps favor the unequal intervention. The loss
difference is tied minus unequal so positive values also indicate
greater cost to the tied group. Each `type_minus_count` column
subtracts the count-only difference from the direction-matched
difference. Changes in that contrast can reflect both the composition
and number of interventions. The `directions.csv` table sums the
individual ordered choice transitions for each branch. Neither table
adds a test to the planned family.

## Provenance and implementation checks

The alternate build uses different optimization flags and the second
implementation of mating eligibility. It edits a temporary copy of
the reading history for scoring. The primary build substitutes at
reconstruction only. For matched pairs the alternate build also
reverses the order of world advancement. It must match all observations
and every recorded native frame of the first origin of each source
panel. Frozen births check parental strands, silent loci and native
allele blocks. Living terminal frames are parsed to reconstruct hidden
states from true history and check that all additional memory strands
occurred in the same source population.

The verifiers with `--raw` also accept `--write --data NEW_FOLDER`
to create compact results separately. For the matched study the
original conditional test tables must already be present, since they
provide the calibration controls. Each driver also accepts `--lock`
with a common local filename to serialize compilers across independent
runs. The worker count affects scheduling only.
