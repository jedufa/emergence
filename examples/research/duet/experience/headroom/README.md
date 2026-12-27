# Can growth make longer memory useful?

This CPU-only W32 study asks how the engine's mutation and expression
rules affect the path from an empty chromosome to a useful delay.
The [reachability argument](ACCESS.md) separates a hard limit on direct
memory from the cost of constructing a path below it. A circuit can have
room for a delay without expressing it, express it without changing a
winner, or change decisions without improving survival.

See the [main results](RESULTS.md) and the plans in the order they were written.

* [Primary comparison](PLAN.md) uses 48 new seeds under four ways of
  growing or capping an ordered circuit.
* [Inherited links](ATTRIBUTION.md) marks introduced connections on a
  selected replay and varies all 4,096 possible twelve-sign histories.
* [Positive control](REGISTER.md) gives three additional populations per
  seed a permanent shift-register architecture, using the first 24 seeds.
  [Results and controls](REGISTER_RESULTS.md) separate storage from use.
* [Blank survivor](BLANK.md) follows both memory strands of one responding
  animal back to the founders. Its [transmission record](BLANK_RESULTS.md)
  is a selected example inspected after observing survival.
* [Mutation withdrawal](FROZEN.md) returns to all 48 move seeds and
  tests access to the seventh sign without new mutations after the switch.
  [Results](FROZEN_RESULTS.md) show which original successes persist.
* [Storage charge](TOLL_RESULTS.md) introduces a width-dependent fee at
  the risk increase on all 48 original move seeds.

This starts with the study's prepared foragers, two empty memory strands
per animal, and an artificial site sign. All extra sign memory used in an intact run
must be built after tick zero. The primary move and link variants supply
a useful structural operation, and the register supplies an order for
remembering signs. The experiment cannot establish how an untouched
historical W32 population would have evolved such an architecture.

## Replay a single history

Run from the repository root. The recorded environment was Linux x86-64,
GCC 14.2 with C++20 and Python 3.12.16 using the standard library only.
No downloads, GPU, checkpoints, installation or raw archive are needed.

```bash
D=examples/research/duet/experience/headroom
python3 -BS "$D/replay.py"
python3 -BS "$D/replay.py" --arm register
python3 -BS "$D/replay.py" --arm blank --index 22
```

Each command runs **one** population continuously from its prepared
founders through the risk increase, until extinction or 72,000 completed
ticks. No sibling challenges are made. The default chooses the first
surviving seed in that arm, or index zero if none survived. This is a
selected example. Pass `--index 0` for the first seed regardless of
outcome. The available indices are 0–47 for `blank`, `link`, `move`
and `six`, and 0–23 for `register`, `muted` and `limited`.
Pass `--out a-new-folder` to retain the two CSV files.

The recorded fingerprints cover all 28 intact window rows, including
the seed, arm, elapsed time, population, edits, decisions and final
measurements. Extinction pads the remaining windows with zero duration.
The selected move replay and all register arms also check the pre-shock
sign comparison. These hashes certify the recorded summaries. They do
not check every byte of hidden state on every tick.

## Full experiment and checks

```bash
D=examples/research/duet/experience/headroom
python3 -BS -m unittest discover -s "$D" -p 'test_*.py'
python3 -BS "$D/reproduce.py" my-headroom-run --jobs 2
python3 -BS "$D/analyze.py" my-headroom-run --check
```

The second command regenerates every history and all private challenges,
plus standalone replays of the selected examples. It requires a
new output directory and can take hours. The last command also works on
the archived output directory with Python alone. It checks identities,
order, paired comparisons, eligibility, physical counts, census limits,
matching intact replays and compiler agreement. It independently evaluates
the tagged population's decisions from the saved genomes and native
scores, checking the recorded fingerprints for each agent and intervention.

* `panel.csv` stores the four primary histories per seed. `res/` stores
  population summaries, per-origin metrics, the ten contrasts and a
  pre-challenge comparison of all ages on one population.
* `solo/` and `alternative/` repeat that population with different
  optimization and automatic-variable initialization flags. Both builds
  use GCC on the same host.
* `lineage/` repeats the selected high-response history. It stores the
  pre-shock census, inherited link tags, per-agent choice fingerprints
  and tables of age and removal effects.
* `register/panel.csv` and `register/ages.csv` store the extra control
  histories and age probes. `register/res/` holds the corresponding
  summaries, including thirteen paired tests.
* `blank/` contains the separate blank survivor replay, the pre-shock
  census and the selected animal’s transmissions, paths and interventions.
* `frozen/` stores the 48 intact move replays with the two
  mutation-off challenges and their paired outcomes.

No private intervention feeds an intact population. Count the paired
seeds as the observations, retaining the ties. Neither branches nor
private decisions add independent origins. Multiplicity adjustments
are within each predeclared family. The two panels share seeds and
earlier results motivated both designs.
