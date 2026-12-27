# Irregular timing without a visible tick clock

These opt-in W32 CPU experiments start with 256 **prepared foragers**
and zero additional memory loci. They can add blank units, mutate them
and delete them. At most six units can be present per copy. The working
state is private to the agent. Only the inherited circuit carries between
generations. The sole extra input is ending energy.

## First test

The [protocol](PLAN.md) was fixed at b080c9f. In this environment a site
usually retains its spoilage threshold from two ticks ago. Occasionally
it takes the previous tick's value or draws a fresh one. Durations vary randomly.
The two histories at each site can affect each other. In the masked arm
the policy cannot read the parity of the absolute tick. It still has
identity parity, a coarse age, native cues and any rhythms it can generate.

All 32 matched origins established in both arms. Every one produced some
three-deep path. At the end of mild exposure, the mean share of agents
with a path that deep was only 27.9% in masked and 22.1% with the clock.
The mean expressed widths were 3.09 and 2.71. The environment became
harsher at tick 57,600, with 14,400 further ticks to survive.

| Native input | Intact | Two balances repeated | Two balances from zero | Replace third | Replace fourth |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tick parity masked | 3/32 | 0/32 | 0/32 | 0/32 | 4/32 |
| Tick parity available | 2/32 | 0/32 | Unmeasured | Unmeasured | Unmeasured |

**None of the seven planned comparisons passed.** One individual origin
survived only with the clock, two only with masking and one in both.
An invisible absolute clock is compatible with success here. This sample
cannot rule out a large difference between clock conditions, establish an
overall benefit to three-reading memory under this particular hazard, or
explain the difference from earlier alternating schedules.

The signed response over the last three mild windows averaged +8.84%
without parity and +5.34% with it. All origins contributed. In the masked
arm 19 origins scored positive, 10 negative and three tied. The adjusted
two-sided sign p was 0.952. Of 1,042,803 eligible probes, gathering only
after a gain occurred in 100,983 and only after a loss in 4,079. Probe
counts are uneven across worlds. They cannot substitute for separate
evolutionary origins.

### A selected, uninterrupted example

Seed 3810000011, the first scheduled seed, was selected after inspecting
the panel. Its first blank addition appeared at tick 19, its first
structural route to an action at 874, and its first route spanning at
least three readings at 8,852. These dates bound what was possible.
First behavioral use could come later. By the end all 393 survivors
carried a path at least three readings deep. In the last window the
controller gathered only after a gain in 10,265 matched cases and only
after a loss in 52 of 13,773 eligible comparisons.

Starting the challenge with the same population, restricting scoring
to two readings with repeated padding gave extinction at 58,331.
Starting reconstruction at zero instead gave extinction at 58,268.
Replacing only the third balance with the second gave extinction at
58,386. Replacing the fourth with the third left 363 alive. The same
rules allowed ongoing mutation and changes in population after
each intervention. These are five possible histories of one source.

### Motivation for a new endpoint

After the first test, we examined how long each challenge population
lasted. Among masked origins an intact population lasted longer than
its third-substitution copy in 25 cases and less long in five, with two
ties. The mean paired gain was 1,571 ticks and the median was 84.
The three intact survivors had mild response scores of 44.5%, 55.9%
and 66.1%. We selected a 25% flag and a 240-tick effect margin for a
[new panel](DURATION.md) before opening those fresh seeds. This does
not change the first decision.

## Follow-up

The [cross-over and standardized decisions](CROSSOVER_RESULTS.md) found
a reversal in which order of gains and losses favored gathering across
the two exposures. The reciprocal survival test was inconclusive.
A [chromosome transfer](TRANSFER_RESULTS.md) reversed the behavioral
preference in both directions in the single selected pair. The
[equal-width test](PARTS_RESULTS.md) found that swapping only the internal
processing or the output weights did not consistently transfer both signs.

In [40 fresh origins](DURATION_RESULTS.md), a precommitted 25% response
flag captured all four survivors along with two failures. The same test
failed to establish a typical duration gain from access to the extra
history.

## Reproduction

Use Python 3.10+ and a C++20 g++ on little-endian Linux. Only the tests
also need pytest. Run these commands from the repository root with fresh
output paths. The selected replay checks all 28 measurements. The optional
verification build changes feature 14 directly to zero in temporary
source and leaves the native expressed coefficients in place.

```bash
a=examples/research/duet/experience/aperiodic
python3 "$a/replay.py" --verify --out selected.csv
python3 "$a/study.py" panel.csv --jobs 2 > effects.csv
python3 "$a/study.py" panel.csv --check > checked.csv
python3 "$a/cross.py" cross.csv --against panel.csv --jobs 2 > cross-effects.csv
python3 "$a/cross.py" cross.csv --against panel.csv --check > cross-checked.csv
python3 "$a/garden.py" cross-garden.csv --against cross.csv > garden-effects.csv
python3 "$a/describe.py" panel.csv --cross cross.csv --garden cross-garden.csv > descriptive.json
python3 "$a/duration.py" duration.csv --jobs 2 > duration.json
python3 "$a/duration.py" duration.csv --check > rechecked.json
python3 "$a/audit.py" > calendar.csv
python3 -m pytest -q "$a/test_aperiodic.py"
```

The [cross-over](CROSSOVER.md) writes a second CSV with the output
stem plus `-garden.csv` for the [standardized decisions](GARDEN.md).
These analyses reuse the first 32 origins. For one unbranched
trajectory pass `--one 0 --initial two --future two` to cross.py with
a fresh output path and no reference panel. The duration series also
supports `--one INDEX`. Independent paths do not need panel data.
