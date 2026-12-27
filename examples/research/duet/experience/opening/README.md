# Establishment from independent random policies

These serial CPU studies ask where random founders fail and whether
their descendants can persist, grow memory and use older information.
All settings are opt-in. The original host and CUDA sources are untouched.

* [Screen](PLAN.md) and [results](RESULTS.md). Follow 256 matched origins
  for 4,800 steps, testing two allocations of unselected weights and
  three durations of relaxed mating eligibility.
* [Independent histories](LONG_PLAN.md) and [results](LONG_RESULTS.md).
  Follow 256 new origins through
  72,000 steps with and without a short change to eligibility and with
  two payment rules. [One history](SHARED.md) traces births and decisions
  in an actual surviving family.
* [Stationary eligibility](LOCAL_PLAN.md) and [results](LOCAL_RESULTS.md).
  Follow 96 further origins
  under four rules using only the number of occupied adjacent sites.
  No operator changes the mating law during a run.
* [Closing after 2,400](CLOSURE_PLAN.md) and [results](CLOSURE_RESULTS.md).
  Compare the unrestricted
  rule with a timed opening on those same 96 origins. This comparison
  was chosen after seeing some of the unrestricted histories.

The experiments supply an energy sensor, initial energy, mutation
operators, memory ceiling, prices, food ecology and a compatibility rule.
The controller does not receive a target action or credit for matching
a policy. We do not infer open-ended evolution from this setup.

## Run one shared-cost history

Use a little-endian Linux CPU, Python 3.10+ and g++ supporting C++20.
No GPU, network, archived agents or Python packages are needed.

```bash
o=examples/research/duet/experience/opening
python3 -BS "$o/replay.py" --shared
```

This compiles the simulator in a temporary directory, runs a single
uninterrupted history from its seed and checks measurements, state,
lifecycle events, founder ancestry and action witnesses. The optional
`--alternate` uses a different eligibility implementation and build.
Use `--out` with a new directory and `--tapes` to retain the two
binary outputs as well as four CSVs. The state record omits some observer
fields and cannot restart the run. No copy of an agent is loaded.

## Reproduce the full panels

Run from the repository root. Use new output directories. Two workers
are the default. Reducing the worker count affects only elapsed time.

```bash
o=examples/research/duet/experience/opening
mkdir -p data/fresh data/local
python3 -BS "$o/run.py" data/panel.csv
python3 -BS "$o/run.py" data --checks
python3 -BS "$o/analyze.py" data
python3 -BS "$o/follow.py" data/fresh/panel.csv
python3 -BS "$o/long_analysis.py" data/fresh
python3 -BS "$o/local.py" data/local
python3 -BS "$o/local.py" data/local --controls
python3 -BS "$o/local.py" data/local --analyze
python3 -BS "$o/closure.py" data
python3 -BS "$o/closure.py" data --analyze
```

The two longer analyses print the selected replay key. Selection was
fixed by the plans. To recreate the additional records in the evidence
bundle, use the commands below. The planned primary and first shared
survivor are the same case. The file copies preserve the two selection
labels without running it again.

```bash
python3 -BS "$o/replay.py" --out data/fresh/solo
python3 -BS "$o/replay.py" --alternate --out data/fresh/alternate
mkdir data/fresh/shared
cp -R data/fresh/solo data/fresh/alternate data/fresh/shared/
python3 -BS "$o/replay.py" --local --out data/local/solo
python3 -BS "$o/replay.py" --local --alternate --out data/local/alternate
```

## Audit without running the simulator

Point the commands at the exported directory, replacing `data` as
needed. The standard library suffices. They check exact arm and
boundary order, deaths and payments, eligibility, ancestry, controls,
replay fingerprints and all regenerated tables. The binary tapes are
checked while replaying. The archive stores their boundary digests.
These checks require the raw CSVs and do not infer a trajectory from
aggregate tables.

```bash
python3 -BS "$o/analyze.py" data --verify
python3 -BS "$o/long_analysis.py" data/fresh --verify
python3 -BS "$o/local.py" data/local --verify
python3 -BS "$o/closure.py" data --verify
python3 -BS -m unittest examples.research.duet.experience.opening.test_opening
```

## Reading the longer records

* A row in `panel.csv` covers one reporting interval. A seed is a unit
  of replication. A controller step uses the zero-based tick in the
  event stream. The first-birth and first-path fields use completed
  steps, with zero meaning absent. A dead world keeps its final clock,
  emits zeros for further activity and contributes failure to every
  subsequent endpoint.
* The `source` rows cover 24 mild windows. All three continuations
  begin from the same population at 57,600 or the same extinct state.
  Only `hard` is part of the continuous history. Neither `short`
  nor `third` feeds any state back. All challenge decisions face
  personal fees. History substitutions at scoring preserve the
  physical genome, working memory updates and price.
* `res/origins.csv` and `res/totals.csv` use the intact history for
  decisions, births and energy. The `short` and `third` fields in origins
  are ending population sizes in the copies. In totals they count
  surviving worlds. All exact two-sided sign tests in `res/effects.csv`
  use paired binary outcomes. Ties are retained in the report and
  dropped in the test. Each study has its own correction.
* `res/windows.csv` retains all three continuations separately. The
  `entered`, `living` and `has_*` columns count worlds. The remaining
  activity fields sum repeated observations. `power` is the sum of
  expressed widths across living agents. `deep` counts those with a
  structural path spanning three or more readings.
* `res/memory.csv` separates worlds that ever produced a structural
  path by 57,600 from those with one present then. Means of width,
  silent size controls and population fractions each weight every
  living world once. Each of two silent pairs follows the size process
  without driving the controller. Shared ancestry can affect it.
* `res/branches.csv` retains both private copies for every origin,
  including those already extinct. `changed_scores` counts decisions
  with any score changed by the restriction. `first_different_window`
  is the first reporting interval differing on recorded non-audit
  fields from the intact continuation. It is zero when none differ.
  Every boundary through which no score changed must agree. Equal
  observations alone cannot establish equal underlying state.
* Each living agent carries an observer-only set of founder IDs.
  The four `u` words give the union, with founder 1 in the low bit
  of `ua` and founder 256 in the high bit of `ud`. The four `i`
  words give the intersection. Both sets are empty after extinction.
  `height` gives the longest living generation, `via` the living
  count with an ancestor or birth involving a gathering parent.
  These measure pedigrees and do not identify transmitted loci.
* The local panel records `ready0` to `ready4` for living gathering
  agents with enough energy, by their count of occupied cardinal
  neighbors. `parent0` to `parent4` count those who actually paid for
  offspring. `potential` counts unique unordered pairs per tick with
  neighboring sites, opposite mating signs, sufficient energy and a
  rest/gather or gather/gather action pair. `admitted` applies both
  degree limits, and `mutual_gather` further requires reciprocal
  choice. Occupancy, site competition or capacity can prevent a birth.
  These are repeated opportunities within a history.
