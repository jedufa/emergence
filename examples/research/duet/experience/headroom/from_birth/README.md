# Paying for added memory from the first decision

See [the findings](RESULTS.md), including two lag-seven histories that
survived with the charge and one positive-response failure.

The [primary protocol](PLAN.md) fixes the new paired keys, prices and
eight tests. The [trajectory extension](TRAJECTORY.md) adds descriptive
censuses. Both use the same prepared foragers, two empty memory strands
per agent, visible clock and supplied site signs as the
[earlier experiment](../PLAN.md). These are separate from the
random-policy energy histories.

Each lag has 24 initial keys, five growth and price histories per
key and three additional private high-risk challenges per fully paid
move history. Lag five reuses the same keys as lag seven. The five
arms and the challenge forks share initial conditions. Only paired
initial keys enter the tests.

* Blank, link, move and six use the [same growth code](../operator.hpp)
  as before. Six moves the output but stops growth at six positions.
  The other three can grow to twelve. All four use the personal lottery
  from the first tick. An empty circuit incurs no fee.
* Late uses move at cap twelve with free development. It begins paying
  the same fee as the other arms at tick 57,600.
* Recent, target and older are alternative scoring conditions for fully
  paid move, at lags one earlier than, equal to, and one later than the
  predictive age. The same keyed substitute sign may equal the original.
  Each keeps genuine observations in working memory. The hard row is
  the uninterrupted intact history.

## Provenance

The [protocol commit](https://github.com/jedufa/emergence/commit/7c4566497383b68244ad6d6bb8017140aa116f23)
precedes the outcome analysis. The
[driver snapshot](https://github.com/jedufa/emergence/commit/c5eba308ea39e5c8f0b97d891ea907fb0450b174)
binds the simulation and launcher used in both panels. The
[time-course plan](https://github.com/jedufa/emergence/commit/b5e574e4ebb861920d9779a74dc49ef68abd3c21)
was added during execution, before inspecting survival or behavior.
Every one of the 15 project dependencies listed by GCC's -MM flag for
the driver matched the source of the earlier evidence archive at
`173a1b85ea3a8fb07aa982a2d1aec265e712efcb`. The two new inputs were
checked by SHA-256.

```text
ac1c2d24cda327cc5b285bf2c2b0641cadb949e34995b9196adf8866fae13ab9  world.cpp
8d278cada46c479c6e596a12fcdb404cb1579bbd0b0f728a0259afa9c158faf7  run.py
```

## Reproduction

Run from the repository root with C++20 and standard-library Python.
The reference host used Linux x86-64, GCC 14.2.0 and Python 3.12.16.
The driver uses W32's serial host code. No GPU or installed package
is required. Each raw output directory must be new.

```bash
D=examples/research/duet/experience/headroom/from_birth
python3 -BS "$D/test_from_birth.py"
python3 -BS "$D/check_examples.py"
python3 -BS "$D/analyze.py" "$D/seven" --check
python3 -BS "$D/analyze.py" "$D/five" --lag 5 --check
python3 -BS "$D/replay.py" --index 0 --arm move --alternative
python3 -BS "$D/replay.py" --index 0 --arm move --lag 5 --alternative
```

The first command exercises synthetic cases. The second matches the
six selected lag-seven case files to their receipts. The next two check
the compact observations, recompute summaries and repeat every
predeclared lag-seven test. The replay commands run from the founders
and check an entire case against its stored SHA-256, including private
challenges for move. The alternate build uses GCC at -O2 with
automatic variable pattern initialization. Omit `--alternative`
for the panel flags. The check covers the window measurements,
without certifying hidden-state equality on every tick.

```bash
python3 -BS "$D/run.py" raw-seven --jobs 3
python3 -BS "$D/trajectory.py" "$D/seven" --raw raw-seven --check
python3 -BS "$D/run.py" raw-five --jobs 3 --lag 5
python3 -BS "$D/trajectory.py" "$D/five" --raw raw-five --lag 5 --check
```

These commands check the raw windows, their hashes, the compact
records, the summaries and the 24 mild censuses. To independently
create new result directories, run `analyze.py` with a new destination
and `--raw`, followed by `trajectory.py` with the same destination and
raw data. Omit `--check` for both. Supply `--lag 5` for both commands
when using the shorter delay.

To check the historical bridge, set `DATA` to the earlier evidence
archive's extracted `data` directory and run the following command.

```bash
python3 -BS "$D/replay.py" --archived "$DATA"
```

It verifies all 16 historical main panel hashes against
[the receipt](../../OPPORTUNITY_MEASUREMENTS.json), checks for seed
overlap, and repeats seed 4140000019 under late pricing. It matches
the historical 24 free windows and four intact paid windows, aligning
the arm and phase names and comparing every common column. The old
extra payment-audit columns and the other historical challenges are
outside this comparison.

## Reading the evidence

Each `origins.csv` retains source and challenge observations grouped
by key. The digest on the source row covers the entire original raw
case CSV, header included. Each has 28 rows, or 40 with the three
move interventions. The `ticks` column gives elapsed ticks in that
phase. An extinct population stays at zero, even if it dies on the
last tick. A branch from a failed establishment has zero duration.
The `actual` column counts one-unit payments and `exposure` sums widths
over decisions subject to payment. The C++ observer checks every
actual debit against the independent recomputation of the bill. For
intact windows, the existing [play routine](../../growth/field.hpp)
also checks sampled actions against their pre-payment winners.

The census measurements at each phase end are the living count,
sum of expressed widths, number wide enough, number of sufficient
structural depth, maximum width and maximum depth. A source row's
`probes`, `different`, `favors` and `avoids` refer only to the last
7,200 mild ticks. An intact hard row covers all observed challenge
ticks. No behavioral probes were collected in the private scoring
conditions. Their zero counts are placeholders. All other sums span
the full phase, including `checks`. The latter counts sampled intact
decisions before excluding short histories.

In `summary.csv`, means weight each initial key equally. Counts sum
across keys. A signed response is positive-only gathers minus
negative-only gathers divided by eligible probes in the corresponding
history. A choice can change between two actions other than gathering,
so the two directional counts need not sum to all differences.
`trajectory.csv` uses each individual 2,400-tick mild window. The
`contrasts.csv` for lag seven reports exact two-sided paired sign
tests with ties omitted and a factor of eight for multiplicity.
