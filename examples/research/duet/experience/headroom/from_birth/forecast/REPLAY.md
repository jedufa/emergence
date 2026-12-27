# How to reproduce the lag-seven forecast

The [plan](PLAN.md) froze the two cutoffs and test family at
`7426743978d9a116802052cdada43efd4552c315`. The [launcher](panel.py)
was committed at `404b651e662d64733137dc145a4ca996562c004b`.
The [development reader](predict.py), [analysis](audit.py) and
[tests](test_forecast.py) followed at
`66b29558564e64ccb22716a094ba0930ed9f5e32` during simulation,
before inspecting challenge outcomes. The response threshold was
chosen after seeing the [previous 128 keys](../repeat/README.md).
Those keys do not contribute to any of the following tests.

## Check the records without simulation

Use Python 3.10+ and the standard library from repository root.

```bash
d=examples/research/duet/experience/headroom/from_birth/forecast
python3 -BS "$d/test_forecast.py"
python3 -BS "$d/audit.py"
```

The tests cover exact threshold boundaries, empty counts, truncated
prefixes, every combination of branch outcomes, degenerate
margins and exact tails for every possible table of
eight labeled seeds. A stream guard checks that the prediction stage
stops after the 24th developmental record.

Each of the eight numbered window tables preserves 32 keys with 40
windows per key, including records after extinction. The auditor splits
those tables back into raw case files. The controls file holds four
alternate replays, one key out of every 64. Each replay must match its
primary case exactly. The auditor rebuilds and compares all derived
CSVs byte for byte. It checks case identity, branch order and duration,
prices, counts of births and mutations, and bounds on every probe count
through the [original validators](../analyze.py). A compact check cannot
recover hidden states between observations.

## Generate the observations from zero

On little-endian Linux use g++ with C++20 and support for
`-ftrivial-auto-var-init=pattern`. The reference run used GCC 14.2.0
and Python 3.12.16 on x86-64. The [driver](../world.cpp) and its
[compilation and launch code](../run.py) are unchanged from the
[earlier paid study](../README.md). Each case starts with 256
prepared agents with empty memory. No GPU or saved population
is needed. Choose unused paths outside the source tree.

```bash
python3 -BS "$d/panel.py" fresh-forecast --jobs 7
python3 -BS "$d/predict.py" fresh-forecast flags.csv
cmp flags.csv "$d/data/predictions.csv"
python3 -BS "$d/audit.py" --raw fresh-forecast
```

Use one to seven workers. The last line compares all recreated raw
cases with the retained evidence. To generate a fresh set of tables
from those raw cases and the earlier prediction file, use

```bash
python3 -BS "$d/audit.py" new-tables --raw fresh-forecast --predictions flags.csv
diff -r "$d/data" new-tables
```

The optional key check also reads the earlier evidence ZIP directly.
The [handoff inventory](../../../HANDOFF_FILES.md) identifies
`Emergence_How_Memory_Evolved_Evidence.zip`. Give the file path to
the launcher on its own or add the same option when generating.

```bash
python3 -BS "$d/panel.py" --archive /path/to/Emergence_How_Memory_Evolved_Evidence.zip
```

The original check covered 7,712 distinct keys and identifiers, including
the earlier paid histories and concurrent food keys. All 375 historical
data CSVs matched the [published hashes](../../../OPPORTUNITY_MEASUREMENTS.json).
The count of identifiers may grow when other panels enter the repository.

## Reading the files

* `predictions.csv` hashes only the header and first 24 raw records
  of each case. Each raw case contains both development and challenge.
  The prediction code reads only the prefix. The final three mild
  windows supply `favors`, `avoids` and `probes`. Only exact integer
  counts enter the decision. A score of zero fills a missing denominator.
  The depth benchmark uses the final mild census alone.
* `origins.csv` hashes the entire raw case on the source row. The
  response counts for source cover the last 7,200 mild steps. The
  intact hard counts cover the observed challenge. The three private
  interventions have no matched sign probes. Their zero counts are
  placeholders. The other totals include every window of each phase.
  The [earlier guide](../README.md) defines the columns in detail.
* `outcomes.csv` retains living counts in the intact challenge and
  the recent, target and older replacements at ages six, seven and
  eight. A hit means a positive forecast and a success. A false alarm
  means a positive forecast and a failure. A miss is an unforecasted
  success. A correct
  negative is an unforecasted failure. Labels are separate for each
  forecast and outcome.
* `tests.csv` preserves both confusion tables, rates within positive
  and negative forecasts, raw probabilities including exact numerators
  and denominators, and adjusted decisions. Empty rate denominators
  give blank cells. `benchmark.csv` reports the two descriptive depth
  comparisons. `summary.csv` gives counts and equally weighted means
  across the full panel, including failures.
