# Audit the stationary two-neighbor comparison

The [protocol](PLAN.md) fixes the 256 paired founder keys and all
comparisons. The [driver](run.py) builds a temporary copy of the
earlier [local study](../../local.py) with one extra private scoring
control. All agents keep factual balances, digital hereditary strands,
mutation and debit rules in every branch. The fourth-reading control
uses the same reconstruction code as the third-reading control,
with the changed age and source age increased by one. The branch
called fourth in all stored records is mapped temporarily to the
older validator's generic blind label for checks on private branches.

Use Python 3.10+ and a C++20 g++ on little-endian Linux. The stored
data audit and tests use the Python standard library alone. From the
repository root run

```bash
g=examples/research/duet/experience/opening/gradual/fresh
python3 -BS "$g/verify.py"
python3 -BS -m unittest examples.research.duet.experience.opening.gradual.fresh.test_fresh
```

[Verification](verify.py) reconstructs all 20,480 scheduled reporting
rows. The numbered entered tables store each window that began with a
live population. Rows after extinction keep their last clock and
cumulative measurements. Activity remains zero. Each history has 24
development windows followed by four windows apiece for short, third,
fourth and hard. Only hard continues the intact history. Short keeps
the latest two readings and fills earlier dates with the second.
Third replaces age three with age two. Fourth replaces age four with
age three. The native controller, food process and pricing continue
unchanged. Depending on the inherited wiring a restriction may have
no effect at all.

* Origins keeps one row per policy-history pair, including all
  extinctions. PL pays personally throughout. SL redistributes the
  assessed bill until 57,600, then becomes personal. All have K=2.
  The underlying fee labels in the raw rows are own128 and pool128.
* In origins, at2400, at4800, entered and end count agents alive
  at 2,400, 4,800, 57,600 and 72,000. In totals these columns count
  worlds. Deep counts agents with a structural path spanning at least
  three readings at 57,600, or worlds containing any such agent in
  totals. A path can be present without changing an action.
* Established requires both survival to 4,800 and at least one birth
  between resting parents in steps 2,401–4,800. Both laws still allow
  gathering parents when local conditions permit. Resting, mixed
  and gathering count births with zero, one or two gathering parents.
  Deaths equal 256 founders plus births minus the living endpoint.
* Each private branch records the number of decisions where any score
  differed from its factual-history evaluation on that branch. The
  first different window uses the earlier study's non-audit fields.
  A difference before any altered score fails verification. Equality
  of reporting rows does not rule out a state difference between them.
* Every paired test uses 256 binary comparisons. Ties count in the
  report and are dropped from the two-sided exact sign calculation.
  Adjusted p is nine times the unadjusted probability, capped at one.

To regenerate all simulation data, use a new directory. The control
run reuses its main panel solely to determine the predeclared replay
keys. It regenerates each of them from tick zero with independent
mate-choice and occupancy code at a different optimization level.

```bash
python3 -BS "$g/run.py" fresh-pairs --jobs 3
python3 -BS "$g/run.py" fresh-pairs --controls --jobs 3
python3 -BS "$g/verify.py" --raw fresh-pairs
```

The optional [age check](check_ages.cpp) exercises the engine's
reconstruction on two synthetic circuits. One has six separately
visible delays with clipping and a ring-buffer wrap. The other
computes the fourth balance minus the third on positive inputs.
Such fixtures are absent from all simulated populations.

```bash
g++ -std=c++20 -O2 -fno-strict-aliasing -DDUET_UNITS=2 "$g/check_ages.cpp" -o fresh-pairs/check-ages
fresh-pairs/check-ages
```

With the earlier evidence archive extracted, an optional [origin
audit](origins.py) compares keys after verifying the archived panel
hashes. Supply the directory containing the earlier 16 panels.

```bash
python3 -BS "$g/origins.py" /path/to/extracted/data
```
