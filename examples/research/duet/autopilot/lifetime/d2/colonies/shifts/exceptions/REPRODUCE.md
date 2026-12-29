# Reproduce the experiment

Run from the checkout root with Python 3.12 or later and a C++17
compiler named g++. Use a fresh private working directory outside
the checkout. No GPU credentials are needed to inspect the public
historical measurements. All CPU experiments here are offline.

## Check the observations

The two original ledgers store eight chunks of 64 assignments.
Verify the census, both primary outcomes and the response analysis
against the full population records. A second scalar implementation
of the primary measurements returns one list per assignment. Match
the third and fourth fields to net and both in the full condition
of the corresponding assessment CSV.

```bash
set -eu
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.exceptions
d=examples/research/duet/autopilot/lifetime/d2/colonies/shifts/exceptions
w=$(mktemp -d)
for subset in first repeat
do
  dir="$d"
  opt=()
  if test "$subset" = repeat
  then dir="$d/repeat"
       opt=(--repeat)
  fi
  python3 -BS -m "$m.ledger" "$dir/ledger" "${opt[@]}" > "$w/ecology"
  cmp "$w/ecology" "$dir/population.json"
  python3 -BS -m "$m.report" "${opt[@]}" --save "$w/test.csv" > "$w/test"
  cmp "$w/test" "$dir/results.json"
  cmp "$w/test.csv" "$dir/assessment.csv"
  python3 -BS -m "$m.check" "$dir/ledger" "${opt[@]}" > "$w/replayed"
  python3 - "$w/replayed" "$w/test.csv" <<'PY'
import csv,json,sys
actual=json.load(open(sys.argv[1]))
ref=[[int(r[k]) for k in ('pool','exposed','net','both')]
     for r in csv.DictReader(open(sys.argv[2])) if r['condition']=='full']
assert len(ref)==512 and actual==ref
PY
done
python3 -BS -m "$m.preference" --save "$w/conditions.csv" > "$w/conditions"
cmp "$w/conditions" "$d/preference.json"
cmp "$w/conditions.csv" "$d/preference.csv"
python3 -BS -m "$m.resistance.classify" > "$w/classes"
cmp "$w/classes" "$d/resistance/classes.json"
python3 -BS -m "$m.natural" > "$w/natural"
cmp "$w/natural" "$d/natural.json"
python3 -BS -m "$m.life" --save "$w/life.csv" > "$w/life"
cmp "$w/life" "$d/life.json"
cmp "$w/life.csv" "$d/life.csv"
for kind in fork later
do
  opt=()
  if test "$kind" = later
  then opt=(--later)
  fi
  python3 -BS -m "$m.resistance.fork" "${opt[@]}" --save "$w/birth.csv" > "$w/birth"
  cmp "$w/birth" "$d/resistance/$kind.json"
  cmp "$w/birth.csv" "$d/resistance/$kind.csv"
done
python3 -BS -m unittest "$m.test_exceptions" examples.research.duet.experience.erg_memory.d2.withdrawal.test_report
python3 -BS -m examples.research.duet.experience.erg_memory.d2.withdrawal.report > "$w/gpu"
cmp "$w/gpu" examples/research/duet/experience/erg_memory/d2/withdrawal/results.json
```

## Regenerate the evolutionary runs

Use the same shell and variables. The first pair of commands uses
the original build per set. Records are concatenated by numerical
identifier without changing a byte. The final command compiles the
opposite implementation of food timing, payment and state update for
each set and compares all recorded checkpoints with the checked-in
records. It shares the core simulator and is a consistency check,
not independent scientific replication.

```bash
python3 -BS -m "$m.generate" "$w/first" --jobs 4
python3 -BS -m "$m.generate" "$w/second" --repeat --jobs 4
cat "$w/first/"*.txt | cmp - <(cat "$d/ledger/"*.txt)
cat "$w/second/"*.txt | cmp - <(cat "$d/repeat/ledger/"*.txt)
python3 -BS -m "$m.verify" "$w/cross" --jobs 4
```

## Reading the evidence

In the two assessment files one row is one assigned population,
branch and feedback condition. Net is the sum over 64 scheduled
lives. Both is the number of matched cases solved out of 64.
The preference file records only regular and shuffled matched cases.
Gathered requires surviving the shared penalty. The assessment
counter eat includes lethal gathers. Resistance files distinguish
the first and later eligible opportunities. The binary fields in
the fork files indicate rule change, misleading payment and whether
the prior was correct. Tick numbers in the natural record count from
the start of the post-duplication continuation. At a blank the sign
may change even though the displayed payment sign is unused. The
CSV after field gives the transition before any removal.
