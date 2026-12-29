# Reproduce the confidence study

Use the repository root, Bash, Python 3.12 and g++ with C++17.
The science scripts use the Python standard library. Run the
repository release checks separately with the project's CPU test
environment. The analysis below needs no authentication or network.
The committed evidence contains all population assignments, including
extinctions, and derived records for the selected lifetimes.

## Read and test

```sh
set -eu
set -o pipefail
export PYTHONDONTWRITEBYTECODE=1
base=examples/research/duet/autopilot/lifetime/d2/colonies/shifts/confidence
mod=${base//\//.}
gpu=examples.research.duet.experience.erg_memory.d2.resolve
mapfile -t tests < <(find "$base" -type f -name 'test_*.py' | sort | sed -e 's/\.py$//' -e 's#/#.#g')
python3 -BS -m unittest "${tests[@]}" "$gpu.test_report"
python3 -BS -m "$mod.richer.order"
python3 -BS -m "$mod.richer.prices" | cmp - "$base/richer/prices.json"
python3 -BS -m "$gpu.report"
python3 -BS -m "$mod.check" all
```

The check command accepts individual sections. Use `cohorts` for the
two original and two revised primary studies, including the independent
decoder. It rechecks 5,120 endpoint assignments, counting absent
draws. Use `extra` for the reliable and four-row comparisons.
Use `mechanism` for individual histories, population replays, event
swaps, interventions, pauses and transfer. Use `competitions` for
the deposited contest and family counts and `bridge` for the new
W32 export checks. Each section runs in its own subprocesses and
can take several minutes. Reports compare against committed files
by default. The optional write modes are for rebuilding evidence
in a separate worktree.

## Regenerate the evolving populations

The first two arms at gain 6 often die quickly. The slow arm and
gain-9 experiments do most of the work. Choose a worker count from
one to eight. Use a new directory for each run. Expect significant
CPU time. These experiments run an instrumented nonspatial engine.
The installed W32 templates have a different interface and physics.

```sh
work=$(mktemp -d)
jobs=4
python3 -BS -m "$mod.verify" "$work/cross" --jobs "$jobs"
for part in reliable four; do
  for cohort in first repeat; do
    flags=()
    source="$base/richer/$part"
    if [ "$cohort" = repeat ]; then
      flags+=(--repeat)
      source="$source/repeat"
    fi
    for build in primary cross; do
      target="$work/$part-$cohort-$build"
      extra=()
      if [ "$build" = cross ]; then extra+=(--cross); fi
      python3 -BS -m "$mod.richer.$part.generate" "$target" --jobs "$jobs" "${flags[@]}" "${extra[@]}"
      cat "$target"/*.txt | cmp - <(cat "$source"/ledger/*.txt)
    done
  done
done
```

The verifier regenerates both sets at both prices using the other
build and compares the entire concatenated ledgers. To regenerate
the original build, use `$mod.generate` or `$mod.richer.generate`
with a new destination and the same cohort flags, omitting
`--alternate` and `--cross`. The gain-6 `--alternate` option alone
is a short smoke test. Each committed ledger file groups 32
assignments. Generated files group eight. Concatenation in filename
order removes that packing difference. An alternate build is a
determinism check, never another statistical replicate.

## Regenerate the counterfactual populations

```sh
python3 -BS -m "$mod.richer.arena.generate" --workers 2
python3 -BS -m "$mod.richer.window.competition" --replay
python3 -BS -m "$mod.richer.window.establish" --replay
python3 -BS -m "$mod.richer.fork.generate" --workers 2
python3 -BS -m "$mod.richer.gapfork.generate" --workers 2
```

The [earlier contests](richer/arena/README.md) and [selected setting](richer/window/README.md)
use the family from 12000009. The [birth comparison](richer/fork/README.md)
uses 12000095 and preserves the actual population at acquisition.
Use [the controlled histories](richer/pauses.csv) to locate other
tables. The complete evidence for 12000095 includes both the
ancestry and the selected cell's within-life decisions.

## ERG evidence

[Historical panels](../../../../../../experience/erg_memory/d2/resolve/README.md)
and [newly available D2 panels](native/README.md) are separate
experiments. Both reports check committed projections, planned arms,
counts and recorded hashes. The original signed-in session also
verified downloaded bytes against gateway receipts. Rechecking
those private bytes needs the original exports. Re-running remote
panels requires authenticated admission and availability. Neither
is needed for the offline analysis. No credentials, private URLs
or operational job handles belong in the repository.

## Scope of repository changes

The shared ledger reader accepts an explicit gain and signed
switch accounting while retaining historical defaults. The GPU
verifier recognizes the observed deployment digest. The default first-party
source label in the manifest generator was shortened to retain
room under the existing size bound. The license references and
special cases remain in place. No simulator or gateway deployment
is required to read these findings.
