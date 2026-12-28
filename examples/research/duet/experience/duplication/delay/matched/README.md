# Does a delay help when harvest is observable?

**With a signed harvest reading, 22 of 96 starting populations survived
with usable delays, compared with eight under paid sham and seven under
ordinary inheritance.** The same 96 starting keys produced no survivors
in any of the three energy-only conditions. Both registered interaction
tests passed. The advantage was specific to this comparison in the
three-phase W32 habitat.

[Registration before outcomes](https://github.com/jedufa/emergence/commit/9fc73029457d1da38eb3653e429ab6e9b634425b) ·
[Protocol](PROTOCOL.md) · [Paired results](data/pairs.csv) ·
[Complete summary](data/summary.json)

## What was compared

Earlier panels used [different sets of founders](../README.md). Here
each founder key appears in all six configurations. Every configuration
has the same energy input. The signed-harvest condition also supplies the
agent's own signed harvest amount after each tick, without a sensor fee.

An input can acquire up to two extra ticks of storage at birth. Paid sham
inherits, updates and pays for the same kinds of queues as usable delay,
but always reads the current source. Ordinary inheritance has no timing
edits or extra slots. Realized bills can diverge. The sensor also changes
which input sites can mutate. The intervention therefore compares whole
configurations. It cannot separate extra information from ease of use or
evolutionary access to it.

## Every assignment counted

Each column counts starting populations out of 96. Entry is survival to
the challenge at tick 57,600. Intact survival means at least one living
agent at tick 72,000 on the original field.

| Input | Timing | Entered | Survived intact | Survived on both fields |
|---|---|---:|---:|---:|
| Energy | Ordinary | 25 | 0 | 0 |
| Energy | Paid sham | 26 | 0 | 0 |
| Energy | Usable delay | 26 | 0 | 0 |
| Energy and signed harvest | Ordinary | 25 | 7 | 7 |
| Energy and signed harvest | Paid sham | 26 | 8 | 8 |
| Energy and signed harvest | Usable delay | 27 | 22 | 21 |

Across 576 assigned histories, 421 died before the challenge. They
remained in the denominator. The 155 entrants and their five continuations
share the same 96 founder blocks. Counting each development once plus
each continuation gives 11,626,364 executed world ticks and 5,261,291,668
agent decisions. These workloads exclude controls and alternate builds.

## Comparing the advantage within each founder

For each control we first subtracted its intact survival indicator from
the delay indicator. For the interaction we subtracted that difference
under energy alone from the difference with signed harvest. A positive
interaction favors a larger delay advantage when harvest is observable.

| Comparison | Control | Positive | Negative | Tied | Difference in percentage points | Adjusted p |
|---|---|---:|---:|---:|---:|---:|
| Energy | Ordinary | 0 | 0 | 96 | 0 | 1 |
| Energy | Paid sham | 0 | 0 | 96 | 0 | 1 |
| With harvest | Ordinary | 18 | 3 | 75 | +15.625 | 0.00894 |
| With harvest | Paid sham | 16 | 2 | 78 | +14.583 | 0.00787 |
| Interaction | Ordinary | 18 | 3 | 75 | +15.625 | 0.00894 |
| Interaction | Paid sham | 16 | 2 | 78 | +14.583 | 0.00787 |

All six tests use exact paired signs and one Bonferroni correction.
Interactions could range from −2 to +2. Here the energy contrasts were
zero for every founder, so each interaction repeated the corresponding
harvest contrast exactly. These comparisons share evidence. The absence
of energy-only successes in this sample cannot
establish equivalence or a universal need for the harvest channel.
A previous energy-only [pilot history](../VOTES.md) did survive.

## When removing timing still allowed survival

On a second habitat field, 21 of the 22 surviving delay populations
survived again with harvest available. When scoring instead used current
sources while queues and charges stayed in place, **16 of these 21 died
on both fields**. Five survived on both flattened fields. The five keys
are 1687442348, 1687619363, 1687701970, 1687843582 and 1687867184.
A sixth key, 1687572159, survived intact and flattened on the original
field but died in both versions on the alternate field.

Replacing just the third-most-recent harvest with the latest at scoring
on the original field left zero survivors across all three harvest arms.
That includes all five timing exceptions. An older observation can matter
even when this particular storage mechanism is dispensable at scoring.
The branches change later population dynamics, so they cannot identify
a unique computation. Repeated fields are dependent checks.

A useful next experiment would trace whether ordinary chains of rows or
redundant input paths carry the older reading in those five cases, with
the earlier exception 1647796272 as a separate reference. Keep the failed
energy history 1667406903 separate as well. This pilot changes no engine
or production setting.

## Integrity checks

The offline audit also tests a model invariant added during execution.
All timing values begin at zero. Before the first timing edit, copying
can only propagate zero and the counter-addressed proposal draw does not
advance another random stream. Thus if either sham or delay recorded no
timing edits, those histories should be identical except for their arm
labels. Ordinary should also match except for the three timing-attempt
counters. This held for all 134 eligible triads out of 192 and for all
198 eligible historical triads. This is a diagnostic outside the six
registered tests.

The alternate build reproduced all eight registered rows, the first
six-history block and the first delay entrant for each sensor. Every
counter and stored hash agreed. The direct contrasts and early losses
also agreed with an independent reduction using `assist analyze` on
the registered plan. Only the six-test adjustment above governs the
scientific findings.

## Reproduce the checks

Use a Linux checkout at the result revision. Recorded with Python 3.12.16
and GCC 14.2.0 on x86-64. Start with the short verified report. The
following block requires no simulation or compiler.

```sh
set -eu
python3 -BS -m tools.eiel assist investigate delay
D=examples/research/duet/experience/duplication/delay/matched
python3 -BS "$D/audit.py"
python3 -BS "$D/test_matched.py" -v
```

The audit reconstructs both source transformations, checks earlier control
rows, verifies the full assignment and alternate subset, applies the
[existing row checks](../analyze.py), then recomputes all matched outcomes
and compares the retained summaries byte for byte. The tests independently
calculate the interaction by reversing the order of subtraction. They
calculate the two-sided tail by expanding an exact fair-coin distribution
and check that missing, reordered or altered evidence is rejected.

For a real simulation replay, keep all writes private. Use a fresh directory
outside the checkout. The runner holds a writer lock. After interruption,
reuse that directory and the same command to validate the input identity
and the checksummed individual receipts before filling any gaps.

```sh
work=$(mktemp -d)
python3 -BS "$D/study.py" "$work" --jobs 4
python3 -BS "$D/audit.py" "$work" --record
for file in identity.json main.csv alt.csv pairs.csv summary.json; do
    cmp "$D/data/$file" "$work/$file"
done
```

[Main](data/main.csv) and [alternate](data/alt.csv) rows follow the
[original dictionary](../REPLAY.md#reading-the-evidence). The simulation
ran with assertions enabled. Both builds passed synthetic checks and
matched all counters and digests for the two historical control worlds.
[Input identity](data/identity.json) binds the matched registration,
runner, transformed native source receipts and historical controls.
The alternate build changes optimization, initialization of automatic
variables and the equivalent opening hook. It cannot detect errors shared
by both builds. A digest verifies a stored commitment. Only simulation
can regenerate the world.

### Optional full alternate replay

After the registered audits, run the separate [engineering replay](crosscheck.py)
from this matched directory with a fresh private destination.

```sh
python3 -BS crosscheck.py /absolute/private/new-root --jobs 4
```

This checks all 576 histories under the alternate build. It adds no
founders, hypotheses or tests to the registered panel.

### Reservation provenance

The [protocol](PROTOCOL.md) gives the checksums. To recreate the preflight
use the original clean source at `5c9f2b0cd04609d8a1383fa90b51905b2b77f98b`
and a copy of [spec.json](spec.json) outside it. Run the commands below
from that baseline root with `SPEC` set to the copied file. The published
histories now occupy the identifiers. Reuse them only for replay.

```sh
work=$(mktemp -d)
PYTHONPATH="examples/research/duet/experience/cuda" python3 -BS - "$work/gpu.txt" <<'PY'
from pathlib import Path
import sys
from five_hour_plan import audited_keys
keys = set().union(*audited_keys("duet-copied-signs-20261228").values())
Path(sys.argv[1]).write_text("".join(f"{k}\n" for k in sorted(keys)))
PY
python3 -BS -m tools.eiel assist experiment "$SPEC" --registry "$work/plans" --reserved "$work/gpu.txt"
python3 -BS -m tools.eiel assist experiment "$SPEC" --registry "$work/plans" --reserved "$work/gpu.txt" --verify
sha256sum "$work/gpu.txt" "$work/plans/matched_delay/"*
```
