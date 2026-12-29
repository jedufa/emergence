# Additional fields seen by isolated controls

The [supplemental inventory](control_fields.csv) records 67 previously
unlisted field keys. The controls already ran. While reviewing admission
we found that public checks accepted these keys for prospective work.
Assist and the prospective inheritance checker now read the `field`
column. We found no overlap with the 4,384 keys in the
[original](README.md) and [expansion](../expansion/README.md) plans.
No founder, world, assignment or outcome was added.

| Use | Fields | How the control selected them |
|---|---:|---|
| `sham_patch` | 64 | [Calibration](../calibrate.cpp) flips the high bit of each factual patch field for the sham trigger. Every field has [survived observations](../data/calibration/trials.csv) in a sham condition. |
| `sham_interleaved` | 1 | The same trigger in the ordinary ecology flips the high bit of fixture 3957669562. All slots share that alternative field. |
| `kernel` and `kernel_alternate` | 2 | The [physics checks](../checks.cpp) query `0xd4ca1003` and the value with its high bit flipped. |

The [development](../data/witness/development.csv) and [fresh](../data/witness/fresh.csv)
witness tables already index both sets of 64 factual maps. The first
set includes the calibration and benchmark keys. The fixture founder
comes from the historical CPU inventory. [Portability](../portability.cpp),
[predictability](../predictability.cpp) and the [held loop tests](../held_loop.cpp)
use new shuffles of existing fields. Their shuffle stream numbers do
not identify new fields.

## Export to another checkout

Use the following from the repository root with an external private
directory in `WORK`. The output combines the 4,384 assigned keys and
195 control fields. Merge it with the other track's exclusions for
`assist experiment --reserved`. The existing two assignment exports
keep their original contents and hashes. Private device history remains
outside this check.

```bash
set -euo pipefail
d=examples/research/duet/d4
python3 -BS -m unittest examples.research.duet.d4.test_control_fields
{
    python3 -BS "$d/reservations/check.py"
    python3 -BS "$d/expansion/check.py"
    tail -n +2 "$d/reservations/control_fields.csv" | cut -d, -f1
    for f in "$d"/data/witness/{development,fresh}.csv; do
        tail -n +2 "$f" | cut -d, -f4
    done
} | sort -nu > "$WORK/d4-with-controls.keys"
sha256sum "$WORK/d4-with-controls.keys"
```

The sorted 4,579-key list has SHA-256
`3ff623730b1d125e7b9b5a6e7ec7f2b616f43f5e7878c009efa17d6b1d8e9876`.
