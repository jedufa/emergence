# How many directional comparisons did silent inputs hide?

[Population counts](populations.csv) · [Totals and transitions](summary.json) · [Source checks](receipt.json)

The [selected pressure case](../exceptional/README.md) suggested that
extra inputs from unreachable rows can conceal a two-reading energy
comparison. This exploratory recount covers every original expansion
world. It includes the selected founder under its original histories.
The [original predictions](../../expansion/GENERALIZE.md), tests and
results remain unchanged.

| Worlds | Static at entry | Rotating at entry | Static at end | Rotating at end |
| --- | ---: | ---: | ---: | ---: |
| Assigned | 2,048 | 2,048 | 2,048 | 2,048 |
| Occupied | 730 | 331 | 730 | 4 |
| Original narrow | 65 | 33 | 2 | 4 |
| Original wide | 117 | 43 | 2 | 4 |
| Masked | 31 | 14 | 3 | 0 |
| Union | 139 | 50 | 4 | 4 |
| Added beyond wide | 22 | 7 | 2 | 0 |

At challenge entry the union covered 139 of 730 static entrants and 50
of 331 rotating entrants. Of 178 paired entrants the union occurred on
both sides in four, only static in 25, only rotating in 20 and neither
in 129. Static and rotating arms differ in geometry as well as timing.

The 31 and 14 masked-positive entry populations held 99 and 56 masked
carriers respectively. Nine static and seven rotating populations also
held original wide carriers. No individual passed both tests. Two of
the 14 rotating populations with masked carriers survived. Across the
four surviving rotating worlds every one of the 1,591 terminal organisms
passed the original narrow test. None passed the masked test. These
snapshots cannot determine whether a comparison affected choices,
reproduction, survival or learning.

Across 8,192 boundaries the audit classified 841,091 of 1,392,623 private
rows as unreachable. All 6,537,576 current and saved values checked for
those rows were zero. No union target required clipping in its comparison
at either boundary.

## Why the extra links can be ignored

In these private circuits, every row starts at zero, no bias enters the
state update, and only earlier rows and the row itself can feed it. Mark a
row reachable if it senses energy or receives an edge from a reachable
earlier row. Otherwise the value remains zero by induction, even with a
self-link. A reachable row that happens to be zero stays in the graph.

The [frozen wide screen](../../expansion/GENERALIZE.md) looks for a source
that directly records signed energy and a later target with opposite
signed feedback from that source alone. Neither may have a self-link.
Require a directional gather-minus-rest weight. The narrow screen uses
the first two rows. Ignore only inputs from unreachable rows, then repeat
the wide test, allowing these inputs on the source or the target. An
additional target is **masked**. The union includes original and masked
targets. Shared carrier worlds can contain different kinds of individuals.

For every block the [reader](../../expansion/reachable.py) verified
assignments and ledger identities and hashed every frame and its prior
history. It joined the living roster to that history, replayed up to seven
saved updates, checked unreachable values in current and stored states
and reconstructed each union target from the latest balance minus the
clipped preceding balance, signed by the target input and clipped again
to ±1,023. Missing readings count as zero. Original carrier counts,
including each target row, had to match the ledger exactly.

Each line of [populations.csv](populations.csv) is one world at one
boundary. Within a block, consecutive even and odd world numbers pair the
static and rotating arms. `entry` follows development and `normal` ends
the challenge. Empty populations remain in the file. `rows`,
`unreachable` and `masked_rows` count private rows. `zero_checks` includes
historical states. `both` counts individuals with both kinds of target,
and `clipped` counts union carriers requiring clipping in the current
comparison.

## Replay

From the repository root, verify the summaries against the public block
tables and run the synthetic and evidence checks.

```sh
python3 -BS -m examples.research.duet.d4.expansion.reachable verify examples/research/duet/d4/data/reachable
python3 -BS -m unittest examples.research.duet.d4.test_reachable
```

The following Bash commands regenerate the private frames and census.
Replaying all 4,096 worlds requires substantial CPU time and storage.
To reuse complete runs, skip the run, audit and ledger commands when
their respective outputs exist. The reader accepts either the intact
study under `blocks/bNN` or `blocks/bNN.tar.zst` with that directory
as its root. Only the latter needs the zstd executable. The pooled
evidence contains population counts and checksums only.

```bash
set -e
w=$(mktemp -d)
p=examples.research.duet.d4.expansion
d=examples/research/duet/d4/data/reachable
mkdir "$w/blocks" "$w/ledgers"
for b in b{01..16}; do
    python3 -BS -m tools.eiel assist d4 run "$b" "$w/blocks/$b" --jobs 1
    python3 -BS -m tools.eiel assist d4 audit "$w/blocks/$b"
    python3 -BS -m "$p.ledger" "$b" "$w/blocks/$b" "$w/ledgers/$b"
    python3 -BS -m "$p.reachable" "$b" "$w" "$w/reachable"
done
python3 -BS -m "$p.reachable" pool "$w" "$w/reachable"
for f in populations.csv summary.json receipt.json; do
    cmp "$d/$f" "$w/reachable/aggregate/$f"
done
```
