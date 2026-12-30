# Reproduce the Retrospect studies

The [research findings](FINDINGS.md) use a fixed CPU study with 13 sealed
records. One command rebuilds them from this checkout. No historical run
folders, credentials, GPU, Internet access or downloaded results are needed.
Use Python 3.10 or later, a C++17 compiler named `c++`, and `g++` with C++20.
Leave room for temporary compilers and census checkpoints outside the
repository. Set `TMPDIR` to an external filesystem with free space if needed.
The long steps run locally. Start with one [worked case](README.md#start-with-one-decision)
if you only want a decision trace.

## Full study

From the repository root, choose a new external directory. The reader writes
one JSON file after each completed study. This example uses four workers.
The historical timing panels limit themselves to two.

```sh
work=$(mktemp -d)
python3 -BS -m tools.eiel assist investigate retrospect batch "$work" --jobs 4 > "$work/summary.json"
```

A successful run ends with the original 13 receipt digests and a compact
summary. The same readers are available under
`python3 -BS -m examples.research.duet.eimf retrospect`.
The [study index](receipts.sha256) lists the SHA-256 **inside each envelope**
and its filename stem. The hash covers the canonical EIMF record excluding
the digest itself. A checksum of the entire JSON file is different.

- `w32` reconstructs the complete catalog. `minimum` replays the
  remaining proof obligations from that catalog.
- `census` discovers and ranks four-row rules across both panels.
  `expression` repeats classification by direct parent comparison.
- `reentry` follows a displaced rule that returned. `lost` reconstructs
  the first-ranked recurrent lost rule. `opportunities` checks the
  eight-row gains against actual lives and the legal food generator.
- `primary` and `repeat` reproduce the historical timing comparisons.
  `transplant` places both versions of a recurring tracker in both
  backgrounds. `displacement` enumerates all destinations for a later birth.
- `vanished` gives the lost rule fresh opportunities and checks legal
  mutations. `fresh` generates 1,024 new donor and recipient pairs and
  compares family presence up to 4,096 ticks.

The [reader](batch.py) cross-checks the W32 catalog, origin-by-origin
parent counts, both arrivals in 6000154, the selected lost formula,
the timing populations and the new eligibility count. It rejects a
different sealed record, including one resealed after editing. Filenames
and workloads come from the reader. A saved record supplies no commands.

## Resume, check, or independently replay

Set `work` to the directory containing the JSON receipts. After an interruption,
the redirected summary can be empty or incomplete. Resume into a fresh summary
and verify that file after the command succeeds. A normal completed run can
use `summary.json` directly and skip the resume step. Fully checked completed
records are reused during resume. An interrupted step starts again. For per-origin restart of just the large
four-row census, see [individual checkpoints](d2/CENSUS.md).

```sh
python3 -BS -m examples.research.duet.eimf retrospect batch "$work" --jobs 4 --resume > "$work/resumed.json"
python3 -BS -m examples.research.duet.eimf retrospect batch "$work" --check
python3 -BS -m examples.research.duet.eimf retrospect --verify "$work/resumed.json" batch "$work" --jobs 4
```

The check command validates the records without starting any simulator. The
last command recomputes every study, even when completed records exist. A
failed check leaves the original files untouched. Use a fresh directory
to investigate a disagreement. Keep the revision and the relevant receipt.
The study covers these exact assignments and controller laws. New studies
should use their own versioned index after actual use and independent review.

## Ask one question

With the directory from above these optional commands search and explain
specific cases. The payment example follows up the minimum proof. The
[lineage comparison](timing/LINEAGE.md) repeats the eligible introductions
while withholding mutations in that family. Each has a separate receipt
outside the 13-record index.

```sh
python3 -BS -m examples.research.duet.eimf retrospect find "$work/w32.json" --case 1782943142 168477
python3 -BS -m examples.research.duet.eimf retrospect payment "$work/w32.json"
python3 -BS -m examples.research.duet.eimf retrospect lineage "$work/fresh.json" --jobs 2 --details
python3 -BS -m examples.research.duet.eimf retrospect d2 discover --pool 6000154 --rule tracker:3
python3 -BS -m examples.research.duet.eimf retrospect opportunities --pool 9300204 --events
```
