# Historical investigation in EIMF

**Was the behaviour ever present, did any organism use it, and did it survive?**
Start with a decision, a proposed rule, or a historical population. Include extinct
lines and births displaced before their first turn. This is a read-only CPU
investigation of earlier worlds. It does not award fitness, retrain a controller
or grant permission to run a campaign.

[Research record](RESEARCH.md) · [Architecture](ARCHITECTURE.md) ·
[Interactive examples](Lost_Lineages.html) · [EIMF](../README.md) ·
[Roadmap](../../../../../ROADMAP.md#start-here)

## Completed studies

Start with the [plain-language findings](FINDINGS.md). The [batch command](BATCH.md)
rebuilds 13 sealed records or checks a saved collection offline. This includes
new populations and intentionally modified copies in addition to the untouched
historical replays.

- [Minimum W32 formulas](w32/MINIMUM.md) settle the last 29 cases in the
  specified coordinate family. The original catalog keeps its earlier bounds.
- [Complete four-row census](d2/CENSUS.md) includes all 1,536 selected
  populations. [First choices](d2/EXPRESSION.md) separate changes that the
  world can never expose from changes that organisms actually used.
- [Eight-row opportunities](eight/OPPORTUNITIES.md) cover 512 paired origins
  and all 1,723 first entrants into the 68 reference languages.
- [Timing and placement](timing/README.md) include all legal destinations
  for four later births that erased a first tracker. [Fresh introductions](timing/FRESH.md)
  test the advantage over longer horizons. [Lost rules](timing/VANISHED.md)
  test a behavior selected by rank from the historical scan.

## Start with one decision

Run from the repository root with Python 3.10 or later. These two examples
need no compiler. The first explains the original Investigator sample.
The second compares a historical parent with its displaced child.

```sh
python3 -BS -m examples.research.duet.eimf retrospect explain
python3 -BS -m tools.eiel assist investigate retrospect d2 compare 801273384651227916 810280583905968908
```

The [W32 explanation](EXPLAIN.md) finds a case in which two apparently
identical controllers can diverge after eight more readings and a second case
in which the ordinary scores preclude an action change. The parent comparison
finds a shortest separating sequence. The actual newborn never made a choice.

## Reconstruct history

These local commands compile the pinned observers into temporary storage.
D2 uses a C++17 compiler named `c++`. W32 uses `g++` with C++20.
Redirect records to a private working directory outside the checkout.
The example uses a new disposable directory.

```sh
work=$(mktemp -d)
retrospect() { python3 -BS -m examples.research.duet.eimf retrospect "$@"; }
retrospect d2 discover --pool 7000984 --rule tracker --condition birth > "$work/first.json"
retrospect --verify "$work/first.json" d2 discover --pool 7000984 --rule tracker --condition birth
retrospect fork
retrospect sweep --start 7000984 --count 2 --limit 3
retrospect eight --pool 9300249 --include-gains
retrospect w32 --catalog > "$work/w32.json"
retrospect find "$work/w32.json" --residual --dimension 2 --limit 1
retrospect find "$work/w32.json" --case 1783332700 172740
```

- **[Four-row discovery](d2/README.md)** evaluates every birth. Omit
  `--rule` for unexpected rules. Use `d2 formula WORD` to print the minimal
  action graph from birth. Pass the representative word to another
  `d2 discover --rule WORD` to find genetically different implementations.
  Copy genome words as strings to preserve all 60 bits.
- **[Displacement](d2/DISPLACEMENT.md)** tests a particular historical
  intervention, parent control and two memory swaps. Alternative histories
  have separate identities. No new descendant is counted in the original census.
- **Sweep** scans a contiguous set in either 6000000–6000511 or
  7000000–7001023, in ascending order. Compilation happens once. A temporary
  SQLite index compares complete graph bytes and counts each origin once per
  graph. Rank by origins with gains, then total gains, then canonical bytes.
  Founders count toward presence. A gain requires a change on a parent edge.
  A graph gained but absent at every cutoff is a candidate for historical
  inspection. Reporting limits affect only the ranking. Use small intervals
  before a full sweep. A failed pool makes the sweep incomplete. Combining
  truncated rankings cannot reconstruct a full ranking.
- **[Eight-row search](eight/README.md)** checks all 68 reference rules on
  a paired origin. It reports the first entry, disappearance and retention
  of each class, including changes between known rules. The two arms share an
  origin. This reader cannot discover a rule outside its reference set.
- **[W32](w32/README.md)** reruns both rosters and the earlier scalar proof
  before solving the remaining cases. Save the catalog once. Use `find` with
  the full `--formula` digest, the origin and UID pair, or the number of
  integers in the description. Formula records identify the same calculation.
  Different formulas may generate identical choices. No hits outside the
  824 divergent members are indexed.

## Interpretation and safe reuse

All commands are also under `python3 -BS -m tools.eiel assist investigate retrospect`.
Assist always returns JSON. Add `--json` to the direct `explain` command for
the same sealed record. A checksum detects accidental edits. A replay verifies
agreement with local evidence. It never uses a command or file path embedded
in the result. Inspect the scientific status inside the payload. A process
finishing successfully can still report UNKNOWN.

Historical discovery is exploratory. The chance a mutation appears, the
chance it changes a decision given an opportunity, and the chance its family
persists require different denominators. A historical association cannot
establish an ecological benefit. Use controls and independent prospective
origins before changing an evidence grade.

Run `python3 -BS -m tools.eiel assist regress --suite retrospect` for the
focused tests. The full W32 reconstruction is separate and checks the
reviewed input, gap matrix, scalar proof and exact catalog hashes. For data
retention, preserve the pinned source fixtures. Keep active working records
outside Git and follow the [run lifecycle](../../../../../governance/EIEL_Run_Artifact_Lifecycle_Runbook.md)
for finalized studies.
