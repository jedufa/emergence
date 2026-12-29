# Observing new W32 captures offline

The [capture adapter](captures.py) accepts a bounded panel from a separate
producer. It never reads a live world, chooses which individuals survive,
requests work or writes to a simulation. All resulting reports carry
`external_source_unverified`. A successful reconstruction shows internal
consistency. The operator still needs evidence for the source, sampling,
rank, physical reachability and utility.

## Use

For a complete worked example, pipe the checked-in records through the
same raw interface as a new study. The export source is pinned. Once
it crosses this interface it is deliberately treated as external, with
a separate study ID and draw. Reuse cannot establish replication.

```sh
python3 -BS -m examples.research.duet.eimf capture-archive |
  python3 -BS -m examples.research.duet.eimf review -
```

From the repository root, convert a completed capture panel to a chain of
observations and inspect its [stream reports](OBSERVATION.md).

```sh
python3 -BS -m examples.research.duet.eimf captures panel.jsonl |
  python3 -BS -m examples.research.duet.eimf stream -
```

To include the [paired investigation](INVESTIGATE.md), give the original
capture panel directly to the reviewer. The normalized stream contains
only observation flags and cannot reconstruct controller states.

```sh
python3 -BS -m examples.research.duet.eimf review panel.jsonl
```

`captures.read(handle)` yields one sealed `observation.plan` and one
`observation.wave` per completed tick. `captures.investigate(handle)`
yields one sealed `observation.investigation` per wave, containing the
complete sealed `report`, mixed draw digest, `cases` and measured `gaps`.
Use an open binary file for exact source byte identity. Each wave's
`source_sha256` binds the concatenated input lines for that wave, including
their terminators as read. Text streams may normalize line endings.

## Input

Supply one ASCII JSON object per line. This synthetic example shows the
format with an empty controller and a missing record.

```jsonl
{"study":"example-1","protocol":"eimf.cpu.w32.bounded64.v1","assignments":[101,202],"ticks":[12]}
{"tick":12,"origin":101,"status":"sampled","capture":{"agent":"1","slot":"0","age":"12","site":"7","width":"0","actual":"1","alternative":"1","gain":"96","oldest_first":"52 51 51 51 51 51 51","prefix":"","factual_hidden":"","altered_hidden":"","native_scores":"0 20 0 0 0 0 0","first_strand":"","second_strand":""}}
{"tick":12,"origin":202,"status":"missing"}
```

Freeze the study ID, protocol and complete sampling plan before seeing any
outcomes. The ID has 1–80 ASCII letters, digits, periods, underscores or
hyphens and starts with a letter or digit. The historical study ID is
reserved. Assignments are unique unsigned 32-bit origin keys. Ticks are
strictly increasing unsigned 64-bit absolute ticks. Provide one row per
assignment in declared order for each successive tick. Use `sampled` for
the chosen individual, including zero-width controllers. Omit `capture`
entirely for `extinct`, `no_eligible` and `missing`.

The header fits 16,384 bytes. Each subsequent line fits 4,096 bytes,
including the terminator. The current reader accepts 1–512 assignments,
1–256 ticks and at most 4,096 rows excluding the plan. Empty lines,
extra fields, duplicate keys, nonfinite values, invalid order, missing
rows and trailing data are errors. Only the final wave requires EOF.
Earlier valid reports describe a prefix if a later record fails.

### Controller fields

Use the 15 string fields of the [W32 capture](../autopilot/lifetime/unselected/study.py)
inside `capture`. Use decimal integers without plus signs, leading
zeroes or negative zero. Vectors contain single spaces between numbers
and use the empty string for zero entries.

| Field | Accepted values |
|---|---|
| `agent` | Positive unsigned 64-bit UID at most 256 + 512 × tick |
| `age`, `slot`, `site` | Age 7–128 at most the tick, slot 0–511 and site 0–1023 |
| `width`, `gain` | 0–6 rows and fixed gain 96 |
| `actual`, `alternative` | Winning indices 0–6 for recorded and substituted histories |
| `first_strand`, `second_strand` | 0, 10, 22, 36, 52, 70 or 90 alleles in −3…3 per strand. The longer strand determines width |
| `oldest_first` | Seven readings within ±1,023, ordered oldest to newest |
| `prefix`, `factual_hidden`, `altered_hidden` | One value within ±1,023 per row before history and after each history |
| `native_scores` | Seven base scores in [−2³⁰, 2³⁰ − 1] before the private contribution |

These are adapter limits. The reader checks both hidden vectors and
winners against a scalar reconstruction, then derives the bounded
64-update flags. It enforces terminal loss, eligibility bounds, stable
inherited strands, age progression and consistency of overlapping
histories and prefixes for a repeated UID. The producer must supply the
same W32 age band, rank protocol, update rule and tie convention throughout.
Without a roster or the original world the adapter cannot establish these
conditions independently.

The reviewer uses the same deterministic mixed draw as the observation
stream. It evaluates selected captures without the ranking labels, then
attaches reasons and checks endpoint agreement. Unsampled cases stay in
the draw with their recorded status. The draw is for discovery and
cannot support a prevalence estimate, cognitive promotion or a learning
claim.
