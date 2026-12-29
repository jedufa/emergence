# EIMF observation and discovery

The CPU archive captures a single young individual per populated origin at
absolute ticks 2,382 and 57,596. The [early](../autopilot/lifetime/unselected/PLAN.md)
and [late](../autopilot/lifetime/longitudinal/PLAN.md) studies share all 256
assignments. The late investigation repeated development from the original
seeds. The two samples provide descriptive evidence at different times.
Neither constitutes independent replication of the other.

## What changed in these samples?

| Observation | Tick 2,382 | Tick 57,596 |
|---|---:|---:|
| Extinct before sample | 183 | 201 |
| Young individual sampled | 73 | 55 |
| Nonempty circuit | 27 | 47 |
| Expressed self-link | 3 | 26 |
| Self-link and any sensory weight | 0 | 17 |
| Sensory input reaches a self-link | 0 | 14 |
| Path continues to unequal motor weights | 0 | 11 |
| Nonempty circuit and different oldest readings | 13 | 10 |
| Both a motor path and different readings | 0 | 2 |
| Different hidden states after 64 common updates | 0 | 2 |
| Different scores or winning actions at that gap | 0 | 0 |

The last four rows highlight a scarce opportunity. Only two late samples
combine the structural path with a contrast in the chosen history. In both,
a hidden difference persisted without changing the scores. Review the
[readout investigation](../autopilot/lifetime/readout/README.md) before
proposing a mechanism. Neither case establishes useful memory or learning.

All 55 paired origins have a different UID at the later time. A nonempty
circuit appeared in 29 paired samples and disappeared in four. Only three
origins had nonempty circuits with different oldest readings at both times.
This prevents a simple interpretation of the apparent rise in persistence.
The comparison mixes turnover, sampling, survival and changes in opportunity.
It cannot establish inheritance, regression of a single subject or a causal
effect of elapsed time.

## Use the observation reader

From the repository root, an offline caller can use the following functions.

```python
from examples.research.duet.eimf import observation

report = observation.build()
print(observation.markdown(report))
for group in report["review"]:
    print(group["tick"], group["reason"], group["selected"], group["population"])
```

`build()` pins the assignment ledger and both census files. It reconciles
the terminal receipts of origins already extinct at the first observation.
It reads the scalar [persistence oracle](../autopilot/lifetime/persistence.py)
for all archived conditions and requires its complete record digest to agree
with each published summary. It uses no native build or world execution.
The early study lacks a complete roster for independently checking the draw.

The pure `profile(*, study, assignments, ticks, observations)` accepts one
study and **one version of this W32 probe** per call. Provide a study ID,
the planned unique nonnegative integer origin keys, unique absolute ticks,
and observations in any order. Future producers must ensure that the same
protocol, sampling design and controller semantics apply throughout a series.
Keep interventions, routes or changed probe versions in separate series.
The normalized reader can detect internal contradictions but cannot verify
an external producer's provenance.

Every expected origin and tick must have exactly one record. All records
have `origin`, `tick` and `status`. Use `extinct` for terminal natural loss,
`no_eligible` for a population with no suitable subject and `missing` for
unavailable evidence. These records have no other fields. An extinction must
remain terminal at every later observation. Origin keys are unsigned 32-bit
seeds. Ticks and positive UIDs fit unsigned 64-bit integers.

The [W32 sample](../autopilot/lifetime/unselected/sample.cpp) admits ages
7 through 128 inclusive. A UID cannot recur more than 121 ticks after its
first observation or across a confirmed absence of eligible individuals.
Older UIDs also age out once a newer UID reaches this bound. A repeated
UID within an origin must retain the same inherited structure. A missing
wave provides no age evidence of its own and preserves these checks.
The reader cannot recover exact ages or verify rank without a roster.

A `sampled` record also has a positive integer `uid` and these Boolean fields.

| Field | Observation |
|---|---|
| `nonempty` | At least one private row |
| `active_loop` | At least one nonzero expressed diagonal |
| `loop_and_sense` | Both a diagonal and a sensory weight somewhere |
| `input_to_loop` | Directed path from the sensor to a row with an active diagonal |
| `motor_path` | Such a path continues to a row with unequal weights across the seven actions |
| `distinct_oldest` | First two of seven historical readings differ |
| `exposed` | Both nonempty and distinct oldest readings |
| `hidden`, `score`, `action` | Different hidden states, score vectors and winning actions, respectively, in the bounded 64-update pair |

The graph calculation sums the two inherited weights at each allele and
follows active edges in increasing row order. A common shift to every motor
score leaves the winner unchanged. These paths are necessary under the
fixed W32 recurrence and matched inputs at this gap. Cancellation, clipping
and quantization may still prevent functional effects. The paired replay
substitutes the adjacent reading for the oldest and applies identical bounded
synthetic updates with fixed native scores. Its update count is separate from
the world clock. Physical reachability and utility remain open.

`waves` gives marginal counts plus `joint_opportunities`, the successive
intersection of nonempty circuit, exposure, path to a loop, differential
motor path, hidden, score and action effects. `changes` lists origin keys
where each observation appeared or disappeared between consecutive waves.
Structural comparisons require samples on both sides. Effects also require
exposure on both sides. Missing evidence and extinction never become signal
loss. All assigned origins remain in wave accounting.

## Discovery and review

The review list is advisory. Each sampled case receives its strongest
observed reason, in order of winning action, score and hidden difference.
Among the remainder, a unique combination of Boolean observations within a
wave earns a rarity flag. This descriptive rule can flag an atypical lack of
activity. It supplies no calibrated novelty estimate or cognitive verdict.
Review all flags, missing cases and ineligible populations.

Draw an additional ceiling of 10% separately from ordinary samples and
first observed losses at each tick. Order each stratum by the SHA-256 of
`eimf.cpu.w32.bounded64.v1/{study}/{tick}/{origin}` in UTF-8, then by
origin. The within-stratum sampling fraction is selected over population.
Keep the study identifier frozen before inspection. Repeated terminal rows
remain in wave totals without additional draws. Neither follow-ups nor
scores can change which worlds continue, consume compute or reproduce.
No live watcher or scheduler is installed.

## Observe a chronological feed

[stream.py](stream.py) consumes one complete, sealed JSON document per
line. It retains the current and previous observation waves, terminal
status and UID bounds per origin, and recent structures for at most 122
ticks. A producer
can send completed observations through a file or pipe. The original
simulation has no dependency on the reader or its results. From the
repository root, send the historical archive directly to the reader.

```sh
python3 -BS -m examples.research.duet.eimf stream-archive |
  python3 -BS -m examples.research.duet.eimf stream -
```

Replace `-` with a path to consume an already sealed feed. The following
example produces and consumes the archived input in memory.

```python
from examples.research.duet.eimf import stream
from examples.research.duet.eimf.records import encode

for report in stream.read(encode(document) for document in stream.archive()):
    data = report["payload"]
    print(data["wave"]["tick"], len(data["investigator"]["blind_draw"]))
```

The archive yields 28 cases for review at tick 2,382 and 11 at tick
57,596. The first draw includes 19 early losses. The second includes both
hidden differences at the 64-update gap. The follow-ups are questions for
the investigator. The [paired investigation](INVESTIGATE.md) automatically
reconstructs both selected draws using only the pinned historical evidence.

Use the common [record encoder](records.py) with these exact payloads.

| Kind passed to `records.seal` | Required payload |
|---|---|
| `observation.plan` | `study`, `protocol` equal to `eimf.cpu.w32.bounded64.v1`, unique integer `assignments` and strictly increasing absolute `ticks` |
| `observation.wave` | `tick`, `parent_sha256` referencing the previous envelope (first uses plan), `source_sha256` referencing the underlying evidence bytes and `observations` in the exact assignment order |

Freeze the plan before observations arrive. The identifier and planned
schedule must carry no information about future outcomes. A seal binds
the contents. Authenticating the producer and resolving external evidence
references remain the caller's responsibility. The archive producer checks
the referenced source bytes itself. The reader reserves
`duet-unselected-longitudinal` for the pinned plan and exact normalized
wave digests. It marks these reports `pinned_archive`. All other studies
carry `external_source_unverified`, even when the stream is internally
consistent. The pure batch reducer accepts untrusted rows and makes no
such provenance claim. Every envelope has
`execution_authority=false`.

The reader emits one `observation.report` envelope per complete wave.
Each draw depends only on the current and preceding observations and
the fixed plan. The last report requires EOF. Truncation, unexpected
records, incorrect order, invalid seals or contradictory flags raise an
error. Earlier reports remain specific to their completed prefix. Never
interpret a partial sequence as a completed study.

To keep investigators blind to ranking, supply only
`payload.investigator.blind_draw`, a mixed list of origin, UID and tick,
along with the needed evidence. Keep `notes` and `review` separate during
that review. Notes compare the UID across adjacent samples and point to
one diagnostic question per case. The archived feed uses exactly the same
wave definitions and sampling rules as the batch summary.
