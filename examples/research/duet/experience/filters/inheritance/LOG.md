# Study log

* Recovered the branch after the handoff. Its [first-stage protocol](../HEREDITARY_PLAN.md)
  was already at 760923b. Verified the historical archive SHA-256,
  all 2,095 checksums and the complete original analysis with
  `python3 -BS verify.py --full`. No GPU process started.
* c5eba30 fixed the search. b4a1ea8 recorded the historical census.
  b5e574e fixed the named encodings. e16eab5 saved the failed small-edit
  search, static results and protocol for challenge and reversions.
* fd375f0 records the driver. Its first collection failed with
  `ValueError: incomplete output`. The 3 processes each emitted 180
  ordinary window rows, 195 trace rows **and** a paired file-offset
  receipt from boundary() on the trace stream. The reader counted
  the receipt as an observation. For each process both offsets were
  369720, equal to the verified source length. The reader now explicitly
  validates this pair before counting. Recovered all 117 branches from
  those same captured streams. No observation or condition was replaced.
  A second build is run separately for comparison.
* The planned full-row sham identity failed. The only differing
  measurement over 36 paired windows was the number of point mutations
  changing an allele. A silent allele closer to the ±3 boundary can
  absorb a proposed step. Counts differed by 5, 1, 8, 3, 1, 4, 2, 2,
  2 in field order. The sham had fewer in every field. The revised
  check retains these values and requires every other original column
  to match. All 24 development rows and 36 unedited challenge rows
  matched the archived joint study. A second full run using the
  alternate eligibility predicate, -O2 and pattern initialization
  reproduced development.csv, windows.csv and traces.csv byte for byte.
* After 9909dc8, the first exception build had two main functions.
  The included opening driver reset the preprocessor alias. No outcome
  ran. Renamed the old entry point in the disposable build before
  compiling and kept the declared comparison unchanged.
* After e3a9d59, the dose and other-background checks led to two separate
  questions. Did residual dosage explain the surviving reversion? Why
  did two recipient groups disappear with the population still alive?
  [Parallel inheritance](RESTORATION.md) resolved the first. [Recording
  the two genealogies](ancestry/README.md) led to the next studies.
* Unchanged starts and mutation classes were compared on the same
  512 fields. The [rare genealogy plan](RARE.md) followed inspection
  of six preliminary successes. Its all-success analysis is selected.
  The first prospective child intervention was then specified using
  the completed genealogies. All interventions were matched to the
  actual newborn and copy. See [the retained failure and confirmation](NATURAL.md).
* All 4,487 cases across the first-birth and confirmation panels were
  independently compared against 17,948 observation windows and 17,948
  lineage records, including original controls and terminal digests.
  The relocated child preserved all 52 summed loci. Its seven scores
  also matched on 1,555 check histories. A zero in the second-copy
  continuous marker does not measure transmission on the first copy.
* The [next panel](STREAMS.md) varied the actual point draws. Analysis
  of the sole unaided recovery was frozen before reconstructing this
  selected pedigree. A recorder name collision was fixed before that
  replay, as documented in [the alternative history](alternative/README.md).
  Its chosen event affected the original trajectory, but all three
  [later-birth tests](later/contrasts.csv) on new food histories missed.
* The [switching-date experiment](TIMING_RESULTS.md) kept all 730
  observations when the alternate compiler was killed twice. Compressing
  completed scratch recordings with exact byte checks freed space for
  the unchanged alternate. Every control matched. The independent
  verification also matched the living identities and physical strands
  of the ten factual fork populations to the two earlier event tapes.
* An [exploratory census](resilience_audit/README.md) of 60 independent-
  origin continuations with mutation disabled found 58,956 terminal
  strands. All matched a complete strand sequence at entry. The count
  includes every living agent on every surviving field, with the single
  extinction retained as a separate outcome.

## Reading the chronology

The inherited protocol at 760923b followed ccd3da1. This continuation
began by verifying the archived source from 173a1b8. Its ZIP SHA-256
is `7c47363cf5582cbcd1fad9ca413b385c9d9ca0204c43a3d0b8829e0116b66393`.
The original archive remains a historical record. The current source
and tables are tracked by Git and the repository source manifest.

Local snapshots were committed as studies progressed. GitHub updates
were sometimes batched later, including plans and results in the same
update. Server commit times are publication times. In particular,
the seven plans below were fixed locally before their respective
new observations. They are conditional follow-ups informed by earlier
results. This is an internal chronology, not external preregistration.

| Protocol | Local snapshot | What was already known |
|---|---|---|
| [Detour](DETOUR.md) | 8e3f5d9 | Two partial interventions had unmarked survivors |
| [Unedited](UNEDITED.md) | cc4f348 | Two surviving populations lost the recipient families |
| [Selected genealogy](RARE.md) | 57de1ee | Six early successes visible |
| [Child intervention](FIRST_BIRTH.md) | b45e435 | Recurrent entry strands among 24 successes |
| [Second lineage](alternative/PLAN.md) | 332e440 | One survivor among varied histories |
| [Later birth](LATER.md) | 0773b79 | The second mutation and its chosen history |
| [Timing](TIMING.md) | 717dd9b | Immediate field change had very poor survival |

Local identifiers describe process records and need not resolve as
GitHub commits. Each linked plan contains its experimental inputs.
The [reproduction guide](REPLAY.md) separates table checks from fresh
world simulation. The production engine and earlier saved outcomes
were left intact. No GPU execution is part of these data.
