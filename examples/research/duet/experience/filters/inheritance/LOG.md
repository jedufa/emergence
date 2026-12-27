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
