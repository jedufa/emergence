# Reading a capability profile

Run `python3 -BS -m examples.research.duet.eimf profile` to view the
[historical observations](OBSERVATION.md) at ticks 2,382 and 57,596.
The registry contains the 28 capability identifiers of
[the original design](../../../../docs/research/Emergence_EIMF_Design_v1.md#5-metric-registry-and-expansion-experiments).
The two W32 samples support descriptive history and discovery entries.
The remaining cells in **this cohort** lack an assessment. Other studies
in [the development report](REPORT.md) have different subjects, scopes,
times and opportunities.

The result describes available evidence at each observation. It has no
permanent promotions. A later inconclusive result can follow a credible
earlier finding. Changes in eligibility, survival, individual identity or
evidence coverage can change a label. A decline in skill needs a direct
comparison of the same estimand, with matched opportunities, controls and
prespecified margins.

## Supply scoped evidence over time

`python3 -BS -m examples.research.duet.eimf profile series.json --json`
takes a sealed `profile-input`. It recalculates cells from
[study evidence](EVIDENCE.md) and rejects supplied status labels. Use
one route and a single frozen plan per registered capability. Include
`tick` as an integer absolute sampling tick **inside each sealed
evidence-assignment**. Each wave needs a list of studies for every
plan, including an explicit empty list for a missing assessment.

For example, the following series defines two planned observations and
supplies no study yet. Replace the illustrative digest and thresholds
with the reviewed protocol before use.

```python
from examples.research.duet.eimf import records

plan = records.seal("evidence-plan", {
    "scope": "paired-choice", "route": "cpu.w32", "capability": "HIST-01",
    "protocol_sha256": records.digest("illustrative"),
    "controls": ["sham", "retained_positive"],
    "endpoints": {"gain": {"range": [-1, 1], "threshold": 0.1, "gap": 0.1}},
})
series = records.seal("profile-input", {
    "study": "example", "route": "cpu.w32", "ticks": [800, 1600],
    "plans": {"HIST-01": plan},
    "waves": [{"tick": t, "studies": {"HIST-01": []}} for t in (800, 1600)],
})
print(records.encode(series).decode("ascii"))
```

An assignment at the first tick needs `"tick": 800` in its payload
before sealing. The same study ID cannot appear in multiple waves for
a capability. Repeated use of a development origin or schedule anywhere
in the supplied series prevents confirmation on that evidence. The
screen is conservative, including later development in a retrospective
series. Any cross-time dependence or multiple testing needs a separate
analysis. There is no combined 5% guarantee over the table. Assay validity,
completeness, identities and calibration remain external responsibilities.
