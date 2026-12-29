# Assessing bounded origin contrasts

The [offline reducer](evidence.py) implements the bounded-contrast procedure in
[EIMF §§3, 6 and 7](../../../../docs/research/Emergence_EIMF_Design_v1.md#6-statistics-and-automated-decisions).
It takes a single capability, protocol, route and scope per input. It never
imports an archive or scores organisms for selection. A cohort result belongs
to that cohort in the specified conditions. Individual repeatability, exact
binomial yield inference and open-ended monitoring need separate analyses.

## Plan before collecting outcomes

From the repository root, use

```sh
python3 -BS -m examples.research.duet.eimf power --endpoints 20 --gap 0.1
python3 -BS -m examples.research.duet.eimf assess INPUT
```

Both print JSON with a checksum. The first call gives **4,778 independent
origins** for 20 paired differences in [−1, 1] and a true advantage 0.10
*above* the practical threshold. For example, a threshold of 0.10 would mean
planning for a true difference of 0.20. The second call takes a file such as
the synthetic example below. Python callers can use `plan(endpoints, gap)` and
`assess(records.load(path))`. The loader rejects duplicate keys and nonfinite
numbers. A pre-parsed dictionary cannot recover duplicate keys lost upstream.

Freeze every required contrast, including each family, change and challenger.
Use one row per independently assigned origin. First combine the repeated
histories, relatives and branches into **one paired value per endpoint** under
the registered weighting rule. Put shared ancestry or shared environments in
one independent cluster. Use stable IDs across studies and devices. A replay
of a CPU panel on GPU has the same origins and schedules.

## Reduce a real development panel

The [lab adapter](study.py) exports a complete assessment input with a
sealed plan, assignment and study. The CLI can pass it directly to the
assessor without persisting a new raw file.

```sh
python3 -BS -m examples.research.duet.eimf lab-study --task T1 --stock abundant |
  python3 -BS -m examples.research.duet.eimf assess -
```

By default the lab adapter uses T2, stock 32, autonomous sampling and
eight pairs per entrant. Each of 126 entrants contributes two values,
one per switch. Each is the first-probe accuracy difference between
informative and unrelated histories, averaging both polarities and all
schedules. Unavailable answers score zero. The origin keys are the
archived assignments conditional on entry. The protocol digest binds the
archived inputs, method sources, condition and repeat count. Identical
schedule draws retain the same identity across conditions.

The 0.10 thresholds and design gaps describe a retrospective comparison.
The adapter marks logical checks separately from missing scientific
support. No admissible adaptive controller or externally reviewed sample
independence is established. The exposure flag also requires surviving
feedback before another middle opportunity in both arms of every window.
Both numerical estimates remain visible even with insufficient evidence.
Any intervals in this limited receipt are conditional calculations.
Never use this preexamined sample for confirmation.

For binary outcomes on independently assigned origins use
[the yield interval](YIELD.md) separately.

## A synthetic discovery input

The example demonstrates the input format. The arbitrary checks and fixture
digest have no evidentiary standing. Redirect its standard output to a
scratch file for the `assess` command.

```python
from examples.research.duet.eimf import evidence, records

plan = records.seal("evidence-plan", {
    "scope": "fixture/paired-choices", "route": "detached-cpu", "capability": "fixture",
    "protocol_sha256": records.digest("synthetic-example"),
    "controls": ["sham", "fixed_policy"],
    "endpoints": {"gain": {"range": [-1, 1], "threshold": 0.1, "gap": 0.1}},
})
assignment = records.seal("evidence-assignment", {
    "id": "pilot", "mode": "discovery", "plan_sha256": plan["sha256"],
    "origins": ["oa", "ob", "oc"], "schedules": ["draw-a", "draw-b"],
})
study = records.seal("evidence-study", {
    "assignment": assignment,
    "checks": {key: key in {"provenance", "branch_identity", "integrity",
                            "route_supported", "accessible", "adequate_exposure",
                            "independent_origins"} for key in evidence.CHECKS},
    "controls": {"sham": True, "fixed_policy": True},
    "rows": {"oa": {"gain": 0.8}, "ob": {"gain": 0.7},
             "oc": {"gain": {"missing": "execution_failure"}}},
})
data = {"schema": "eimf.evidence-input.v1", "plan": plan, "studies": [study]}
print(records.encode(data).decode("ascii"))
```

Here the worst-case mean is (0.8 + 0.7 − 1) / 3, above 0.10. The uniform
exploratory screen supports only `PRELIMINARY`. The interval is wide.
Each origin and endpoint must be present. Technical failures require a
missing reason. Score deaths and extinctions according to the predeclared
estimand, e.g. zero remaining scheduled accuracy, before taking differences.
IDs use letters, digits and `._:/-` with a letter or digit first. A control
value means its **acceptance criterion** passed, including expected failure
of a negative control.

## What the assessor decides

* With no studies, the scope is `NOT_ASSESSED`. Malformed inputs, broken
  seals, inconsistent IDs, unbound plans or incomplete keys reject the
  entire input. Retain the rejected input for correction. Well-formed studies
  declaring failed provenance, identity, integrity or named controls get an
  `INVALID` receipt. Inaccessible tasks, inadequate exposure, unsupported
  routes and dependent origins also block positive and negative verdicts.
* `discovery` and `characterization` require every worst-case mean to
  exceed its threshold for `PRELIMINARY`. No multiplicity-adjusted inference
  follows from this screen. A `confirmation` also needs a preregistered,
  untouched, sensitive test with fresh schedules and the fixed horizon met.
  Any reuse of a supplied development origin or schedule blocks confirmation.
* All endpoints point upward. For a registered range of width W, m endpoints
  and n assigned origins, fill each missing value first with the minimum
  and then the maximum. Widen these mean bounds by
  `W sqrt(ln(40m)/(2n))`, clipped to the range. Require at least
  `ceil(W² (sqrt(ln(40m)) + sqrt(ln(10m)))² / (2 gap²))` observed origins
  for **each** endpoint before issuing either confirmatory verdict. Use
  the largest requirement for a shared cohort. The 90% joint power guarantee
  assumes complete measurement at the alternatives. With missing data even
  meeting the count floor can leave the question unresolved.
* Every simultaneous lower bound must strictly exceed its threshold for
  `DEMONSTRATED`. A strict upper bound below any necessary target supports
  `EVIDENCE_AGAINST` for the named endpoint in scope. Equality is unresolved.
  Values use exact fractions of parsed decimal representations. Logarithms
  and roots use 60-digit decimal arithmetic with upper safeguards. Decisions
  precede conversion of interval endpoints to outward-rounded JSON numbers.
* Two successful confirmations with disjoint origin **and** schedule IDs
  give `INDEPENDENTLY_REPLICATED`. Overlap retains one study's strength.
  A valid adverse confirmation alongside a demonstration yields
  `INSUFFICIENT_EVIDENCE` and preserves both records. Studies are never pooled.

## Trust boundary

Seals detect changed content relative to supplied hashes. Anyone can recompute
them. The external reviewer must verify the original plan and assignment
precede outcomes, all attempts are reported, protocol and route match,
controls cover the claim, calibration includes a reachable positive, and
identities and independence are genuine. List each schedule's stable identity
even when the panel composition changes. The checks cannot detect renamed
draws, undisclosed shared ancestry, omitted studies or adaptive stopping.
The 5% simultaneous error budget applies within one fixed study. Repeated looks
and searching multiple study sets need their own error plan. Results identify
the within-study rate and leave aggregate alpha unset. A [profile](PROFILE.md)
also requires the absolute tick in each assignment, and checks reuse across
every included observation and capability. These conditional
assessments carry no execution, publication or Qualification authority.
