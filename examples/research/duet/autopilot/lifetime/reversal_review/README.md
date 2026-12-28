# Independent CPU reversal review

The [sampling plan](PLAN.md) froze the family-specific draw and two
review questions. Did the [primary reader](../reversal/PLAN.md) overlook
a screen pass? Did any unflagged sample nevertheless meet both
post-reversal accuracy targets under its informative history alone?
The second question can expose behavior worth inspecting. It cannot
establish feedback use.

## A historical example of misleading accuracy

The [historical census](../longitudinal/README.md) contains origin
1728834538, UID 160214. As a retrospective regression fixture, apply the
order schedule keyed to that older seed. The two informative windows
score **14/16 and 12/16**, each ending at 6/8. Net proxy is +34.
Yet shuffling feedback leaves all 64 choices unchanged. The steady
branch also makes exactly those choices. Under opposite associations
the windows score 2/16 and 4/16. Neither interruption yields even one
jointly correct opposite response across its four probes.

After the first choice, the sequence alternates rest and gather except
at the two odd-length interruptions. A rule fitted after inspection
reproduces it exactly. Rest once, then gather on even counts of elapsed
scalar updates and rest on odd counts. This describes the observed
sequence. It does not show that the controller has a clock. The
[test](test_review.py) checks this example without changing the registered
shortcuts or adding the old origin to the new sample.

## Checks and boundaries

* [replay.cpp](replay.cpp) runs the shared W32 CPU world and recurrence
  from seed, using a separate observation hook. It records every living
  occupant at the sampling decision. Native birth tick, native age and
  trace age must agree. The native policy computes basal scores without
  the private adjustment. End-frame and prior-history hashes use the
  same serialization as the primary experiment.
* [development.py](development.py) infers eligibility, computes each
  Philox draw and chooses by rank then UID. It checks the full roster,
  census, losses and terminal digests. For each selected occupant it
  reconstructs hidden state from zero over **all** its readings since
  birth and checks both local seven-reading replays. The new receipt
  preserves that full input history and a digest of the observer output.
* [observer.py](observer.py) separately expresses both strands, generates
  the assignment in four-choice packets and uses immutable states for
  the probes. The review compares the schedule, all eight sets of 64
  decisions and feedback, branch metrics, update count, both probe
  summaries and their full state/score/action digest, and the screen.
  It does not import the primary assay code. Both readers use Python's
  standard pseudorandom generator and the declared random domains.
* [run.py](run.py) records sample fractions and expansion weights by
  family and stratum. Each count in the unflagged sample represents
  N/n cases. Multiply by that weight and divide by all captures or all
  assignments within the family. For zero observed misses, the upper
  count is the largest integer M such that drawing n of N without
  replacement would miss all M with probability at least 0.05. These
  are separate one-sided bounds, assuming random sampling, without
  simultaneous coverage.

The fresh replay checks a shared simulator, compiler route and snapshot
format. A common model error could survive. The audit does not validate
the shortcut margins or prove that other abilities are absent. An early
loss or an empty eligible roster has no assessable individual. A sampled
empty circuit still receives every opportunity.

From the repository root, run the fast tests and replay from the saved
histories. For a fresh one-worker development check use the last command.

```sh
python3 -BS -m unittest examples.research.duet.autopilot.lifetime.reversal_review.test_review
python3 -BS -m examples.research.duet.autopilot.lifetime.reversal_review.run
python3 -BS -m examples.research.duet.autopilot.lifetime.reversal_review.run --develop
```
