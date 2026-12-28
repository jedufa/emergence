# Independent CPU reversal review

The [sampling plan](PLAN.md) froze the family-specific draw and two
review questions. Did the [primary reader](../reversal/PLAN.md) overlook
a screen pass? Did any unflagged sample nevertheless meet both
post-reversal accuracy targets under its informative history alone?
The second question can expose behavior worth inspecting. It cannot
establish feedback use.

## Audit results

Fresh CPU development matched all **52 reviewed origins**, including
the early losses. The independent reader agreed on all 6,656 decisions
across eight branches for the 13 reviewed captures, three of which
had empty circuits. No unflagged pass or weaker accuracy case was found.
Both families had zero flags and zero origins reaching the sampling
decision without an eligible occupant.

| Family | Stratum | Reviewed / available | Rate | Weight |
| --- | --- | ---: | ---: | ---: |
| Level | Unflagged captures | 7 / 70 | 10.00% | 10.00 |
| Level | Lost before sampling | 19 / 186 | 10.22% | 9.79 |
| Order | Unflagged captures | 6 / 58 | 10.34% | 9.67 |
| Order | Lost before sampling | 20 / 198 | 10.10% | 9.90 |

Weighted estimates for both questions are zero per capture and per
assignment in each family. The random sample alone still allows substantial
uncertainty. The one-sided 95% upper counts for missed screen passes are
**23 of 70** on level and **21 of 58** on order. These bounds concern
the audit's ability to detect discrepancies. They do not measure how many
organisms can learn.

In the sample, 11 individuals always rested and two always gathered.
Opposite histories changed both hidden values and scores on 12 of 56
level probe pairs and 8 of 48 order pairs. The winning action never
changed. The [review ledger](data/audit.jsonl) lists the selected seeds
and full pre-assay histories. The [summary](data/summary.json) binds it to
both census and assay files and the [native sources](data/native.sources).

### Why an apparently available action can be unreachable

A post hoc check of the reviewed cases illustrates the limitation of
the relaxed sign bound. It admitted both task actions for only one
reviewed capture, [order](../reversal/data/order-assay.jsonl) origin
1793857221, UID 171472. Its [snapshot](../reversal/data/order.jsonl)
starts row zero at +1023. This row adds each positive input to its
previous value and clips at +1023. Its sign therefore stays positive.
It is also positive after the first cue when zeroed or disconnected
from itself. Consequently rest scores 243 and gather scores 335 − 96
= 239. Even allowing every sign on the remaining rows, the other five
scores cannot exceed 173. All eight paired probes changed scores while
leaving rest in front. The random draw thus contained little opportunity
to check the reader on a change of winner.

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
