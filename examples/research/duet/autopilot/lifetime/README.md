# Lifetime research and cumulative evolution

Start with the [current roadmap](../../../../../ROADMAP.md#what-changed-on-28-december).
The [detached reversal](reversal/README.md), [all eligible members](rosters/README.md),
[constructed cycle and transfer](reversal_witness/TRANSFER.md),
[living stock comparison](living/README.md), [readout constraint](reference/README.md)
and [internal readings](needs/README.md) address different questions.
For D5 see [recovery](durable/README.md), [pedigrees](ancestry/README.md),
[copy tracking](transmission/README.md) and [actual choices](inheritance/README.md).
The original calibration fixture follows.

## Calibration v0

A standalone deterministic observer, with an isolated synthetic fixture
runner. This is **not** a new evolved controller, native experiment,
qualification or evidence of intelligence. The observer never modifies
birth, death, selection or continuation rules.

## Scope and design frozen after the pilot

Each scenario supplies four independently associated cues and two
binary choices, with no phase/change announcement. The two cue families
use disjoint labels and independent schedule streams; they are label and
schedule replications, not distinct ecological rule families. The hidden
map changes twice, at least two of four cues each time. Each phase has
16 scheduled opportunities, in four independently shuffled blocks of
four. Between the second and third blocks is a 20–28-tick neutral gap,
longer than the six-row delayed DAG's 18-reading structural bound.
Variable leading neutral ticks stagger reversal intervals. Total ticks
are below 256.

Fixture receives only cue, elapsed tick progression, and signed action
feedback. It does not see the hidden mapping, condition or phase.
Neutral ticks supply no cue/feedback. The observer holds the true map
and scores correctness. Five paired branches: informative; sham
(no-op exactly agrees); memory reset just before post-gap probes;
yoked feedback permuted within each phase (same multiset as informative,
not equal information); and the unchanged-map control. No actual
physical cost is simulated: +1/−1 is a proxy for benefit from a choice,
not engine energy. Measure all 16 scheduled opportunities, last eight,
first four after gap (each cue probed exactly once), net proxy and
exposure. Same identity, no births or mutations, no resurrection;
dead opportunities count zero. Complete exposure is required for a
candidate; incomplete traces fail closed. Native adapter must prove
these fields and control equivalence, rather than merely assert them.

Null controls are random, fixed, fixed cue, periodic, global
win-stay/lose-shift and a cue-specific learner that forgets after
18 ticks. The latter is a deliberate difficult negative for
longer-than-18 retention, not a negative for all forms of learning.
Positive is a one-shot cue-specific associative learner with persistent
state. It is handcrafted exclusively for instrument calibration.
This tests a particular form of persistent within-life adaptation,
not general learning or all possible shortcuts.

Candidate screen: both reversals at least 12/16 correct, last 8 at
least 6 correct, positive net proxy, 16 opportunities in each phase;
across the two reversals gain at least four correct decisions over
yoked feedback and two first-post-gap correct choices over reset.
These pooled control contrasts are deliberately pilot screening rules,
not the roadmap's confirmation bounds or tests against every possible
shortcut. No inference from passing one scenario. The unchanged and
sham branches diagnose schedule/implementation effects.

Pilot seeds 1000–1099 per family. In the pilot 91/100 and 94/100
known positives pass and no scenario's six nulls pass. Freeze all logic
and evaluate held-out seeds 100000–100099 per family exactly once.
Targets: at least 90% known positives per family; at most 5% of
scenarios with any null passing per family; at least 90% full
exposure. Report misses, not a retuned result. Exact reproducibility
is checked by rebuilding outputs, not by inspecting agents.

Run from repository root:

```sh
python3 -BS -m unittest examples.research.duet.autopilot.lifetime.test_assay
python3 -BS -m examples.research.duet.autopilot.lifetime.calibrate
python3 -BS -m examples.research.duet.autopilot.lifetime.calibrate --held-out
```

Next: integrate a native isolated-individual hook for real identities,
physical choices, resource feedback and reset/sham while holding
current state and cue history fixed. Real sensors, controller and action
mapping must be explicitly audited. This v0 does not supply a new
sensor to living worlds or authorize reproduction/selection using the
screen. Retain the calibration code and all outcomes even if the
screen needs redesign. Do not equate synthetic coverage with native
coverage.
