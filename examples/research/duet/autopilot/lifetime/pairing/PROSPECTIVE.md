# Does mixing two parental controllers help an established population?

28 December 2026. D5 feasibility study on the [CPU recurrence route](../../../experience/duplication/recurrence/PROTOCOL.md).
No fresh founder assignment or living trial has occurred under this plan.
The GPU needs a separately verified implementation. The [paired replay](README.md)
and [strand histories](persistence/README.md) motivate this study. They
are excluded from the pilot.

## Assignment and timing

Use 512 fresh, unselected, independent origin assignments under the
original model. Before any run, commit a separate reservation table with
the complete founder and field keys, the inventory check against other
studies and the exact implementation and build hashes. Do not select on
establishment, predicted success, network size or exposure. A missing
row stays missing. No replacements, extensions, interim looks or early
stopping on results. Stop on failed audit, incompatible restart, loss of
admission or the fixed horizon. Resume only from an audited boundary.
This pilot informs future confirmation. Its members cannot enter that
confirmation or its independent replication.

Use the same 256 initial agents per world, six-row architecture, private
end-of-tick energy input, diagonal expression, signed copy growth, mating
access during the first 2,400 ticks, pooled development fees and pressure
144 as in the [historical CPU observer](../ancestry/depth.cpp).
After tick 57,600, fork all three arms from **the same living state**.
Use private width charges, pressure 384 and frozen mutation in all arms.
Preserve the complete physical state, both controllers, private histories,
parentage, clocks, billing and counter-based draws at the fork.

For births on completed ticks 57,601 through 64,800 use the assigned
arm. For the next 7,200 ticks through 72,000 use ordinary inheritance
everywhere with mutation still frozen. Preserve each arm's own accrued
state. An extinct branch stays extinct. Count every pre-entry extinction
against establishment, with zero challenge ticks in all arms.

## Comparison

1. **Ordinary.** Each parent transmits one controller strand by the normal
   draw. All native policy and trait inheritance proceeds normally.
2. **Sham.** At eligible births reinstall the very same pair, its silent
   size counters and strand marks. Re-express with zero state. Require
   bitwise identical reported states, actions, births, fees, donations and
   subsequent draws to ordinary at every tick. Only observer records and
   explicit intervention counters may differ.
3. **Intact at equal width.** At an eligible birth replace both ordinary
   controller strands with the ordered pair from a single parent. Use both
   strands' marks and silent size counters, with no parental hidden state,
   age, observations or temporary duplication flag. Re-express in zero
   state. Keep the two physical parents, native linked loci, physical
   policy, offspring costs, position and identity unchanged at that birth.

Eligibility requires the ordinary child and both parents to have the
same maximum strand width. If the test fails, ordinary transmission
stands in all arms. Use bit zero of the separate counter draw with the
birth tick key, domain `0x71d4fe`, child UID, 0, 0 to choose A (zero)
or B (one). Compute the selector in sham as well. This stream must
remain disjoint and must consume no simulation draws. Never favor a
parent according to its performance. Preserve parent order. Use the same
random streams through the common history. After divergence log actual
opportunities on each living path. Matching identities cannot be assumed
then.

This policy holds the width term of the next fee calculation fixed at
each edited birth. It permits ordinary mixing when widths differ. Later
population composition, total costs, correlations between inherited
copies and future width distributions can change. The comparison
estimates the whole effect of this restricted pairing policy.

## Implementation and evidence

Before opening pilot outcomes, test the pure birth operation on every
[archived frozen donation](../transmission/data/worlds.csv), independently
and without feeding an edited child back. Try both selector values. Count
births meeting the width condition, and the subset differing from both
parents in unordered sequences or the original 96-offset panel. Also
count cases where zero, one or both potential intact replacements change
the panel. Retain the early loss, separate the 15 later losses from the
full survivor, and report by origin. Treat every birth as an isolated
operation in the active window. The compact receipts omit exact birth
times, silent counters and mark histories. Use explicit synthetic tags
for the latter two and synthetic timing checks at both window edges.
Require two native builds and an independent scalar calculation to agree.
These are **operation tests only**. They cannot count actual in-window
opportunities or establish branch parity.

Before the living pilot also require a native three-arm rehearsal on
archived controls with audited charging, slot reuse, sham equality,
untouched native traits, unmodified parents, clean newborn history and
byte-identical save and restore. Verify a known different donation and
an identical-pair control. Preserve the ordinary donation before editing
and the actual final donation in separate records. Verify that every
later donor refers to the actual inherited pair. After tick 64,800 check
zero further overrides. Validate every factual run using a second build.
No missing, failed or mismatched execution can be classified as extinction.

Report establishment, first eligible and first changed birth, allowed
and realized edits, births by descendants, first changed action and fee,
total fees, unique pairs and motor patterns, living counts and losses.
Preserve complete checkpoints at the fork, restoration of ordinary
inheritance and endpoint, and the last living sample before each loss.
Mark every edited birth and trace each actual donated side. Count
surviving marked strands and matching pairs one, two and eight transfers
later and at the endpoint. Keep individuals with inadequate exposure
separate. Restoring the rule does not resurrect lost combinations.

## Analysis fixed before the feasibility pilot

The primary result is the direction of a difference in restricted
population lifetime of at least 128 challenge ticks. Count executed
challenge transitions until extinction, capped at 14,400. For each
origin subtract intact from ordinary. Count a win for differences at
least +128, a loss for differences at most −128, otherwise a tie.
Keep the full signed tick differences as well. Report wins, losses,
ties and mean tick difference over all assignments, and separately
over the common entrants. Give the fraction of all starts with an
eligible birth, with a changed sequence, and with an informative
contrast. Eligibility after divergence does not select the sample.

Use one two-sided exact sign test at 5% on the informative contrasts,
with an exact central 95% binomial interval on the ordinary win fraction.
No contrasts means an unresolved comparison. The practical target is
at least 60% ordinary wins among informative contrasts, with at least
5% of all starts informative. Publish both denominators. Give the
range of each all-start mean if missing observations were at either
extreme, and bound the conditional win fraction by assigning all
missing observations to losses or wins. Withhold a verdict on an
incomplete pilot. Final survival, lineages and post-restoration
persistence are descriptive.

At 512 assigned origins and a hypothetical 75% ordinary share of
informative comparisons, the chance of a significant favorable sign
test is about 94.6% if 10% are informative, only 24.9% if 2% are.
These are sensitivities for a test against 50%. The practical target
and the confidence bound above it are stricter. Use this pilot only
to estimate opportunity, variability and the sample size needed to
test that target with at least 90% power in independent confirmation.
Neither a positive pilot nor a benefit from mixing establishes the
retention of a second capability while preserving a first one.

```sh
python3 -BS -m tools.eiel assist power --assigned 512 --non-tie-rate 0.10 --positive-share 0.75 --family 1 --predicted-positive
python3 -BS -m tools.eiel assist power --assigned 512 --non-tie-rate 0.02 --positive-share 0.75 --family 1 --predicted-positive
```
