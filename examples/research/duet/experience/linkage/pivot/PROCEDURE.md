# Follow the packet from ancestry to choice

[First-decision plan](dissect/PLAN.md) · [Ancestry plan](ancestry/PLAN.md)
· [Packet selection](PLAN.md) · [Main replay](../REPLAY.md)

## Recheck without simulation

From the repository root, run

```bash
p=examples/research/duet/experience/linkage/pivot
python3 -BS "$p/audit.py"
python3 -BS "$p/dissect/analyze.py"
python3 -BS "$p/ancestry/analyze.py"
python3 -BS -m unittest examples.research.duet.experience.linkage.pivot.test_followups
```

The first command verifies the selected cases against the main
observations. The second reconstructs the inputs, hidden values,
scores and all action substitutions from each pair's records. The
third follows both packet lineages through every recorded transmission
and checks final alleles and signs. They reuse the same births and
choices. Never count them as extra origins.

## Recover the decision

[Capture](dissect/capture.py) repeats the adjacent cutoffs through the
first different action. It checks both states against the hashes from
the [earlier extraction](study.py) and again confines every changed
byte after birth to one packet. The [observer](dissect/observation.cpp)
checks identical native states through the decision, compares the
actions before it at every step and reconstructs the native view of
the just-updated sites. The pre-debit view preserves the seven scores
seen by the agents. It records both strand pairs and both hidden
states at that decision, along with age, personal balances and hashes
of both pre-decision frames.

To recover the native contrasts without changing engine code, suppress
all but action zero and one other action in a private comparison. For
each opponent find the smallest integer adjustment to zero that
makes it win. Ties take the first maximum. That adjustment is exactly
the opponent's native score minus the native score of action zero.
The adjustments never enter an agent's history. Add the memory scores
to those contrasts. The result is a seven-score vector relative to
the **native** action-zero score before memory contributions.

The [independent calculation](dissect/analyze.py) sums the two alleles
at each address. Sensor and forward links take the sign of the sum.
Motor values keep the sum. In increasing physical order, each changed
expressed value gets one bit, least significant first. For mask m a
set bit selects high and a clear bit selects low. Rebuild the hidden
values from zero in chronological order with clipping at ±1,023,
then multiply signed states by the motor coefficients and gain 96.
Compare every winner to the C++ controller readout.

* `actions` gives one digit per mask from zero through all bits set.
  `multiplicities` gives the number of maximum scores for each mask.
* `to_high` is the minimum number of low-to-high replacements yielding
  the high action. `to_low` starts with all high and reverses the test.
  `alone_to_high` lists individual forward replacements giving high.
  `required_at_high` lists single reversions that lose the high action.
  The latter can produce a third action. The analogous low columns
  follow the same convention.
* `direct` means the first differing agent was the focal newborn.
  For another carrier, the same packet can be paired with different
  alleles and its expressed coefficients can differ from the newborn's.

No private substitution changes the earlier balances, native world,
costs or subsequent ecology. A response here is conditional on the
recorded personal history and competing scores.

## Recover the two ancestral paths

The [recorder](ancestry/history.cpp) uses the S2400 private build of
the opening experiment. It repeats development, requires the archived
source digest, then runs the matching low and high prefixes through
the focal birth. Only the ordinary pre-challenge memory mechanism
operates until 57,600. Every later birth through the focal step must
have identical recorded parents, widths and prefix counts in the two
histories. Require both post-birth hashes again.

For each birth a temporary 24-byte record contains the identity, step,
both parents, the number of earlier Rows proposals and four parental
widths. The [path extractor](ancestry/record.py) follows each selected
side backwards to a founder using the tick key and donor draw. A
challenge switch uses the earlier proposal count plus all eligible
switch draws in side and row order at that birth. Only rows after
zero and present on both strands can switch. Stored paths run forward,
with the column names at the top of each JSON. `side` selects which
strand of this child to follow. Founder and entry identities refer
to the tracked row. Other rows on a later mosaic can come from
different strands.

The [forward calculation](ancestry/analyze.py) begins with an empty
founder and independently evaluates every eligible point and width
mutation in development. It compares all resulting alleles, including
silent ones, to the actual recorded entry strand. No later mutation
is allowed. The retained physical packet must agree with the recorded
one at birth, including all zeros. The width check follows the donor
of the packet backward and the ordinary recipient width forward.
`growth_step` is the last creation of the retained row. `exact_step`
and `sign_step` count from the most recent interruption of the final
value and sign respectively. A zero can start at growth or follow an
edit. A label `edge_i_j` means from j into i.

## Repeat from founders and frames

The [main guide](../REPLAY.md) gives `frames` for the older entrant
snapshots. The ancestry replay needs only the repository. Use new
directories. Each `--index` refers to the same ordering as the packet
study, and is optional. For a single case compare the single output
file to its namesake in the corresponding data directory.

```bash
work=$(mktemp -d)
python3 -BS "$p/dissect/capture.py" "$frames" "$work/actions"
python3 -BS "$p/dissect/analyze.py" --data "$work/actions"
python3 -BS "$p/ancestry/record.py" "$work/ancestry"
python3 -BS "$p/ancestry/analyze.py" --data "$work/ancestry" --dissect "$work/actions"
```

The initial ancestry build attempted to use a non-const world header
accessor through a const reference. It failed before simulation.
The corrected observer reads the same header through the ordinary
reference. An initial synthetic test supplied no origin tags for
nonzero fixture values. The fixture now provides those tags for
comparison against the earlier Python implementation.
