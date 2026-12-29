# Does an alternating energy balance drive the exceptional population?

**Exploratory follow-up, defined after inspecting one selected success.**
In the [32-tick follow-up](residual.md), placement 16 of 1140564972
survived with its intact output and a six-reading reconstruction.
It failed with up to three readings. On this single intact path, entry
contained 35 of 512 controllers of width two with two negative self
edges. At the end, all 469 had that structure. Both units received
positive energy input, had no other incoming edges, and their joint
readout favored gathering over resting for positive state. The earlier
direct subtraction test explicitly excludes such recurrence. Entry was
already selected by survival during development. The challenge allows
births and selection, with mutation frozen.

## Candidate and alternatives

Test any row with nonzero direct energy input, negative self edge,
no other recurrent input and positive product of input sign and
gather-minus-rest weight. In the orientation of its input, such a
row must obey

    x(t) = clip(E(t) − x(t−1), −1023, 1023)

per surviving update, starting at zero. Verify the expression on real
observations and count the input, motor and structural requirements
independently at entry and termination. Two copies of the same signal
can increase its influence on action. A zero-start reconstruction with
an even number of readings can act like a sum of recent differences.
An odd reconstruction may behave more like a simple positive bias.
Clipping, newborns and real ages matter. We predict an even–odd
difference. Requiring six readings in one trajectory would not by
itself demonstrate six-step memory.

## Within-founder challenges

Use all 32 horizontal shifts of the same quality map on the original
entry, with the original 32-tick clock and 14,400-tick horizon.
Offsets 0, 8, 16 and 24 were already exposed. Keep them separate from
the other 28. No new founders. Require identical entry state and
matching prior control frames. Compare the following at scoring only,
always charging for the true width and using factual updates.

- Intact, suppress the candidate, or keep only candidate rows.
- On candidate rows only, replace the output by that given by
  one through seven readings reconstructed from zero. Keep actual
  early ages. Also use a 30-unit constant balance for the true age
  (positive at odd ages and zero otherwise), a positive constant
  after the first observation, or the sign of the last difference
  at every age of at least two. Leave all other rows factual.
- On candidate rows only, flatten one observation at lag 2, 4 or 7
  to the next newer reading. Keep all other readings and the true
  private prefix fixed, including ages too short for the intervention.
  Check the registered lag-seven test by direct recurrence against
  the native history replay.

Every branch starts **before** selection in the high-pressure setting.
Record both losses and rescues, full physical outcomes, changed score
vectors and first changed action, occupied population, carrier counts,
and final state identity. Test whether a lag-seven perturbation ever
changes an action. This concerns actual use of older information.
A change in survival can also be produced by disruption or demographic
chance. Do not equate intervention sensitivity with economic benefit,
adaptive memory or lifetime learning. A surviving solution may depend
on initial placement or exploitation by a minority. Repeat in two CPU
builds. Publish only population tables and digests.
