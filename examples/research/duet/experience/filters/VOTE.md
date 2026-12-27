# Does the companion vote change survival?

We have seen [alternative-field survival](FIELD_RESULTS.md) and
[the diagnostic contrasts](DIAGNOSIS.md). At rank 6 most C−A carriers
also have an A−B output. At rank 7 most have a B−A output instead.
This exploratory test asks whether the direction or presence of that
companion contributes to the difference. We expect reversing the vote
to hurt rank 6 and possibly help rank 7. We have not run these treatments.

Replay the two original S2400 populations at ranks 6 and 7, seeds
4086305674 and 4082144908. Require the original opening digest,
57,600 snapshot and source measurements to match. From that entry
use the original challenge key and all eight alternative food keys
in [FIELDS.md](FIELDS.md). Keep clocks, environment law, risk, costs,
mutation and challenge horizon unchanged. Use separate copies for all
three treatments on every population and field.

* Reproduce the intact trajectory, requiring the original observations.
* In carriers of an exact oriented C−A output, evaluate all outputs
  matching A−B or B−A with A replaced by B at scoring only.
* In the same class of carriers, instead negate the actual clipped
  values used to score every A−B or B−A output.

Use the signed impulse rule from the forecast for classification.
Reclassify at each birth. Require three actual readings before either
intervention. Preserve the C−A term, all unrelated memory terms, the
true stored history and native scores. A changed output can affect
all seven actions. Verify the starting classifications independently.
Count exposed decisions and changes in memory scores. Record survival,
end population and elapsed challenge ticks including all failures.
Retain all 54 continuations and describe paired changes by seed and
field. These are selected populations with repeated common fields.
No significance test, new origin or fitted rule.
