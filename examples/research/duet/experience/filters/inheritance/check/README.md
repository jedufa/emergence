# Independent replay of inherited changes on the original field

The two entry copies with linked descendants at tick 72,000 had
**the same 52 allele values before the edit**. They were copy 1 of
agent 170316 and copy 0 of agent 171232, numbering from zero. The
first accounted for 70 linked copies at the end and the second for
897. These are counts of strands. Each agent can carry two.

The distinction between descent, unchanged sites and an unchanged
sequence matters. There were two copies of that original sequence at
entry and four copies of the resulting sequence immediately after
editing. **None of the 1,024 final strands matched that entire edited
sequence.** Yet 478 of 512 agents both expressed the ordered comparison
pair and retained an interval change and a companion change together
on at least one inherited strand.

We also checked a stricter, exploratory definition. Require unbroken
transmission of both cleared interval sites and the reversed gather
coefficient on the same strand, together with the agent's expression
of both oriented comparisons. This held in **354 agents**, including
214 with those three sites retained on both strands. Fifteen agents
expressed the comparisons and retained every introduced site on at
least one linked strand. This checks inheritance after deliberate
editing in one population. It gives no estimate of spontaneous
acquisition or of the independent fitness of either entry copy.

## What was independently checked

[The recorder](observe.cpp) uses the W32 host world, the alternate
implementation of opening eligibility and the same published edit
list. It does not import the primary C++ lineage code or use marks
in the world. It regenerates the source, then records lifecycle events,
both physical strands of every newborn, and five complete censuses.
After entry edits it advances each new circuit over its own recorded
history by ordinary steps.

[The verifier](verify.py) reconstructs the intended changes separately
from the actual pre-edit wiring. It reuses the Python counter and
mutation implementation in [trace.py](../../../origin_link/trace.py)
with the simulation seed set to 4082144908. For each birth it selects
the parental copies from the tick and child identity, predicts all
mutations and resizes, and checks every inherited base against the
recorder. It retains each edited site only while that same location
exists with its original introduced value, including zero. Once lost,
a mark cannot be recovered by mutation back to the same value.

* All 24 developmental and four challenge rows matched the primary
  panel, as did the opening and source hashes.
* Both strands of all 26,210 newborns matched, including those without
  final descendants. This covered 3,181,196 memory allele values.
* The verifier found 215,696 successful transmissions of marked sites
  and 2,177 losses, including 518 losses at truncated positions.
* All five primary trace rows matched, including counts of linked
  material and its overlap with the two comparisons. Separately, the
  living identities in each new census matched the event recording.
  Hidden values were reconstructed at each census.
  The longest surviving linked path at 72,000 had 106 transmissions.

The sequence comparison and stricter measures came after seeing the
primary result. The [receipt](receipt.json) retains these calculations,
the primary counts and hashes of the regenerated observations.

## Reproduce

From repository root, with C++20 g++ and Python 3.10+ on little-endian
Linux, run the following. The default uses temporary storage. Add
`--out NEW` to retain the observations or `--check DIR` to check a
saved recording without a new simulation.

```bash
python3 -BS examples/research/duet/experience/filters/inheritance/check/verify.py
```
