# Does the specific row that made the first harvest matter?

Exploratory follow-up to the [readout experiment](../gate/PLAN.md).
In its first three panels, suppressing state readout only *after* a
signed harvest improved survival. That switch always returned to
row zero. Here we separate stability of the readout from how a row
is chosen, and separate a common genetic address across generations
from an independently assigned address for each life.

## Fixed design

Use the same 64 assigned origins in each 1155 panel (a, b, x) for
exploration. Before inspecting new outcomes freeze the same design
on the three 5511 rotations as a confirmation on reused origins,
with no tuning. Ordinary ERG survival totals and earlier timing
interventions are known. D4 off remains a separate descriptive
comparison. Use all worlds, including extinctions.

Until and including the first signed harvest, every arm uses the
actual private state for readout. Food on blank ticks and spoiled
meals count too. After that action, supply one of the following
row indices to the readout for the rest of the individual's life.

- **Harvest** uses the row in force when the first harvest was made.
- **Next** uses the row reached immediately after that harvest.
- **Blind** uses a fixed nonzero row assigned separately per life.
- **Shared** uses a fixed nonzero row common to all lives in an origin.
- **Zero** uses row zero, the earlier study's early-only arm.
- **Active** retains normal dynamic readout for comparison.

The blind controls use the public counter generator with key
(origin, 1), separate domain 0xd2f17e01, subject equal to UID for
blind and zero for shared, and operation and draw both zero.
Use one plus the high 32 bits of seven times that unsigned draw.
The indices are therefore fixed by origin and ID alone, apart from
any harvest, cue, genome, row score or outcome. They cannot consume
an existing random stream. Nonzero rows distinguish these controls
from the special initial address. Chance agreement with harvest or
next is possible. Row identity means a fixed input to the readout,
not a fixed action. The cue still varies. The table still updates
the true private state throughout the life. Reset every child.
Do not seed a controller or change the engine, native ERG inputs,
budgets, cost, mutation, mating or inherited alleles.

## Checks and predictions

Verify the six ordinary terminal digest and aggregate comparisons.
For each panel require exact active endpoints and reproduce the
zero arm against the previous diagnostic before opening new arms.
Use a separate disposable CPU build. Record per-world fates, exposure,
the number of times the chosen row agrees with the harvest row,
and counts of lives making a choice after exposure.

In each D4 field the primary prediction is that harvest beats both next and
blind by at least seven surviving worlds out of 64, a descriptive
ten percentage point threshold. The secondary prediction is that
shared beats blind and active. Compare harvest to zero separately.
Report paired wins, losses and ties for every comparison, preserving
the fields and rotations. Distinguish any failure of the threshold
from evidence of harm. A shared address can help through selection
over generations. A row selected on harvest can be associated with
an individual's ability to gather, even if the food was spoiled.
Neither contrast alone demonstrates learning, net personal benefit
or a naturally discovered gate.
