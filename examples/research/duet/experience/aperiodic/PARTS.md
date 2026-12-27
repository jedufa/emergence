# Which part of the inherited circuit carries the preference?

This is a secondary assay of the same selected origin as the
[whole-pair transfer](TRANSFER_RESULTS.md). The earlier results are
known. We fix this decomposition before observing any mixed circuits.
There is no second independent origin here. These are private decisions
only. No mixed chromosome is introduced into an evolving world.

Replay both histories of seed 3810240179 to tick 57,600. Require exact
agreement with the previous full-population [standardized assay](GARDEN.md).
Call one-step exposure A and two-step exposure B. Keep the 48 standardized
contexts, four signed harvest pairs and the fixed prepared native weights.
Use only the six-unit ordered controller in that assay. Reconstruct working
state afresh. For each circuit separate the task of processing balances
from assigning action scores.

* **Hidden** provides the expressed input weights, ordered links and
  synchronous updates. It emits the signs of its unit states.
* **Motor** provides the seven expressed output weights of each unit,
  used with the same gain of 96.

## Equal width

For each expressed width from zero through six, retain the smaller of the
two source counts from each population. Select once by deterministic
Fisher–Yates shuffle within source and width. Thus each source contributes
the same number at each width. Report counts and the intact preference
before and after this selection. Use the same retained sets throughout.
Balance width to avoid giving either donor set more output coordinates.
Corresponding unit indices may still implement different functions.

For each of four permutations shuffle motor donors within source and
width. Every retained donor supplies exactly one set of motor coefficients
per condition. Pair each receiver's hidden circuit with a motor readout
from the same source and with a readout from the opposing source. Reuse
the same shuffled donor order for both hidden populations. No hidden unit
or link is borrowed from the motor donor. Use stream 0x71d2a3 with key
{3810240179, 1} and distinct addresses for the selection and reshuffles.

## Measurements

Let R be the gathering fraction on gain then loss minus that on loss
then gain. With hidden source first, record AA, AB, BA and BB in each
shuffle. Compute these descriptive contrasts.

* Hidden contribution = ((BA − AA) + (BB − AB)) / 2.
* Motor contribution = ((AB − AA) + (BB − BA)) / 2.
* Interaction = BB − BA − AB + AA.

The first two sum to BB − AA. These are contrasts among shuffled
circuits. Do not treat them as percentages explaining intact performance.
Call a sign transferable by the hidden component only if AA and AB
are negative and BA and BB positive in every shuffle. Call it transferable
by motor weights only if AA and BA are negative and AB and BB positive
in every shuffle. Otherwise report no complete sign transfer by either
component. In particular, a failed within-source shuffle can reveal
dependence on the original coupling.

Separately, hold the more recent harvest fixed and reverse the earlier
one, then hold the earlier fixed and reverse the recent. Count how often
at least one unit changes its output sign before motor weights are applied.
This bounds whether a change could affect a native decision through the
extra circuit. It does not show the actual motor weights use it. Average
over retained controllers, the six ending energies and both values of
the held harvest. The eight site contexts do not change these signs.
Compute no p values or population prevalence from these private probes.
