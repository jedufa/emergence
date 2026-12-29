# Should one disappointing harvest erase a preference?

29 December 2026 · [Earlier binary rule](../bit/README.md) ·
[Physical test](../noisy/PLAN.md)

The one-bit winner reverses its entire preference after a loss.
Can more levels of an acquired scent weight improve decisions when
an individual harvest sometimes contradicts the local relationship?
Test this question independently of native selection.

## Available information

Use a fair independent sign on every offer. A hidden target starts
equally likely in either direction and reverses twice unannounced.
The cue matching the target pays, except for an independent chance
of flipping the result. Pay one unit every offer and an additional
one to gather. Good and bad intake are +6 and −6. No death or caps.
Count all costs and losses, with no price on extra storage. Selection
sees only the expected total net energy.

The single acquired number w starts at +1. It can take magnitudes
1 through K and either sign. Gather exactly when w times the cue
is positive. Leave it unchanged at rest. After gathering set w to
its old sign times an inherited table entry indexed by the old
magnitude and the sign of settled energy change. List loss then
gain at each increasing magnitude. No sign of the hidden target,
noise flag, tick, elapsed age or warning enters the rule. The form
supplies conditional action, symmetry and a write on sampling.
This is a finite controller. Describing the same state as a weight
or a register does not distinguish physical mechanisms.

## Exact selection and tests

Use three phases of 32 offers and flip probability 1/8 for selection.
Exhaust all (2K)^(2K) tables at K = 1, 2 and 3. Break ties in
lexicographic order over signed entries −K through −1 then +1
through +K. Freeze these three tables before any native testing.
Also optimize the unrestricted 4,096 two-state codes of the
[binary ledger](../bit/PLAN.md) on this same distribution. Use
exact integer arithmetic to compare. Require independent playback
of each winner, averaging over cue, initial target and harvest noise.

Predict the best K = 2 exceeds the best unrestricted two-state rule
and that K = 3 offers less additional energy than the first increase
in capacity. Ties fail the first prediction. Compare with a simple
counter that moves one step toward the evidence on a gather, skipping
zero and saturating at ±K. Also collapse the magnitude to one after
each decision and measure the same code without persistent strength.

Keep the selected tables unchanged and cross phase lengths 8, 16, 20,
32 and 64 with flip probabilities 0, 1/16, 1/8, 1/4 and 1/2. Score
net energy, latent sign accuracy and the first 16 choices after each
reversal, using the whole phase if shorter. Include the per-offer
budget for the additional state relative to the trained two-state
benchmark. Keep this statistical law separate from the burst and
balanced schedules in the [physical test](../noisy/PLAN.md).
