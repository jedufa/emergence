# Can an acquired switching rule survive a longer pause?

29 December 2026 · [Four-state study](../PLAN.md) · [State bounds](../theory/README.md)
· [Earlier fixed reversal](../../extra/README.md)

A four-state tracker can update its belief about a pause when pauses
last one tick. Simply feeding it repeated blank observations can undo
a correct prediction. The earlier experiments with mixed lengths had
a fixed rule across the whole population. Here each individual's
unknown rule can change during its lifetime.

Before examining a mixed-length run, use 512 fresh starts with IDs
9000000 through 9000511. Repeat the 65,536-tick warmup, duplicate
all residents into the same active and masked branches, preserve
ongoing lives and all losses as in the [noise design](../noise/PLAN.md).
Run a further 262,144 ticks. Both use a 1/16 rule change per interruption
and no unrelated sign changes. Each future gap lasts one, two, four
or five ticks, chosen uniformly. The one pending at the instant of
duplication, if any, lasts one tick. Apply a single hidden change
at the end. Use every blank as a normal costly decision. A child
starts without a pending gap. No extra clock or indication of the
end of the absence. Preserve uniform draws after 16,384, 65,536
and 262,144 additional ticks, plus final carrier counts. Use the same
random words for exogenous choices up to path divergence. No search
or reward for the test behavior during evolution.

## Questions

1. Can an exact once-per-interruption tracker arise? Count cells and
   assigned pools with behavior equivalent for every finite history
   to the six-state rule in the [theory](../theory/README.md), allowing
   either initial preference and either mode. Compare at every choice,
   including all intervening blanks. Predict at least one exact active
   resident at the end. If none pass, score the failure and look for
   less exact behavior separately. Four states cannot meet this rule.
2. On held-out interruptions of three, six or nine ticks, predict a
   paired increase with active access on scheduled first-return choices
   and more births in the active branch than its masked control. For
   each contrast require a positive direction and an exact two-sided
   paired sign probability below 0.025. Report the total net difference,
   including ties and all pre-branch extinctions. Compare energy among
   paired draws and report any occupancy change. Birth counts can reflect
   replacement. An increase alone does not establish useful learning.
3. At each unseen length also count the stricter repeated-history assay
   with 2, 3 and 4 gaps and both cue orders, requiring voluntary evidence
   in every block before each gap. Use the [prior paired definitions](../archive/REPEAT.md)
   with all gaps lengthened and an initial 64 energy. Test each length
   separately and all lengths jointly. Count all draws, including failed
   exact histories. Report copies of fixed competitors, the ordinary
   four-state and the six-state tracker as separate instrument checks.

Use 16 separately seeded tapes, both initial food signs and both
initial modes per tape. Use seed 52418803. Draw six warmup signed offers
then 48 gaps, each followed by four independent fair signed offers.
Change the gap rule without warning just before gaps 17 and 33. Choose
lengths independently, uniformly from 3, 6, 9. Use the trial battery
with the same charges and post-death accounting. Reset only at birth.
The comparator that reverses on every blank is distinct from one that
reverses once. Include both along with a simple adaptive control.
Store the response on the first return after each switch and the
following returns. These are new temporal exposures to two familiar
sensory signs. They do not test another sensory family.
