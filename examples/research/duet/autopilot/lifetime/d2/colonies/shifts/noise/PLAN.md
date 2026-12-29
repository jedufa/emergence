# Can evolution learn when a harmful meal should change its rule?

29 December 2026 · [Four-state study](../PLAN.md) · [Prediction from analytical controls](../theory/RATES.md) · [History experiments](../archive/BOUNDS.md)

The four-state tracker changes its hypothesis after every harmful
meal. Sometimes the paying scent changes **without a pause**. An
animal can learn the new scent and still make a worse prediction on
the next return. A candidate solution is to track the number of gaps
since the last harvest modulo two. This needs eight states in the
single-blank model. An animal could use a different solution.

## Fresh experiment

Start 512 unselected pools, 8000000 through 8000511. First let each
run the original four-state active slow-change ecology for 65,536
ticks. Preserve all losses. Duplicate every inherited row once, with
each duplicate initially pointing into the original four states.
No evaluation or choice of parents. Retain all living cells, energy,
age-independent private states, pending interruptions, personal signs
and rule modes through the change. Branch into four copies. Use the
same fresh exogenous random streams for all branches within pool.
World streams can diverge after choices differ. The chance of a rule
change remains 1/16 at each gap. Keep gaps of one blank after a signed
offer with probability 1/5. Begin with either no other changes or a
1/32 chance, independently before each signed offer, of reversing
the paying scent without changing the rule. Include the first offer
of a newborn. No extra observation of the cause or timing.

For each ecology activate the extra bit in one arm and mask it in
the other. Use identical eight-state genomes, 24 legal action bits
in eight threshold rows and 48 three-bit destinations, in all
branches. At 1/4 of births attempt one uniformly proposed bit edit
among 168 bits. Reject invalid action rows. Both arms pay identical
costs. This controls the proposed edits per birth, not the number
of effective edits or realized births. Preserve earlier fees,
reproduction, density dependence and reset at birth. No extra cost
for hardware. Follow an additional 524,288 ticks after the branch
or until extinction. Save snapshots after 16,384, 65,536, 262,144
and 524,288 additional ticks. Freeze a uniform draw per occupied
pool at each checkpoint. Preserve every final resident and failed
assignment. Log totals and random rank for earlier checkpoints.

## Predictions before opening these populations

1. Under noise, more assigned pools have more births with the extra
   bit active than the reverse at the last checkpoint. Compare
   differences in net births under noise and quiet within the
   same pool. Predict more positive than negative differences of
   differences. Test the two directions separately by exact
   two-sided paired sign probabilities below 0.025. Report
   extinction, crowding and early losses separately. Faster
   turnover at capacity can raise births without raising occupancy.
2. On held-out noisy lives, predict better first-return decisions by
   active than masked uniform draws in noisy evolution. Require
   strict improvement in more origins than declines, an exact
   two-sided sign probability below 0.05 and positive total net
   energy difference. Compare quietly evolved draws on the same
   challenges as a secondary control. No benefit can be credited
   to learning without interventions. Count absences with zero
   correct choices in the assigned yield. Compare net energy only
   among paired draws. Report survivor counts and deaths. Freeze
   test tapes and controls before scoring.
3. Separately search for exact equivalence to the eight-state parity
   policy, accepting either initial sign and initial mode, starting
   with no gaps counted. Predict at least one noisy active carrier.
   Record the uniform draw and all carriers by population separately.
   Also run the independent-change and ordinary paired probes on the
   draws. Include both third and fourth returns. No post hoc relaxation
   of the strict endpoints. Earlier pilot tapes and descendant traces
   remain separate evidence.

The question is whether a capacity that matters computationally now
helps in reproduction and on new lives. A hit under noise does not
demonstrate a general learning process. A failure to find parity
would not rule out more useful or less exact strategies.
