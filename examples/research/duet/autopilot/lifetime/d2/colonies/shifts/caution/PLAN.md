# Does one extra bit help distinguish bad meals from bad gap predictions?

29 December 2026 · [Noise design](../noise/PLAN.md) · [Physical assay](../noise/TRIALS.md) · [Earlier rates](../theory/RATES.md)

Use detached, manually specified controls only. No evolved genomes, scores,
selection, or tuning. All controls see only cue and private state, then
whether energy rose. No timestamps, quality on rest, raw energy, labels
or previous action input.

## One additional bit

The four-state switch gathers only the preferred sign, corrects the
preference and toggles the predicted gap rule after any harmful gather,
and rests on blanks, reversing preference there only if its rule says
to reverse. The new **pending** control sets a bit on any blank and
clears it after every gather. Start it clear. Correct the preference
after every harmful gather but toggle the rule only if that bit was set.
Thus a loss in uninterrupted feeding cannot revise the gap hypothesis.
Multiple gaps count as one. In contrast, the eight-state parity rival
allows changes after an odd number of gaps since the last meal or birth.

Run all four starting preference and rule guesses equally for switch,
pending and parity. Also run pending starting with the bit set, isolating
the effect of suppressing a loss before the very first gap or meal.
Include every fixed [trial rival](../trials/PLAN.md) with both starting
preferences where applicable, including the independent coin and always
gather on signed cues. Report strongest fixed scores separately for each
metric. No choosing a rival or an initial guess separately per life.

## Fresh matched exposures

Freeze two independent panels of 2,048 random tapes each, seeds
290611790 and 290612790. In each panel use Python Random streams with
offsets 0 through 3 for cue and length, rule changes, unrelated flips,
and coin respectively. Each tape has six fair independent signed cues,
then 48 single blanks each followed by a geometric number of fair signed
offers, minimum one, stopping chance 1/5 after each offer. Cross both
initial food signs and both gap rules on the same tape. Before applying
each gap toggle the rule with chance q. Before every signed cue including
the first flip the food sign independently with chance p. Reuse all
exogenous draws within each panel, including across rates and costs.
Run both panels with the same code and all choices frozen before reading
either. Do not reuse the population or voluntary trial seeds.

Primary rates are p = 1/32 and q = 1/16. Complete the cross of p in
{0, 1/32} with q in {0, 1/16, 1/2}. Predict a benefit of suppressing
irrelevant updates in noisy, slow worlds, no such ongoing benefit in
quiet worlds and no reliable first-return prediction under fair
resampling. Leave the direction against parity open.

Start energy at 64. Every tick costs one and gathering costs one more.
Food adds eight or removes eight. Charge the lethal payment, including
overshoot. Death at zero or below ends the life. Count later scheduled
choices as missed. No energy cap, birth, replacement, age limit or
mutation. Test both free memory and charging the additional bit 1/8
per live tick including blanks and the lethal choice. Apply this fee
before the rise and death checks. Price both eight-state rivals alike.
Compare against the free switch and also a switch paying for an unused
bit. This is hypothetical accounting. No additional write fee.

## Frozen tests and attribution

Per random tape average over all four worlds and all four starting
guesses, counting all assignments. The two primary endpoints are
total net energy and correct first decisions after a gap out of all
48 scheduled returns, with free memory at the primary rates. Require
pending to exceed switch in aggregate and win more tapes than it loses
by an exact two-sided paired sign test below 0.025 for each endpoint,
separately in **both** panels. Keep ties in the accounting. The test
concerns the direction of discordant tapes. Report effect sizes and
all other contrasts descriptively, including every cost and rate, the
sensitivity to birth initialization, survival and missed opportunities.
The random tape is the unit, never an individual guess or decision.

On the free pending path isolate the first surviving harmful meal of
each type per life. Distinguish zero gaps before the first meal, zero
since a prior meal, a positive even count and an odd count, counting
gaps since birth when necessary. In a separate copy invert only the
decision to update the rule. Hold the corrected preference and pending
bit fixed. Compare next-return actions and immediate energy payments on
the same exposure. Count no subsequent gap and deaths before that return.
Report benefits and harms. The paths agree until the next gap because
the bit clears on a meal and blocks further intervening rule changes.
These local effects cannot be added to estimate lifetime benefit.
Check the full physical accounts and cross-check a small sample against
the existing C++ evaluator without hardware prices. Do not equate any
win with evolution, general learning, optimality or a population result.
