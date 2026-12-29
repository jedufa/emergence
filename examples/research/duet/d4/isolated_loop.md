# Does an older energy observation pay in isolation?

Exploratory follow-up on the [selected survivor](residual.md) and its
[alternating private state](alternation.md). One origin, chosen after
observing survival. The question is whether inherited controllers from the
late population benefit in clean individual trials on unfamiliar layouts.
No additional founders. No selection among the new trials.

## Starting material and fixtures

Use the intact endpoint at offset 16 of 1140564972 at tick 72,000. Verify
the terminal frame and prior file against the residual ledger. Require
all 469 living donors to have the described two direct positive inputs,
negative self-edges, no cross-inputs and positive joint gather-minus-rest
weight. Stop on mismatch. Sample the first 16 living donors by ascending
SHA-256 of `d4/isolated-loop/v1/donor/seed/uid`, breaking ties numerically.
Choose four starts without replacement by the corresponding
`d4/isolated-loop/v1/site/seed/site` ranking of all sites. Replace the last
two fields with decimal numbers. Pair sites in order with native slots 4–7.

Re-express both inherited strands, policy and traits in separate fresh W32
fixtures with the original seed. Discard acquired state, age, ecological
traces, mates and neighbors. Start with energy 30, health 100, age and
private state zero. No births or mutation. Use ordinary unpooled fees for
the true width on every arm. Run 192 ticks or until death, with slower
renewal, pressure 384 and no growth seasons. Three withheld permutations
of the 1,024 site addresses use field 1325474834 and shuffle streams
`0xd4000021`, `0xd4000022`, `0xd4000023`. Preserve the original ranks,
ring and high-pressure hazard count. All clocks start on the same rank
assignment per map, at the residual challenge phase (57,600 divided by
eight ring steps). Hold quality fixed or advance one step every 4, 8, 16
or 32 ticks. This matches initial exposure, not each actor's subsequent
meals or the fraction of a cycle encountered.

## Scoring and controls

For each donor, site, map and clock compare ten copies. Retain all factual
private updates, native observations, choices, physical costs and ties.
Alter only the private contribution at scoring, on **both** rows together.
This tests the joint signal, including any opposing motor contributions.

- Intact or zero private contribution.
- Reconstruct one, two, three or six actual readings from zero, limited by
  true age. Also use a constant energy history of 30 for the true age.
  This last control retains an age-parity signal without the fluctuations.
- Flatten lag 2, 6 or 7 alone to the next newer reading, keeping the real
  earlier prefix and every other reading. Lag 1 is the latest completed
  update. Leave ineligible early ages unchanged. Apply the substitution
  anew on each eligible decision. A short controller may still use a long
  history via self-feedback.

On the intact trajectory also compare native winners at the identical
state under each lag substitution, retaining changed readings, private
scores, actions, gathering gained and gathering lost. These probes are
read-only. Score effects on the physical branches can accumulate through
different opportunities. A one-observation substitution disrupts the
alternating sum. Sensitivity alone cannot establish prediction.

## Outcomes and checks

Primary comparisons at 32 ticks per step are intact versus lag-seven
flattening and intact versus six readings. Compare with two readings,
parity, zero and the other arms and rates. Report survivors and total
living energy at 192 ticks (zero on death), paired wins and losses in
each, positive terminal gain, signed ledgers, costs, hazards, movement,
gathering and first decision differences. Keep maps separate as well as
combined. Gains restricted to one placement or erased by shorter controls
weaken the case for sustained memory. A positive or negative effect is
conditional on these selected genomes. The copies are dependent, and
neither this comparison nor a population rescue demonstrates learning.

Check actual fees, uptake, movement, survival and hazards independently.
Verify the alternating recurrence and lag probes against native history
replay. Require identical private tapes in two serial CPU builds, at most
3,686,400 decisions across them. No GPU. Only aggregate tables by map,
clock and arm, summary and checksums are public. Keep all individual
records outside the checkout.

```sh
python3 -BS -m examples.research.duet.d4.isolated_loop ../private/t2/residual ../private/t2/iso/full
python3 -BS -m examples.research.duet.d4.isolated_loop --verify ../private/t2/iso/full/aggregate
```
