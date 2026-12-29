# Does remembering still help if the world moves during silence?

29 December 2026 · Independent calculation after the main study

**The original energy result holds. The apparent survival cost in a
small sample reverses.** When the rule stands still during empty
ticks, both controllers gain energy and are slightly more likely
to survive if they retain their stronger memory. Letting the rule
switch during the pause at the same rate as during feeding turns
both advantages into losses.

## A correction to the interpretation of individual survival

In the original 4,096 nonreproducing lives at seed 49170512,
retaining the stronger state changed the number alive by −35
and −10. A separate implementation reproduces those counts,
the wins, losses, ties and net-energy differences exactly.
These observations describe that sample. Do not infer a general
survival cost from it.

Using the same two controllers, the same physics and probability
propagation over all possible 192-offer histories, the expected
effects of retention minus resetting are as follows.

| Population | Switch probability per blank | Mean energy change | Survival change in percentage points |
| --- | ---: | ---: | ---: |
| 12000095 | 0 | +7.992 | +0.354 |
| 12100096 | 0 | +8.796 | +0.494 |
| 12000095 | 1/32 | −4.140 | −0.859 |
| 12100096 | 1/32 | −2.220 | −0.430 |

We also simulated 65,536 new schedule pairs per controller in
each setting at seed 49190512. Both controllers share tapes within
each condition. With no change during a blank, retention produced
177 and 277 additional survivors. With a one-in-32 switch per blank,
it produced 523 and 307 fewer survivors. Mean energy differences
were +7.774, +8.581, −4.362 and −2.495 respectively. The sign of
the earlier finite-sample survival difference was a poor guide
to its expectation. The paired population experiments in the
main study address a different outcome, survival of a family
with reproduction and mutation.

## Survival and energy disagree near the boundary

Maintain a 1/32 switch chance before every food offer and a
1/8 chance of an inverted payment. Vary only the chance of
an underlying change during each empty tick. The numerical
zero crossings in the selected interval differ by outcome.

| Population | Survival crossing | Energy crossing |
| --- | ---: | ---: |
| 12000095 | 1.00% | 1.89% |
| 12100096 | 1.74% | 2.36% |

These are chances per empty tick. The interval between the two
numbers in each row is particularly interesting. A longer memory
can increase mean income while reducing survival. Bisection
locates sign changes. It does not prove a unique root or an
optimal policy. These thresholds apply to these two selected
tables, this schedule and the chosen intervention. No population
was evolved under the new blank rule in this calculation.

For a separate control, hold the average probability of a rule
difference between adjacent signed offers at 1/32. If the blank
hazard is h, the mean retained sign correlation through pauses
is 0.8 plus 0.04 times the sum of (1−2h) to powers 1 through 5.
Choose the signed hazard so that multiplying that correlation by
one minus twice the signed hazard yields 15/16. This changes
the timing of uncertainty and retains the mean one-step hazard.
It does not equate every conditional experience. At 5% risk per
empty tick both survival effects are negative. The first energy
effect is −1.61 and the second is +0.58. At 6% all four effects
are negative. Moving the hazard matters even at the same mean
rate. The crossing locations shift with the control.

## How to verify

Run `node analysis.js > regenerated.json` in this directory.
Compare with `results.json` using ordinary numeric tolerance.
No third-party packages are needed. The script checks the earlier
independent results recorded in `checks.json`, repeats the two
simulation samples, tests no-delay controls and locates the
reported sign changes. The first calculation in `protocol.json`
omits death. The second explicitly includes it. The survival
prediction based on the 4,096 observations failed. The crossover
locations here use the second calculation. The fine-grained scan
without death is retained separately under `long_run`. It also
covers 192 offers. It is not a stationary population result.

The two original controller strings are in `inputs.json` and
the main study's `richer/hold.json`. The table's first eight digits
specify gather masks. Each state's next six digits give its two
destinations for each of A, empty and B, ordered by no gain then
gain. In the high state only, the empty no-gain destination becomes
either that state or state zero. The first unedited table resets,
the second retains. Both decline empty ticks on all reachable paths.

The calculation starts at 64 energy, state zero and equal prior.
On a signed tick branch over the hidden switch, cue, and error.
Gathering pays +9 or −10. Refusal costs one. After each signed
offer except the last, branch into no pause with probability 0.8
or each of one through five blanks with probability 0.04.
During a blank, both controllers refuse and the true sign may flip.
Track mass by energy, private row and hidden sign. Remove mass at
energy zero or below, keeping the terminal loss. Check every
history distribution against conservation of probability and
energy, including lethal overshoot. This is exhaustive propagation
up to floating-point rounding under independent random draws.

This supplement is independent of the deployed gateway. It adds
no new founder allocations, does not alter the original 61-commit
branch and uses only selected controllers from that branch.
