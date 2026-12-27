# Foraging without a warning

**94 of 96** starting populations yielded a surviving transfer when each agent could observe the sign of its own last change in energy. **0 of 96** survived with this input muted. Suppressing feedback only on actual food intake also gave zero survivors. The same 94 survived without recurrent connections. One transition of feedback carried most of the benefit in this experiment.

The sensor reports a rise, no change or a fall after action and reproduction. It has no direct access to the environment's hidden risk state, whether food was gathered, or why energy changed. A mating payment can also register as a fall. The investigators supplied that comparison, a recurrent architecture and an energy-sensitive starting policy. Evolution chose the coefficients that translate the observation into future action. The circuit has no external warning signs and does not change its weights during an individual's life.

## From failed trials to a fresh test

The first screen used four starts, five persistence lengths and two circuit mutation rates. All 40 training cases died by the end of the final stage. Local risk ended at 50% after four jumps of 12.5 percentage points. The follow-up repeated the same four starts across eight conditions with smaller jumps. Its 32 recipient trials per risk level yielded 32, 30, 27, 22, 18, 13, 5 and 2 successes as risk rose from 288 through 512 per 1,024 in steps of 32. The eight-tick environment with circuit mutation 8/1,024 preserved all four starts at 384, and two even at 512. These are development results. They motivated the [protocol](PLAN.md) committed at [fcefc80](https://github.com/jedufa/emergence/commit/fcefc80991b3d7cd17278acf3e0c93b6c3470c22).

Each of 96 independent sources evolved for 14,400 ticks. Every site had a random initial phase and was assigned a new hidden risk outcome every eight ticks. Repeated gathering at a site is useful after a gain and dangerous after a loss until that site changes. The controller had no indication of the phase. The first four stages retained all 96 sources. The next retained 95 and the final one 94. Each fresh recipient sampled the source's native and circuit genes together. An extinct source gave a standard founder population. All founders started with empty memory. A recipient had 3,600 ticks at 37.5% risk. New mutation was off unless stated. All rows include every start.

| Test | Living / 96 | Mean breeding children | Harmful share of nonempty gathers |
| --- | ---: | ---: | ---: |
| Real energy change | 94 | 16,205 | 18.9% |
| Zero input | 0 | 970 | 42.4% |
| Reverse sign | 0 | 445 | 55.5% |
| Randomize nonzero signs | 0 | 1,326 | 37.9% |
| Delay the change one more tick | 94 | 16,973 | 22.1% |
| Cut recurrence, last change available | 94 | 16,187 | 19.2% |
| Keep feedback only on nonempty gathers | 94 | 16,298 | 18.9% |
| Suppress feedback only on nonempty gathers | 0 | 977 | 41.6% |
| Independent site risk every tick | 0 | 787 | 37.5% |
| Four-tick blocks | 94 | 16,170 | 20.8% |
| Four ticks, zero input | 0 | 1,013 | 40.2% |
| Sixteen-tick blocks | 94 | 16,965 | 19.1% |
| Sixteen ticks, zero input | 0 | 1,200 | 41.9% |
| Ordinary waste clearance | 0 | 1,136 | 23.2% |
| Both mutation sources continuing | 94 | 17,133 | 20.4% |
| Both continuing, zero input | 0 | 946 | 42.4% |
| Increase risk to 50% | 23 | 6,527 | 26.6% |

All 94 primary survivors ended at the 512-agent cap. Each yielded at least 15,827 distinct recipient-born individuals that became parents. The harmful fraction pools gathers. Origins with more gathers have larger weights. Across the intact hosts the agents occupied harmful sites at 37.3% of decisions. Only 18.8% of gather attempts were there. The independence intervention removed temporal predictability while also changing the course of the environment. The two natural-duration changes above are tests of transfer. They do not prove a general capacity to learn novel timing.

## What an individual does

Following a rise in energy, agents chose gather at 87.3% of decisions. After a fall, they did so at 3.7%. After no change, the rate was 8.9%. Those pooled differences mix energy level, health, recent action, location and survival. To isolate the input, we reconstructed action scores at 9,161,224 decisions sampled every nineteenth tick after the native site update. Every factual action matched. At 1,908,086 cases the same agent had just collected nonempty food and experienced a nonzero change.

Hold the current native state and previous hidden state fixed. Recompute the decision twice with just the sign of the preceding change flipped. The agent chose gather only after a rise in 1,584,036 cases, only after a fall in 1,180, in both in 87,752, and in neither in 235,118. This is a net **82.96 percentage points** pooled, or **81.31 points** weighting origins equally. Even the two fallback hosts contributed measured cases. Controlled readings need not represent physically possible histories. This demonstrates causal use of the last observation on actual encountered states. It does not show that the agent represents the environment's state.

## Planned paired effects

Each interval uses 20,000 common resamples of the 96 origins and two-sided Bonferroni tails across 11 effects. A positive estimate favors the first condition.

| Difference | Mean | Family interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| Intact survival above 50% | +47.9 pp | 42.7 to 50.0 | 94 / 0 / 2 |
| Survival vs zero input | +97.9 pp | 92.7 to 100 | 94 / 2 / 0 |
| Breeders vs better of reversal and randomization | +14,880 | 14,065 to 15,288 | 94 / 2 / 0 |
| Live action response | +81.3 pp | 76.6 to 84.3 | 94 / 2 / 0 |
| Breeders vs removing food feedback | +15,228 | 14,407 to 15,631 | 94 / 2 / 0 |
| Breeders vs last change only | +19 | −61 to 102 | 47 / 2 / 47 |
| Breeders vs one extra tick of delay | −768 | −887 to −610 | 1 / 2 / 93 |
| Survival vs independent site risk | +97.9 pp | 92.7 to 100 | 94 / 2 / 0 |
| Breeders vs zero input, four-tick blocks | +15,157 | 14,329 to 15,563 | 94 / 2 / 0 |
| Breeders vs zero input, sixteen-tick blocks | +15,765 | 14,903 to 16,214 | 94 / 2 / 0 |
| Breeders vs zero input, mutation continuing | +16,188 | 15,303 to 16,655 | 96 / 0 / 0 |

All four dependence criteria passed, as did transfer to both new durations. Additional value from older memory remained inconclusive. The effect of one extra tick of delay went in the opposite direction from the hypothesis.

## Why look beyond births?

The delayed hosts produced 768 more breeding children per origin while **all 94 surviving pairs had lower net harvest**. In the delayed hosts, mean net harvest fell from 1,346,881 to 1,200,847 energy units. The count excludes metabolism and reproductive payments. Their mean total births rose from 20,422 to 20,851. Paired terminal populations were identical, so the 429 additional births on average exactly matched additional deaths. Increased turnover can lift a count of breeding individuals even when intake deteriorates.

Three separate checks follow from these results. The [transport comparison](TRANSPORT.md) asks what survives once the extra sink disappears. The [level-only protocol](level/PLAN.md) removes the supplied comparison between energy readings. The [reciprocal invasion](invasion/PLAN.md) asks whether delayed reaction can spread when it starts rare. These address distinct questions about ecology, computation and selection.
