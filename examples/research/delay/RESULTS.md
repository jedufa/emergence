# How two units came to remember the right sign

## Finding

W32 can evolve a heritable response to a sign two ticks in the past while receiving a new random sign every tick. In this experiment a useful response required connectivity between units. The population evidence, action probes and a change of environment support that interpretation. Ecology determined whether a population lasted long enough to acquire and maintain the response.

The experiment supplies two recurrent units, a native foraging policy, a new sign channel and a payoff tied to a two-tick delay. All 40 added alleles start at zero. There is no supplied circuit solution, remembered site, episode gate, timed veto or reward for classifying a sign. Native energy, food, age and other ordinary features remain. The timing rule is specific to this environment. This result does not establish general intelligence, learning during a lifetime, evolution of the architecture from nothing or open-ended emergence.

## Development search

Thirteen CPU screens evaluated 3,320 training inputs and 9,540 dependent test rows. The screens reuse seeds across settings. They were used to choose a condition and have no confirmatory status.

In the first screen, none of 144 evolving inputs survived the harder test. A supplied circuit survived in 49 of 72 inputs. Raising the founder energy threshold did not rescue the second screen. Wider networks, initially hidden variation, clustered mutations and staged hazards sometimes produced successes. The most consistent change came from inspecting the waste balance.

Under ordinary W32 rules, each site loses up to one unit of waste per tick. An occupant adds one and gathering adds the amount taken. Continuous occupancy can therefore leave a site carrying all of its harvesting waste. Growth loses one unit for every 32 accumulated units of waste. This makes reproductive turnover and the ability to keep feeding dependent on the rate at which sites are vacated and recover. Reducing preexisting waste by one additional unit each tick gave populations more time and resources to evolve.

At 12.5% marginal training risk, the cleanup screen used ten origins and two mutation rates. With ordinary cleanup none of 20 evolving inputs reached the challenge alive. With extra removal every eight, four, two or one tick, respectively, 0, 1, 9 and 20 survived the challenge. All 20 matched extra-removal runs failed after cutting recurrence, as did all 20 given unrelated signals. The transfer pilot on eight other origins found that moving controllers to ordinary environments too early could fail even when source worlds prospered.

## Locked test

The [decision rule and code](PLAN.md) were committed at `ec675bb544ef5fb1dec3e4b030852cbbf0d756b6` before using 128 fresh origins. Half used each sign convention. All arms retain every start, including extinctions. The independent unit is the paired origin, not one row or agent. The 7,808 rows include repeated observations and pre-test snapshots.

Training used 3,600 ticks with extra removal every tick. An unfavorable sign predicted spoiled food with probability 1/4. The following 1,800 ticks made it certain, giving 50% marginal spoilage. Both period lengths exceed the maximum W32 lifetime of 511 ticks. **125 of 128** intact populations survived, versus **0** after cutting recurrence and **0** with unrelated signs. Ordinary cleanup throughout and full exposure from the first tick each left no living populations by the end of training. With new circuit mutations still enabled during the hard phase, 124 survived. They can succeed without an engineered mutation cutoff.

Pooled over realized intakes, 9.1% of the food taken by intact agents in the hard phase was spoiled, compared with 49.1% after cutting feedback. This is a consumption-weighted diagnostic. It does not replace the origin-level analysis.

All nine prespecified effects were positive under the combined rule. Bounds below are two-sided Bonferroni-adjusted percentile intervals from 20,000 paired resamples for a 95% family. Counts refer to distinct window-born children that became parents before the window closed. All effects also had the expected mean direction within each sign convention.

| Effect | Mean | Family interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| Source survival with extra cleanup minus ordinary | +97.7 pp | +93.0 to +100.0 | 125 / 3 / 0 |
| Source breeding children vs feedback cut | +7,577 | +7,242 to +7,794 | 128 / 0 / 0 |
| Same vs unrelated input | +7,584 | +7,248 to +7,802 | 128 / 0 / 0 |
| Early recipient two-tick action response vs noise training | +23.9 pp | +21.0 to +26.9 | 126 / 0 / 2 |
| Late two-tick response vs strongest absolute adjacent response | +71.0 pp | +64.6 to +76.6 | 122 / 3 / 3 |
| Late transfer breeding children vs feedback cut | +3,687 | +3,111 to +4,243 | 125 / 3 / 0 |
| Same vs better of one- and three-tick forecasts | +3,700 | +3,123 to +4,263 | 125 / 3 / 0 |
| Late vs early transfer | +2,904 | +2,251 to +3,513 | 121 / 0 / 7 |
| Late transfer vs cut with all new mutation disabled | +3,963 | +3,447 to +4,478 | 125 / 3 / 0 |

## Does the behavior travel?

Every recipient has a new world, fresh native founders, no stored sign or hidden state, and ordinary cleanup unless specified. The only inherited material from the source is the sampled pair of network chromosomes. No donor selection uses a score. Three failed late source populations contribute blank networks in the matched recipient.

| New population after 1,800 ticks | Surviving out of 128 | Mean breeding children |
| --- | ---: | ---: |
| Blank readout | 0 | 636 |
| Early transfer | 10 | 1,161 |
| Late transfer | 75 | 4,065 |
| Late with feedback cut | 0 | 379 |
| Late with unrelated signs | 0 | 323 |
| Late with one-tick lead | 0 | 331 |
| Late with three-tick lead | 0 | 336 |
| Late with no new mutations | 87 | 4,346 |
| Same with feedback cut | 0 | 383 |
| Donors that kept mutating under challenge | 80 | 3,984 |
| Late with extra cleanup also in the recipient | 125 | 6,847 |

Early transfer with a one-tick lead actually kept 29 populations alive, versus 10 at the target delay. Late selection changed that ordering. In the zero-experience probes, changing only the sign two ticks back from unfavorable to favorable increased the average probability of gathering by 25.0 percentage points at early transfer and 81.8 at late transfer. Late responses to signs one and three ticks back were −7.1 and −1.3 points. Cutting recurrence made the two-tick response exactly zero. The probe averages equally over histories and energy values. It measures potential decisions independently of survival.

The weaker early stage is helpful but not uniquely necessary. Donors trained on unrelated signs and then given truthful signs at full exposure produced 42 surviving late recipient populations. Donors first raised with no spoilage produced 33. Those controls can select on standing variation during the hard phase. The measured result concerns differences in reliability and timing, with considerable variation among origins.

## A circuit found in the population

The wiring replay matched the recorded population counters at both observations in every origin. The census includes 129,536 living-agent records. The strict test found 8,067 of 65,536 agents with correct two-tick separation at the early endpoint and 41,657 of 64,000 at the late endpoint. At the late snapshot 122 populations contained at least one such circuit. Separation is a sufficient condition for distinguishing the old signs in the gather-minus-rest score. Other actions or competing native inputs can still change which action wins.

For a concrete example take the most frequent strictly correct expressed coefficient vector at the late endpoint of the first origin, 450000011. It occurred in 78 of 512 agents. This is a selected illustration. The largest group overall in that origin, 155 agents, failed the strict test. Let x(t) be the current sign. This circuit has the following rules.

- Unit 0 stores sign(2 × x(t)) for the next tick.
- Unit 1 stores sign(−4 × unit 0) for the next tick.
- The additional gather-minus-rest score is 96 × (−2 × unit 0 − 6 × unit 1).

Thus at decision time unit 0 holds the one-tick sign and unit 1 holds the negation of the two-tick sign. For the four equally possible histories, the learned contribution is as follows.

| Sign two ticks ago | Sign one tick ago | Gather minus rest contribution |
| --- | --- | ---: |
| Bad | Bad | −384 |
| Bad | Good | −768 |
| Good | Bad | +768 |
| Good | Good | +384 |

The more recent sign changes the strength but cannot flip the direction of this additional contribution. The native policy still scores all seven actions.

## Exploratory mechanism checks

A separate 48-origin experiment removed the native waste feature from action scoring without changing how physical waste affects food growth. Both with and without that sensor, 48 of 48 populations survived training under extra cleanup and none survived with ordinary cleanup. The direct waste sensor is unnecessary for the rescue. Resource levels and other indirect cues remain available.

After the same extra-cleanup training with the sensor enabled, we tested which connections were necessary for continued reproduction.

| Connections during the hard test | Surviving out of 48 | Mean breeding children |
| --- | ---: | ---: |
| Intact | 48 | 8,039 |
| Remove both self-connections | 48 | 8,036 |
| Remove both cross-connections | 1 | 536 |

The intervention sets both copies of the indicated weights to zero before the hard test. Circuit mutation is off. Existing hidden states carry through the intervention. This isolates the importance of links between units in this experiment.

## Can the extra cleanup stop?

A separate 64-origin stress test retained both circuit and ordinary mutation throughout. After 3,600 training and 1,800 challenging ticks, 62 populations remained. Each was copied into matched continuations. All 64 starts remain in the denominator.

| Cleanup after the shared challenge | +1,800 ticks | +3,600 | +7,200 | Mean breeding children by +7,200 |
| --- | ---: | ---: | ---: | ---: |
| One extra unit every tick | 62 | 62 | 62 | 30,416 |
| One extra unit every second tick | 62 | 62 | 62 | 32,034 |
| Ordinary removal alone | 28 | 17 | 8 | 8,086 |
| Gradually return to ordinary removal | 62 | 42 | 15 | 19,260 |
| Extra every tick with feedback cut | 0 | 0 | 0 | 433 |

The gradual arm removed an extra unit every second tick for 1,200 ticks, then every fourth tick for 1,200 ticks, then used ordinary removal for 4,800 ticks. It spent fewer ticks under ordinary removal than immediate withdrawal. For the half-rate arm all 62 survivors continued adding breeding children between the last two observations. Every one produced more breeding children by the end than its full-rate counterpart. This comparison is exploratory and has no independent confirmation yet.

**The working choice for the next CPU experiment** is to start with one extra unit of cleanup per tick, train at 12.5% marginal risk, then challenge at 50%, keep mutation enabled, and after 1,800 challenge ticks reduce extra cleanup to every other tick. All 62 surviving populations in both sustained-cleanup conditions were at capacity at the final observation. Capacity limits make higher population size uninformative there. The reproductive counts measure turnover as well as persistence.

## Remaining questions

The next experiment should test whether the population can maintain a previously acquired response while learning an independent second regularity. Compare a renewed single-task baseline, both tasks, interference and replay of the first task. Measure both skills on untrained recipients with identical present states. Separately confirm half-rate cleanup against nearby rates on fresh origins and check whether an endogenous behavior can replace the externally provided recovery. Keep the two questions separate. The present results do not retroactively diagnose the archived programme.
