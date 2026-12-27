# How two units came to remember the right sign

## Finding

W32 can evolve a heritable response to a sign two ticks in the past while receiving a new random sign every tick. Removing the connections between the two units reduced survival from 48 out of 48 populations to one in a separate experiment. The population evidence, action probes and a change of environment support that interpretation. Ecology determined whether a population lasted long enough to acquire and maintain the response.

The experiment supplies two recurrent units, a native foraging policy, a new sign channel and a payoff tied to a two-tick delay. All 40 added alleles start at zero. There is no supplied circuit solution, remembered site, episode gate, timed veto or reward for classifying a sign. Native energy, food, age and other ordinary features remain. The timing rule is specific to this environment. This result does not establish general intelligence, learning during a lifetime, evolution of the architecture from nothing or open-ended emergence.

## Development search

Thirteen CPU screens evaluated 3,320 training inputs and 9,540 dependent test rows. The screens reuse seeds across settings. They were used to choose a condition and have no confirmatory status.

In the first screen, none of 144 evolving inputs survived the harder test. A supplied circuit survived in 49 of 72 inputs. Raising the founder energy threshold did not rescue the second screen. Wider networks, initially hidden variation, clustered mutations and staged hazards sometimes produced successes. The most consistent change came from inspecting the waste balance.

Under ordinary W32 rules, each site loses up to one unit of waste per tick. An occupant adds one and gathering adds the amount taken. Continuous occupancy can therefore leave a site carrying all of its harvesting waste. Growth loses one unit for every 32 accumulated units of waste. This makes reproductive turnover and the ability to keep feeding dependent on the rate at which sites are vacated and recover. Reducing preexisting waste by one additional unit each tick gave populations more time and resources to evolve.

At 12.5% marginal training risk, the cleanup screen used ten origins and two mutation rates. With ordinary cleanup none of 20 evolving inputs reached the challenge alive. With extra removal every eight, four, two or one tick, respectively, 0, 1, 9 and 20 survived the challenge. All 20 matched extra-removal runs failed after cutting recurrence, as did all 20 given unrelated signals. The transfer pilot on eight other origins found that moving controllers to ordinary environments too early could fail even when source worlds prospered.

## Locked test

The [decision rule and code](PLAN.md) were committed at `ec675bb544ef5fb1dec3e4b030852cbbf0d756b6` before using 128 fresh origins. Half used each sign convention. All arms retain every start, including extinctions. Each paired origin counts as one independent unit. The 7,808 rows include repeated observations and pre-test snapshots.

Training used 3,600 ticks with extra removal every tick. An unfavorable sign predicted spoiled food with probability 1/4. During the following 1,800 ticks that sign predicted spoilage with certainty, giving 50% marginal spoilage. Both periods exceed a W32 lifetime. Even at the maximum lifespan an agent can take at most 512 actions. **125 of 128** intact populations survived, versus **0** after cutting recurrence and **0** with unrelated signs. Ordinary cleanup throughout and full exposure from the first tick each left no living populations by the end of training. With new circuit mutations still enabled during the hard phase, 124 survived. They can succeed without an engineered mutation cutoff.

Of all gathers yielding food in the hard phase, 9.1% were spoiled with intact feedback and 49.1% after cutting feedback. By amount harvested, the respective fractions were 8.65% and 48.57%. These figures pool all origins. They complement the origin-level analysis.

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
| Muted early readout | 0 | 636 |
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

Early transfer with a one-tick lead actually kept 29 populations alive, versus 10 at the target delay. Late selection changed that ordering. In the zero-experience probes, changing only the sign two ticks back from unfavorable to favorable increased the average probability of gathering by 25.0 percentage points at early transfer and 81.8 at late transfer. Late responses to signs one and three ticks back were −7.1 and −1.3 points. Cutting recurrence made the two-tick response exactly zero. The probe averages equally over histories and energy values. It measures potential decisions before any recipient can die. A source extinction still leads to a blank transfer.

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

The gradual arm removed an extra unit every second tick for 1,200 ticks, then every fourth tick for 1,200 ticks, then used ordinary removal for 4,800 ticks. It spent fewer ticks under ordinary removal than immediate withdrawal. For the half-rate arm all 62 survivors continued adding breeding children between the last two observations. Every one produced more breeding children by the end than its full-rate counterpart. Both conditions had all 62 survivors at the population limit of 512. This comparison motivated an independent test.

## Independent comparison of six recovery rates

The [design and selection rule](RECOVERY.md) were committed at `ea8f8f4fd94446365bfb9dee5c127cad5f8526a7` before using 80 new origins. Both native and network mutation continued throughout. All 80 survived the 3,600-tick training period. One population died during the next 1,800 ticks at full exposure, before copying. The six continuations retained that start in every denominator and ran at full exposure for 7,200 more ticks. Breeders here count distinct children born after the split who reproduced by the end.

| Extra removal interval | Alive +1,800 | +3,600 | +7,200 | Mean breeders | Change vs every tick | Family interval for change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 tick | 79 | 79 | 79 | 30,995.4 | Reference | — |
| 2 ticks | 79 | 79 | 79 | 32,604.2 | +1,608.8 | +1,496.3 to +1,710.1 |
| 3 ticks | 79 | 79 | 79 | 33,523.2 | +2,527.8 | +2,377.3 to +2,655.5 |
| **4 ticks** | **79** | **79** | **79** | **34,544.5** | **+3,549.1** | **+3,276.5 to +3,806.9** |
| 5 ticks | 71 | 69 | 67 | 30,880.5 | −114.9 | −3,635.3 to +2,865.8 |
| No extra removal | 40 | 28 | 17 | 10,016.0 | −20,979.5 | −24,040.2 to −17,624.9 |

Survival changed by 0 percentage points for each of the 2-, 3- and 4-tick intervals. Every paired outcome was identical, so these empirical bootstrap intervals are [0, 0]. They do not establish equal future risks. Five ticks lost 15.0 points (family interval −27.5 to −5.0). Ordinary removal alone lost 77.5 points (−90.0 to −63.75). All ten intervals use the same family correction over paired origins.

**Half-rate cleanup replicated. Every fourth tick wins under the stated rule.** All three eligible alternatives beat full-rate cleanup on the breeder count in 79 pairs and tied in the one failed source. At four ticks the increase averaged 11.45%. All 79 surviving populations still added breeding children between the last two observations. This ranks the tested settings on one horizon. Only comparisons to full rate were prespecified statistical contrasts. The four-tick schedule had seven living populations below capacity at +1,800 and one at +3,600. Every survivor had returned to 512 individuals by +7,200.

### Does higher turnover mean better memory?

No such inference follows. At four ticks 26,911 of 40,448 living agents (66.5%) met the strict circuit criterion, compared with 29,077 of 40,448 (71.9%) at full rate. Yet only 4.22% of nonempty gathers in the continuation were spoiled versus 4.88% at full rate. A sufficient condition on two action scores and the actual feeding outcomes can move differently. These are exploratory pooled diagnostics. Food availability, time spent moving, alternative action scores and differential survival can affect what gets harvested.

At four ticks, 83.2% of births went on to breed by the end versus 77.9% at full rate. That outcome also depends on when births occur. There is no evidence here of a larger final population or general cognitive improvement from increasing turnover.

## Working configuration and next experiment

Use the native W32 forager with the two initially silent ternary units. Apply action gain 96, coefficient mutation 16/1,024 per inherited copy and coefficient, and a continuous local sign predicting food quality two ticks ahead. For the first 3,600 ticks use 12.5% marginal spoilage, then 50% for 1,800 ticks. During both steps remove one extra unit of existing waste per tick. For a sustained CPU test keep mutation on and risk at 50%, then remove one extra unit every fourth tick. Retain the full-rate condition as a reference. This configuration is supported for persistence and reproduction over the tested duration. The 128-origin transfer test used a separate protocol, with circuit mutation off in its main challenge and ordinary clearance in its main recipient.

1. Test whether a population can acquire a second independent response while retaining the first. Keep a single-task baseline, introduce a second cue with its own consequence and compare concurrent exposure, sequential exposure and return to the original environment. Avoid adding an explicit task switch to the action policy.
2. Before evaluating fresh origins, define success separately for each response in fresh recipients. For each task change just one past cue while fixing the present inputs. Intervene on the corresponding wiring and compare reproduction, survival and the retained behavior. A rise in births alone cannot pass.
3. Separately test whether evolved movement or rest can allow occupied sites to recover under the original waste rule. Measure site residence, waste and food regrowth and compare to matched worlds where behavior is disrupted. Avoid attributing the archived programme's outcome to this new treatment without a direct replay.

## Verification

The 83 focused CPU checks passed, covering delay panels, controller behavior, earlier week experiments and W32 research controls. The repository's representative CPU validation reported 398 passed, one skipped, two deselected and three expected failures. The skipped evidence case and expected failures depend on missing historical data or runtime artifacts. The two exclusions are in the existing validation script. Both prospective analyses regenerated the original effect CSVs byte for byte from the saved observations. No GPU run or GPU performance claim is part of this study.
