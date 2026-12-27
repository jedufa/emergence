# Can W32 evolve a two-tick response without a supplied timing rule?

## Work plan

1. Remove the study's risk clock, remembered site, episode gate and gather veto. Give every site an independent stream of signs. Start every new coefficient at zero. Retain the native forager, its ordinary W32 inputs and the two-state recurrent architecture described below.
2. Screen ecology, mutation, starting diversity and controller width on development origins. Count spoiled food actually consumed. Keep extinct starts. Look for an environment where a supplied solution is possible, an evolving network can acquire one, and simpler behavior still fails the hard test.
3. Before opening the fresh panel, commit this plan and executable tests. Compare copied states and independently transplanted controllers. Use action probes before any new selection in the recipient. Reverse which sign forecasts good food across origins.
4. Publish every outcome, including unfavorable comparisons, and test the interpretation against both early and late transfer. Keep the 600-million GPU range untouched. The GPU campaign remains separate.
5. If the behavior transfers, isolate environmental recovery from the waste sensor and measure which inherited connections are necessary. If it fails, distinguish failures of donor establishment, timing, transmission and transfer. None of these experiments establishes the spontaneous appearance of neuron-like state or open-ended evolution.

## Design

W32 retains 256 scattered founders, standard gather below 32, protected margins, fee 30 per partner, 60 to the child, ordinary movement, combat, reproduction, depletion, aging, environment, recombination and mutation. The serial adapter accepts one finite score adjustment per action and measures the signed uptake. Only the research runner uses these inputs. Extra cleanup removes one additional unit of existing waste per tick at every site before normal W32 updates, bounded below by zero. It also affects the waste feature. This is a new environmental treatment.

Every tick each site has its own new fair sign, independent of the current food outcome. The sign two ticks ago at this site predicts whether gathering will yield spoiled food. In training, one sign always means good. The other means spoiled with probability 256/1024, yielding 12.5% marginal risk. At full exposure it means spoiled with certainty. Spoiled food costs the actual amount gathered and still depletes stock. No direct reward is attached to interpreting a sign. Signs keep arriving while prior ones are relevant. The policy receives no location tag, deadline, explicit match, hazard indicator or instruction about which sign to trust.

The candidate is a two-unit recurrent network. On tick t each of the seven native action scores receives 96 times its own weighted sum of the two previous unit states. On that same tick each unit sets its next state to the sign of its input weight times the current local sign plus its two weighted recurrent inputs. Zero sums produce zero. A direct input-to-unit connection alone can send information one tick into the future. A two-tick response through the network requires recurrent wiring. The ordinary controller and environment can carry other indirect traces. Check this by cutting all recurrent terms while leaving the inputs and outputs intact.

Twenty coefficients sum two chromosome copies. All 40 alleles start at zero. Each child inherits a random whole copy from each parent. Each inherited coefficient independently changes by one in either direction with probability 16/1024, clipped to [−3,3]. Hidden state starts at zero at birth. No special treatment is given to gather or rest in circuit mutation. Coefficient mutation stops after training in the main branches. Core mutation and selection continue except where explicitly disabled.

Development screens and eight transplant pilot origins informed this choice. Those observations cannot contribute to this test. The pilot showed that early recipients can fail under ordinary cleanup even when the trained source population prospers. Later transfer is a distinct hypothesis.

## Prospective CPU test

Use 128 origins with source seeds 450000011 + 2027i and recipient seeds 470000017 + 2081i for i from 0 to 127. Map the positive sign to good on even i, the negative sign to good on odd i. The 61 rows from each origin are dependent. One replication unit is one complete origin, including both source and recipient worlds. No replacement, early stopping or exclusion by survival. Rerun a technical failure with the identical inputs. The source at this commit defines the study, including transfer.cpp, stream.hpp, confirm.py and paired.py.

Train for 3,600 ticks. Controls remove extra cleanup, use unrelated signs, remove spoilage, disable feedback or start immediately at full risk. Test for 1,800 further ticks. The selected intact, feedback-cut and unrelated-input branches copy the same training endpoint. A cut affects future updates. An unrelated input preserves timing and distribution. Test cumulative performance within each window by distinct children born in that window who themselves produce offspring before its end.

Sample the two intact network chromosomes together from uniformly chosen living donors with replacement for 256 new, otherwise identical W32 founders. There is no selection by probe or score. Missing donors give blank networks in the recipient. Transfer only the network genes. No working state, native genome, positions, accumulated resources or age transfer. Early donors are taken at 3,600 ticks. Late donors are taken after a further 1,800 ticks of full exposure. The main recipients have ordinary cleanup, new signs, full exposure and 1,800 ticks to reproduce. In the timing controls change only which sign is available to the controller, leaving actual food outcomes indexed to the same site and time. The sign then forecasts food one or three ticks ahead. For frozen controls also suppress ordinary new mutations while retaining segregation and recombination.

Before any host ticks, query the native controller for each of the 256 recipients with all eight three-sign histories and energies 8, 16, 24, 32, 40, 48, 56. Change no other inputs. Each lag score is the difference in gather probability for the favorable versus unfavorable sign at that lag, averaging over equal numbers of both other signs. Divide the signed count by 7,168. Probe recurrence both intact and disabled. A probe establishes a possible change in behavior, with reproduction and survival assessed separately.

## Nine directional contrasts

1. Source survival at 5,400 ticks with extra cleanup minus ordinary cleanup, both started at moderate risk.
2. Selected source test breeding children minus the feedback cut.
3. Same minus unrelated test signs.
4. Early recipient two-tick action score minus the corresponding probe after unrelated training.
5. Late recipient two-tick action score minus the larger absolute score at one and three ticks within the origin.
6. Late recipient breeding children minus the feedback cut.
7. Same minus the better of the two alternate signal timings within each origin.
8. Same minus early transfer into the same recipient environment.
9. Late transfer with all new mutations disabled minus its feedback cut.

Report differences in that order. Draw 20,000 bootstrap samples of 128 complete origins with replacement using NumPy default_rng(99831) and common indices across outcomes. Report ordinary two-sided 95% percentile limits and Bonferroni limits at quantiles 0.025/9 and 1−0.025/9. Require all nine adjusted lower limits above zero for the combined decision. Report each endpoint independently. The paired estimates average over both sign conventions. Report direction by sign separately. All other contrasts, including continued mutation, early transfer, the noise donors subsequently given full information, and comparisons with the original pilots, are descriptive.
