# Can an inherited response use earlier energy levels without a supplied change signal?

## Motivation and scope

The [personal outcome study](../PLAN.md) supplies the sign of a completed change. Here the only circuit inputs after each tick are a reading of the individual's **ending energy** and a constant one. The native policy still sees its ordinary inputs, including a coarse measure of current energy. The only route from earlier readings into the circuit is its own recurrent state. The rules supply no comparison, hazard bit or sign of a change.

Our development screen used four previous origins to compare nine sensor choices. We retained the two level readings with a surviving transfer. Centered survived once and raw twice. Cutting recurrence eliminated the centered success and preserved both raw successes. Repeating just the latest level in the score calculation rescued one further centered transfer. These are exploratory observations. They motivate separate tests of dependence on recurrence, response to an earlier level and any advantage from the exact previous reading. Reusing these four starts to verify implementation provides no prospective evidence.

## Frozen design

Use `compare.py`, `compare.cpp` and `study.hpp` at this commit. Run 96 new origins with training seeds 1110000023 + 2113i and fresh host seeds 1120000009 + 2143i, i from 0 to 95. Use both treatments in every origin, including extinct sources. Repeat technical failures with unchanged keys. Give each treatment its own evolutionary history starting with the same ordinary W32 forager and three ternary recurrent units. The 36 circuit loci per chromosome start at zero. A newborn starts with zero hidden state and inherits one intact circuit chromosome from each parent. Each unit can influence all seven native scores at gain 96.

For ending energy E, the two readings are

- **Centered** uses the native energy feature plus 12. This is E divided by eight with C++ integer truncation, minus 16, clamped to the native signed byte range, then increased by 12. It uses no information beyond the bin already available to the native policy.
- **Raw** uses E minus 32, preserving full integer resolution. This supplies additional precision beyond the native bin.

An input updates only a surviving agent with unchanged identity and affects its next action. No previous occupant's readings, score history or working state carry over to a child. The baseline hazard, phase, costs, clearance and reproduction follow the personal outcome study. Risk lasts eight ticks per site block with independent phase per site. Each of six stages lasts 2,400 ticks with risk 128, 224, 288, 320, 352 and 384 per 1,024. Native mutation stays on with circuit mutation 8 per 1,024 per locus. One extra unit of waste clears per site per tick if present.

Transfer 256 whole paired genomes sampled with replacement into a fresh host. A missing source leaves a standard host with blank circuits. Keep sexual transmission and disable both mutation sources. Run 3,600 ticks with risk 384 per 1,024 from identical copies of this host under each condition.

| Arm | Intervention |
| --- | --- |
| own | The two inputs and recurrent state work as in training |
| blind | Replace the energy reading by zero and retain the constant input |
| immediate | Disable recurrent connections, retaining the latest reading and constant |
| delayed | Supply each energy reading one additional tick late, starting at zero |
| repeat | In the score calculation only, replay the last two updates from the actual earlier state using the latest energy twice. Use normal scores until there are two updates. Preserve the actual stored state |
| iid | Draw a new site risk every tick, otherwise use intact inputs |

The repeat arm has access to older history. It replaces one specific reading for the current choice. The recurrent cut removes dependence on all earlier readings. The iid arm changes the physical hazard sequence and therefore also changes selection.

## Controlled action tests

A founder probe starts from empty hidden state and applies two readings. Fix the current energy E at 8, 16, 24, 32, 40, 48 or 56. Compare previous energy E − 4 against E + 4 while holding the current reading and all other native inputs constant. Report the two directions of change over 1,792 comparisons per origin descriptively.

For intact and recurrence-cut transfers sample ticks congruent to 7 modulo 19. Verify every sampled action against the actual transition after native site updates. Include agents with at least two completed updates of the same identity, a nonempty gather in the preceding tick and a nonzero energy change of absolute size d. Require both E − d and E + d in the positive signed 16-bit range. Here E is current energy. Keep the actual hidden state before those two updates, native state and current reading fixed. Replay the two updates with the previous energy E − d (rising) versus E + d (falling). The factual replay must match the actual hidden state and decision. The cut must give zero switches.

Count +1 if gathering only after a rise, −1 if only after a fall, and zero otherwise. Divide by **all eligible pairs** per origin, including pairs that produce identical bins. Assign zero if no pair qualifies. Report how many pairs have distinct encoded inputs. This is a controlled sensitivity to a previous reading. It does not show that the agent computes a difference. The two histories need not both be physically attainable. Survival after a gather selects the live sample.

## Decisions

For each reading compute seven differences in the following order.

1. Intact survival minus bias-only survival.
2. Intact survival minus iid survival.
3. Intact breeding children minus bias-only breeding children.
4. Same minus the recurrence cut.
5. Same minus the repeated-level score intervention.
6. Same minus the delayed reading.
7. Signed live response for the intact arm versus zero.

Use NumPy default_rng(111037) and 20,000 common resamples of the 96 whole origins. Treat all 14 effects as one family with two-sided percentile bounds at 0.025/14 and 1 − 0.025/14. For a benefit from the supplied level require positive adjusted lower bounds on 1 and 3 together. For a reproductive advantage from recurrence together with directional use of past levels require 4 and 7 together. A specific advantage from retaining the previous level in the score requires 5 separately. Treat 2 and 6 individually. An interval spanning zero leaves the direction unresolved. Report negative findings if the adjusted upper bound is below zero. Arm counts and founder probes are descriptive. No direct superiority of one representation over the other is being tested.
