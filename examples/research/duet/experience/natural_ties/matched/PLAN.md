# Does an unchanged balance matter more per altered action?

This is a follow-up to the [conditional interventions](../PLAN.md).
We have inspected all diagnostic fields and some initial survival
results. In the first three tested origins, supplying B in place of C
only on A=B lost all nine populations, and doing so only on A≠B
preserved all nine. However, the diagnostic found **751,391 versus
169,246** changed choices over all 19 origins. This leaves an important
alternative explanation. The first treatment could have removed a
larger number of useful actions, even if each was equally valuable.

## Assignment

Use the same 19 surviving origins, in ascending order, with exactly
the same unrestricted histories, including mutation to 72,000. Recheck
the 28 historical windows and living states. Take three new food keys
per origin, 3907000049 + 7489 × (3i + j), i = 0 to 18, j = 0 to 2.
Use the same conditions as before, including mutation off after 72,000,
true history updates, continued ordinary inheritance, high risk and
personal charges. Follow each private continuation to 86,400 or
extinction. Check against prior assigned keys before launch.

## Five worlds on every field

Maintain an unmodified control. Run two coupled pairs separately.
Each pair starts as two exact copies of the original population.
On every tick before either world acts, calculate the choice under
real history and with C replaced by B at that same updated site, with
unchanged wealth, native controller, decision key and all other readings.
Require three readings and width at least three. In the first world take
only candidates with A=B. In the second take only those with A≠B.
In both worlds a candidate must change its actual choice.

1. **Equal count.** Apply as many changed actions as the smaller of
   the two candidate counts, in each world.
2. **Equal transitions.** Do this separately for each ordered pair of
   original and replacement actions. This matches both the count and
   the direction of every kind of change, such as gathering to resting.

Select by ascending counter-random priority from the field, tick
and agent ID, breaking any priority ties by ID. Make no use of
food quality or payoff in determining priority. Apply the replacement
scores only to selected agents. Agents do not see the other world.
If one population dies, keep the survivor running with zero more
changes. Both histories of a pair determine their shared dose. This
models an experimentally coupled perturbation. It cannot determine
how an independently chosen fixed rate would affect either world.

## Endpoints

Measure the sum of population size before each decision step (living
agent-ticks), survival at 86,400, final population, births, and how
often both sides have candidates and how often a match is possible.
For selected changes record the original and revised signed intake
minus immediate action and movement costs at that decision, before
any reproductive transfer. A cost of memory common to both cancels.
The direct loss is original minus revised. Keep gains and differences
in potential harvest, including when both actions are matched by type.
Report both cumulative loss and loss per altered decision.

For each matching method, compare control versus tied, and unequal
versus tied, on both living agent-ticks and number of fields surviving.
Also compare total direct loss for tied versus unequal within each
matched pair. Aggregate the three fields within each origin and use
one signed difference per origin for each comparison. Test the ten
contrasts using exact two-sided sign tests of nonzero differences,
p = 1 for no differences, multiplying p by ten and capping at one.
The forecast is more living agent-ticks and surviving fields for the
control and unequal interventions than for tied interventions, and
more immediate loss on ties. Require adjusted p below 0.05 and the
forecast direction for a supported contrast. Report all tests separately.
No global claim follows from a single passing contrast.

## Technical checks

Validate actual chosen actions, signed intakes and the matching rule
on every step. Check parental copies at every birth and zero new
mutation. Keep all four 3,600-step reporting intervals, even for
early extinctions. Compare single-tick control, unrestricted tied-only
and unrestricted unequal-only histories against the earlier 14,400-step
runner on its first test field for the first origin of each source
panel. Repeat those two origins on all three new fields with the
alternate compiler flags and history replacement, reversing the
order of advancement within each pair. Require matching observations
and terminal digests. No production changes.
