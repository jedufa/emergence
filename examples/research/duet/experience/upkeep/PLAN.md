# Does an inherited comparison pay for its storage?

## Fixed before opening new data

The earlier [growth test](../growth/RESULTS.md) made every extra unit
free. Can a population still acquire useful history from an empty
chromosome when even a blank unit costs energy? Do individuals under
pressure to economize use a narrower controller than populations with
a comparable shared expense?

Take 48 new seeds `3710000007 + 17713*i`, i from 0 to 47. No exclusions,
no replacements, identical technical retries only. Keep the [empty
start](../empty/PLAN.md) prepared forager, alternating risk, zero added
loci on both copies and blank additions. Low reserves, mortality, mutations,
ceiling six, target age three, starting population 256 and capacity 512
as before. Every 2,400 steps take a census for 24 windows at risk 144/1024.
Then run four windows of 3,600 at 384/1024. Keep all agents, memory,
site state and the clock. Evolution continues. No conditional action for
a gain, fee or delay is installed. No charge in previous studies.

| Arm | Cost per expressed unit per tick | Payer |
| --- | ---: | --- |
| free | 0 | Nobody |
| own128 | 1/128 | Owner of the units |
| pool128 | 1/128 | Lot among all current agents |
| own32 | 1/32 | Owner of the units |
| pool32 | 1/32 | Lot among all current agents |

Draw a single binary debit for each living individual, probability
expressed width divided by denominator, using a distinct counter keyed
by tick and UID. Width is the larger chromosome length. In a pool arm,
reassign exactly this many one-unit debits to a uniform subset of living
individuals without replacement, including empty controllers. Check the
sum at every tick. Payment counts match the own rule **on this state**.
Realized costs across already diverged worlds need not match. Report
cost, unit exposure and the widths of payers separately. The pool can
still select on group costs and a different fee lottery. No fine-grained
claim about a fixed total budget follows from the comparison.

Charge on the decision tick alongside metabolism, after action selection
and before death, reproduction and sensor update. Never charge newborns
on their birth tick. Verify prepayment score correction by replay with a
direct post-action debit in a temporary build. Account for the exact debit
in [matched sign probes](../growth/PLAN.md). Require a strictly positive
net gain in the favorable substitution. Restriction changes scoring only.

## What would count as useful?

Continue each arm intact. At the risk change make paired copies limiting
circuit access to the last two observations by repeating the older one
(short), by starting state at zero (zero), and replacing just observation
three by observation two (third). The free and pool arms only require the
short copy. Death stops the clock. Include all empty scheduled records.

Measure response and immediate food value before the challenge, pooling
the final three mild windows within each world. Use absolute ticks 7 mod
19. Re-evaluate the **same factual decision** with short history on private
storage, holding site, body, native policy and tie key fixed. On switches
between rest and gather compute the full action's immediate energy minus
the alternative's, using actual harvest available after site update,
spoilage, one metabolic debit on gather, zero net on rest and the same
maintenance fee on both. Count all other sampled decisions as zero and
divide by all sampled decisions. Check available intake against the
factual harvest on every sampled gather. Report switches separately.
This is a one-decision food calculation. It omits fertility, age, future
depletion, movement and changes to other agents.

Use exact two-sided paired sign tests dropping ties with a common
Bonferroni factor of 16. Positive direction and adjusted p below 0.05
are both required. Report mean differences as descriptions, never as
independent per-agent tests. For each of the two prices use eight tests.

1. Own intact survival minus short, zero and third survival (three tests).
2. Own pre-shock immediate food value against zero and signed gain-only
   gathering response against zero (two tests).
3. Pool minus own mean expressed width at the shock among pairs with both
   sources alive (one test).
4. Free minus own survival and pool minus own survival (two tests).

Require the first five jointly for evidence of useful paid memory at a
price. Test economy of width separately. Assign zero to missing probe
ratios. Report surviving sources and joint support. Compare exposure,
births, successful children and survival per origin including zeros.

## Can simple observations predict the shock?

The earlier 64 alternating worlds suggested that counting breeding
children might rank robustness backwards. Before this panel, fix the
following descriptive check for each arm. Among living sources at 57,600,
compare every eventual survivor against every eventual failure, half
credit to ties. Report the probability of ranking the survivor higher
using raw births, children becoming parents within the same window,
net harvest per decision, lower spoiled fraction among nonempty harvests,
signed response, immediate food value, fraction at depth at least three
and mean width. Pool windows 22 to 24 for flows. Use the last source census
for structure. Report no ranking when one outcome group is absent. These
are correlated observations. Neither the number of ordered pairs nor the
number of agents is a replication count. No causal inference from ranking.

Development checks may reuse 1050000013 and earlier growth origins.
This panel uses no GPU, releases no change to default W32 and leaves
the native kernel untouched.
