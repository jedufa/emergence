# Which inherited blocks need to assort independently?

After the first 77 [assembly](PLAN.md) origins, 13 populations survived
without any mutations under ordinary block inheritance and none did
when each parent passed one entire native homolog. Both treatments
admit sexual reproduction. This suggests separating the mixing of
action weights from mixing of traits and from linkage between the two.
This is a new, independent panel selected on those interim observations.
None of the new starts has been run.

## Five transmission laws

Use all 256 fresh seeds 4200000021 + 10949 × i for i from 0 to 255.
Keep the assembly study’s 256 independent founder policies, site layout,
30 initial energy, masked clock, interleaved mild environment, mating
minimum of 60 and 15 per parent. Allow gathering as well as resting
through step 2,400. Require two resting parents from 2,401 to 4,800.
Disable **all** mutation throughout. Memory starts empty and remains
empty, so fees are zero. Keep the 16 native blocks of eight loci. The
first 14 cover the 112 policy coefficients. The last two cover the 16
traits, including the trait controlling mating compatibility.

At each birth use the ordinary random addresses for the child, tick and
two parents. Each selected address returns one bit per parent. Each bit
selects one of that parent’s two homologs. The table gives the address
used for each block. “Own” means its ordinary block number.

| Arm | Policy blocks 0–13 | Trait blocks 14–15 |
| --- | --- | --- |
| whole | 0 | 0 |
| split | 0 | 14 |
| weights | Own | 14 |
| bodies | 0 | Own |
| mix | Own | Own |

Thus split breaks linkage between policy and body without breaking
either internally. A whole policy still pairs with another whole policy
at expression. Bodies and weights add independent assortment within
one class at a time. The native block boundaries cut across feature
groups. This does not isolate a particular sensor or trait.

## Fixed outcomes

Repeat the two binary population outcomes of the main plan. Count a
birth to two parents themselves born after closure. Count survival at
4,800 separately. Both have all 256 origins in the denominator, retaining
extinctions and ties. For each endpoint compare the first arm over the
second in each of these six contrasts.

1. mix over whole, to repeat the original observation
2. split over whole, to separate the two classes
3. weights over split and mix over bodies, to change policy assortment
4. bodies over split and mix over weights, to change trait assortment

Use two-sided exact sign tests dropping ties at the seed level. Multiply
each p by 12, capped at 1. Require both endpoints with positive direction
and adjusted p below 0.05 for an advantage in one contrast. To claim an
advantage across both settings of the other class require both contrasts
for that class. Failure does not demonstrate equivalence. There are far
more policy loci, and this compares rules rather than rates per locus.
No prior data enter these tests.

## Can one decision require the new combination?

At the first birth to two parents themselves born after closure, inspect
the actual two resting decisions. If several births qualify on the first
tick use the lowest child ID. For each parent hold its current sensory
context, age, body, site, UID, clock, time and other agents fixed. The
parent’s two own progenitors each had two policy homologs at its birth.
Instead of its received blocks, score all four combinations of one intact
policy homolog from each progenitor at the same decision. Use the same
integer midpoint, masked clock and native tie rule. Count the choices
that would still rest. Record the child and parent IDs and the four
actions for each parent. No evaluation changes an individual or its
descendants. Empty histories stay in the summary.

If no combination would rest, the assembled policy can be necessary
for that decision under this restricted set of alternatives. This does
not establish necessity in another state, in the earlier life of the same
agent, for the population, or against all possible ancestral policies.
This probe is descriptive. In whole, split and bodies one alternative
must exactly match the actual policy at each inspected decision.

Check actual alleles, zero edits, common first opportunities and counts
as in assembly. Require the no-mutation mix and whole controls to match
the original implementation at indices 0,32,…,224. Repeat all five arms
at these eight indices with an alternative eligibility and inheritance
implementation. Never select by the result or replace extinct starts.
