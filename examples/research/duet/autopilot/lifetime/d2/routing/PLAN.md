# Does experience from one context overwrite a different association?

29 December 2026 · [Interrupted preference](../ternary/README.md) ·
[Roadmap D2](../../../../../../../ROADMAP.md#d2-learning-within-one-lifetime)

A zero-scent interruption can be handled by ignoring its outcome.
Now make intervening events matter. This is a separate exact,
finite diagnostic with no W32 births, new population, or production
engine change. Freeze before testing.

## Competing experiences

Each observation comprises two bits, indexed 0 to 3 in binary. During
training the first bit specifies one of two contexts. Within each
context one value of the second bit pays and the other costs energy.
Each context starts with its own unknown rule. Independently reverse
each rule after 12 to 16 of its own observations and again after
another 12 to 16. Continue to 40 visits per context. Use eight
independent random schedules, with both cue bits balanced within
each four-offer packet (a random permutation of the four symbols).
Cross each with all four independent initial rules. Neither context
identity as such nor the choice of which feature matters is supplied
to the controller. It sees just the symbol and, after choosing,
whether its own energy rose. The ledger, without deaths, charges one
per tick and one per gather, plus intake of +6 or −6 upon gathering.

## Exhaust the architecture

A four-bit address table chooses which of two initially zero bits to
read and update at each of the four symbols. Retain the other bit.
A single shared action table uses current symbol and the selected
state bit. A shared transition table uses the same inputs and gain.
The action and next bit can be arbitrary binary functions of those
inputs. There is one read, one decision and one update per observation.
The constant address is the full class of single-bit controllers on
these inputs. Both slots remain allocated. Only the routing is fixed.

With action bit i = 4 × state + symbol, gain bit g, update bit
2i + g, the two tables consume 24 bits. At any one i, rest cannot
increase energy. Retain both possible next states after rest and all
four pairs of next states after gather. These six cases give 6^8
distinct local specifications after removing irrelevant rest entries.
Weight the ignored bits back into raw tie counts. Distinct local
specifications may still agree along a trajectory. Complementary
routes merely exchange the names of the two initially identical bits.
Enumerate all eight representatives 0 through 7 for **13,436,928**
complete specifications. Select solely by net energy. Within a route
break ties by lowest action integer then lowest transition integer,
with missing bits zero. Across routes choose the lowest winning
route. Retain the best from every route and the constant-address
optimum. Report all ties, including if the unsplit optimum wins.

## Freeze, then evaluate

Generate 128 independent schedules with all four initial-rule pairs
per test. Use common inputs between controllers. For each phase of
a context allow 16 visits. Continue for 48 visits per context. Test
three packet regimes, shuffled permutations of four, unconstrained
interleaving of 48 visits per context with independent second bits,
and alternating blocks of eight visits to one context, each block
containing both second bits four times in random order. For the
unconstrained regime also vary each context's first two phase
lengths independently from 12 to 19. Use the same random choices
for all four starting-rule pairs. Separately test a change of rule
family by pairing the four symbols along the other feature and then
along their parity, using shuffled permutations of the four symbols.
Do not retrain. This is a test of dependence on the learned partition.
Retain the same action and energy costs. A table has no mechanism to
rewrite its address map within life.

For the selected route keep an unaltered and a sham run. Erase the
selected bit only when returning after eight or more intervening
visits to the other address. Score the first return separately
when the external rule has stayed stable since that address was last
visited. Count returns for the aligned family only, if the learned
partition matches the external one. Also test a constant address
with exactly the winning tables. Keep comparisons to a hand-set
lose-on-gather rule with two separate registers and the known
training partition. If the learned rule amounts to this heuristic,
say so. This is a measure of access to an adaptive rule, not evidence
of superior learning or an evolved organism.

Predict a route grouping by first bit wins the training search and
beats the optimized constant address on return in all three aligned
regimes, with a positive stable-return effect after eight intervening
visits in the block regime. Predict reduced benefit when the underlying
pairing changes. Report net energy, action counts, hits within each
context's two changed windows, all pair outcomes by schedule and
break-even additional cost. Keep all losses and ties.
