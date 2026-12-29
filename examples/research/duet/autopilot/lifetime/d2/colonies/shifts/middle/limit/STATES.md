# Why four states?

[Information bound](README.md) · [Executable proof](states.py) · [Counts](states.json)

Consider a deterministic controller using the same table at each
tick. It sees its current state and cue, chooses gather or rest, then
sees whether energy rose. There is no clock, packet marker, raw
energy or other private storage. The hidden regimes and orders follow
the complete T1 packet model.

## A five-offer witness

Consider a harmful packet whose four middles come last. The next
packet begins with a middle. To reach the expected bound the required
actions on these five consecutive middle offers are gather, rest,
rest, rest, gather. The first four give identical no-rise feedback.
Each rest must have a different pre-choice state. If one recurred,
the controller would keep looping on rests and miss the final
gather. The gather needs another state. This proves necessity even
for middle accuracy alone, over at least two complete packets.

A visible packet reset would allow two states, gathering until a
failure and then waiting for reset. The same two suffice for a single
packet. The lower bound relies on having to restart without a signal.

## A strict gap even over long lifetimes

The witness occurs with probability 1/280 at each adjacent pair.
One of 70 middle-position sets puts them all last, the sign is
harmful half the time, and the next offer is middle half the time.
These pair events cannot overlap because a packet with all middles
last cannot start with a middle.

To turn this into an expected loss, charge each packet the difference
between the best row in the [sampling table](README.md) and its
first-attempt row. That charge is computed in expectation over the
hidden sign. Its use is valid because the position of the first
attempt is independent of that sign. Then charge the actual mistakes
after the first sample, seven for missed good food and nine for taking
bad food, plus any extreme errors. In expectation these nonnegative
charges sum to exactly the energy shortfall. For middle hits the
corresponding charges are the sampling deficit and one per later
middle mistake. The decision-tree check verifies both identities.

Every witness forces a controller with at most three states either
to delay or omit its first test in one of those two packets or to
take known bad food again. The minimum charges are 3.5 energy and
half a middle hit. Disjointness prevents double counting. Across
N complete fair packets the expected total deficits are therefore
at least (N − 1)/80 energy and (N − 1)/560 correct middles. With
change probability 1/4, condition on the true preceding sign and
use its sampling table. Either minimum charge is at least 1/4.
Both total deficits are then at least (N − 1)/1120. These are
conservative inequalities. The exact best three-state scores remain
open.

## Exactly four states

Call the unique middle-gather state G and the three rest states R3,
R2 and R1 by the remaining number of middle offers to skip.

1. The five-offer witness forces the no-rise middle transitions from
   G through R3, R2 and R1 and back to G. A successful middle gather
   leaves G unchanged because another middle can follow immediately.
   A middle can also come first at birth, so initial state zero is G.
2. Either extreme can be first, immediately followed by a middle. It
   must preserve G. To probe a rest state, put three extremes first,
   then one, two or three harmful middles, then the remaining extreme.
   Finish with the rest of the middles immediately followed by the
   first middle of the next packet. Only the original rest state gives
   exactly the required remaining count, so either extreme preserves
   every state on its actual outcome.
3. For optimal energy or overall accuracy, skip negatives and gather
   positives in every state. The preceding histories expose both
   extremes in each state. The argument for middle accuracy alone
   leaves extreme actions open.

Thus the optimum from birth is unique up to labels and unobservable
destinations. The check enumerates every middle action and no-rise
map for one to four states and every possible extreme map for the
surviving labels. The example's physical labels in countdown order
are 0, 3, 1, 2. Every one of the 420 orders with either sign sends
it back to G at packet end. This proves the behavior by induction.

In the 60-bit representation there are six labelings fixing G at
zero. Thirteen destinations are observable. The other eleven
two-bit destinations are free. The exact count is 6 × 4¹¹ =
25,165,824 of 6⁴ × 4²⁴ legal tables, or one in 14,495,514,624 under
uniform sampling. This ratio describes a table space. It does not
estimate the probability of discovery under duplication, mutation
and selection.

## Starting late

If state zero is one of the countdown states, the first packet
starts with j skipped middles pending. Every harmful packet still
receives exactly one test and ends at the original offset. The first
paying packet costs j missed good offers and 7j energy once, then
the mechanism is aligned forever. All 24 labelings therefore attain
the limiting rates. The [check](states.json) covers all starting
offsets and gives 100,663,296 such encodings.

For fair packets these also exhaust the four-state tables with
optimal limiting mean energy. A table outside those labelings
cannot achieve the exact two-packet optimum from any starting
state, since relabeling that state zero would contradict the proof
above. Each starting state therefore has a strictly positive
two-packet expected deficit. There are only four states, so their
minimum deficit is positive. Condition on the state at the start
of each disjoint pair. Fair packets are fresh, and this positive
deficit accumulates over pairs.
