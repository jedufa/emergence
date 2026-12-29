# Can an eight-state controller use the duration of a pause?

**Yes, by construction.** In two selected controllers, four unused rows suffice
to handle short and long pauses differently. Moving the same scheduled risk
from short to long pauses reverses which constructed policy wins. Both
controllers benefit from applying the appropriate timing rule. This is an
exploratory capacity test. The timing rules were designed after inspecting
the two cases. Their evolution, optimality and discoverability remain open.

## A controlled comparison

Start with the two [original tables](../../richer/delay_audit/inputs.json).
The hidden good cue starts equally likely to be A or B. Each offer is
independently A or B with equal probability. Payment reverses with probability
1/8 independently of the underlying rule. A successful gather gives 9 energy,
a failed one costs 10, and declining costs 1. Begin in state 0 at energy 64.
After each of the first 191 signed offers, the probability of no pause is 0.8.
Each length from one through five empty ticks has probability 0.04. A blank
costs one in every reachable row. At zero energy or below, stop immediately
and include any lethal overshoot. There are no births, mutations or replacements.

The five schedules differ in when the hidden good cue can change. Draw a
single switch just before the next signed offer, conditioned on the number of
blanks since the last one. No switch observation reaches the cell.

| Schedule | Switch probability without a pause | Switch probability after a pause |
| --- | ---: | --- |
| direct | 5/128 | Zero |
| flat | 1/32 | 1/32 |
| gaps | Zero | 5/32 |
| short | Zero | 25/64 after 1 or 2 blanks, otherwise zero |
| long | Zero | 25/64 after 4 or 5 blanks, otherwise zero |

All five yield 1/32 per scheduled interval. The short and long arms even
have the same chance of change given any pause. The difference is which two
lengths carry the risk. Death can change the mix actually experienced.
A switch conditional on length differs from a constant hazard per empty tick.

### Four choices using the same rows

Both starting tables use only four rows from birth. The first table has
spare rows 1, 5, 6, 7 and the second 2, 4, 5, 7. Make a separate copy for
each policy. When a blank follows the stronger state, advance to the first
spare row. Further blanks move down this list, stopping on the fourth row.
For each spare row copy either the signed behavior of the strong row or
that of row zero, including both choices and all signed transitions. Every
blank still costs one. The gap length is represented internally, without a
clock input or an added row.

- **keep** uses the strong row's signed behavior at every delay.
- **reset** uses row zero's signed behavior at every positive delay.
- **short** uses row zero's signed behavior after one or two blanks.
- **long** uses row zero's signed behavior after four or more blanks.

By default the last two use the strong row's behavior. In particular,
the short policy can behave like row zero after two ticks and like the
strong row after three. This is conditional use of memory. It does not
require erasing and then recovering the original information. The two
constant policies are behaviorally equivalent on every possible path to
the [one-site tests](../../richer/RETENTION.md). See the [eight constructed
tables](tables.csv). None enter a reference population.

## Income and survival

[Outcomes](outcomes.csv) average over every start. Net energy is the sum
of physical changes through death or offer 192. Survival is the probability
of energy above zero at that horizon. Mean ticks count signed offers and
empty ticks actually lived, including a lethal event. With no deaths the
expected length would be 306.6 ticks.

In all four comparisons below, reset is the better constant policy on both
measures. The gains are for the policy matching the risky lengths over
reset. The last column switches the comparison to the policy designed
for the opposite lengths.

| Table origin | Risk | Net gain | Survival gain, percentage points | Net gain over opposite timing |
| --- | --- | ---: | ---: | ---: |
| 12000095 | short | 12.178 | 0.821 | 20.978 |
| 12000095 | long | 12.050 | 0.775 | 21.024 |
| 12100096 | short | 11.957 | 0.781 | 18.673 |
| 12100096 | long | 11.824 | 0.729 | 18.676 |

Across the other three schedules, keeping minus resetting gives the
following differences. The [curves](curves.csv) report every signed
horizon from 1 to 192, including earlier deaths in the denominator.

| Table origin | Schedule | Net energy | Survival, percentage points |
| --- | --- | ---: | ---: |
| 12000095 | direct | 10.606 | 0.612 |
| 12000095 | flat | 7.992 | 0.354 |
| 12000095 | gaps | −3.652 | −0.754 |
| 12100096 | direct | 11.008 | 0.682 |
| 12100096 | flat | 8.796 | 0.494 |
| 12100096 | gaps | −1.186 | −0.331 |

In a [21-point scan](allocation.csv), assign a fraction f of scheduled
switches to pauses. Use f × 5/32 after any pause and (1−f) × 5/128
otherwise. The flat case occurs at f = 0.2. Survival advantages cross zero
between 45% and 50% in the first table and 65% and 70% in the second.
The corresponding income crossings fall between 75% and 80% and between
90% and 95%. At 75% both tables earn more yet survive less often with
retention. These are grid observations, without a uniqueness assumption.

## Resistance to a setback

The [setback comparison](setback.csv) uses the original voluntary
histories. For the late pause, offer A A A B B B B A A. One copy gets
GGL....GG, the other GGG....LG, with G for gain, L for loss and dots
for declined offers. Insert zero to five blanks, then give a common loss
on A. Both still have 76 minus the gap length in energy at age 10 plus
the gap length in ticks. Record which cue the controller would gather
next. The probability columns give the observer's chance of payment
on A at the next immediate opportunity. They include the next switch
and payment error and are never given to the controller.

In the flat setting the two probabilities are 0.676 and 0.444. In the
gaps setting they coincide at 0.860 without a pause or 0.449 after one.
With no risk between adjacent offers the order of earlier payments
carries no extra information within that uninterrupted sequence.
The original distinction can survive even when its justification
disappears. For the short and long schedules both histories imply
0.261 after a risky length and 0.860 otherwise. Only the strong
history in the matching design changes its preference accordingly.
The weak history always switches, including on safe lengths.

For the early pause, substitute the blanks for the four B refusals.
Both copies face A A A, the pause, A A, then the common A loss.
If they keep the strong response through a risky pause, the two
probabilities now separate to 0.842 and 0.449 under gaps, or 0.805 and
0.261 at a risky short or long length. When a reset would cause the
weak copy to decline the final training A, its path is marked
**unreachable**. No forced gather is counted. Probabilities on those
rows describe the paths in policies that do take the offer.

## Reproduce

Run these commands here with Node.js. The calculation uses only standard
modules and the archived inputs. It does not call an evolution engine.

```sh
node test.js
node capacity.js
```

The [tests](test.js) check scheduled risk, traverse every reachable pair
of rows for behavioral equivalence, compare 120 tiny exhaustive trees
with the probability calculation, reproduce the earlier flat endpoints,
and check the setback histories. The second command verifies every CSV
byte. Use `node capacity.js --write` to replace the five CSVs.

The [calculation](capacity.js) propagates joint probability over hidden
cue, private row and energy. Each step branches on offer, payment, delay
and underlying change. Probability and energy must balance at each offer.
Results use floating-point arithmetic and CSVs round to nine decimal
places. There is no sampling uncertainty in the computed expectations
under these stated assumptions. They do not measure evolutionary success,
population frequency or a physical cost for increasing the number of
active rows. No native GPU experiment is represented here.
