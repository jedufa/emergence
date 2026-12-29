# A rule that changes how much one observation counts

29 December 2026 · [Question](PLAN.md) · [Census](classes.json) · [Natural events](../natural.json) · [Full study](../README.md)

The two complete endpoint draws each use six reachable states.
They organize four expectations about which scent pays and whether
a pause switches that scent. Two more states keep a pause from
triggering repeated switches while food is absent.

In one situation, both controllers make an additional use of that
memory. If they expect a switch to the positive scent, the first
positive meal after the pause leaves the same state whether it pays
or hurts. Trying positive again without another pause is different.
Now a loss reverses both expectations. This resembles requiring
confirmation only where some information about timing is available.
A rest between the two attempts can still matter. This is a fixed
inherited procedure with a private state. No inherited connection
changes during life.

## How exact is the description?

[Classification](classify.py) compares the actions on all reachable
histories starting with a signed offer, including arbitrary later
empty ticks and both possible payments. Rests reveal no outcome.
We minimized the decision graphs of 94,790 distinct table records
counted within their respective populations and arms. This is a
post hoc search among 227,008 surviving cells across both sets.
The same genome can contribute several records.

The first family contains the immediate tracker plus every subset
of four contexts in which it may ignore the first payment after a
pause. Mask 8 protects only the switching prediction of positive
food. Of the four possible initial guesses, the one matching 9300204
starts by preferring positive and predicting a switch.

The other complete draw, 9300249, starts by preferring negative and
expecting no switch. It failed the first exact classification.
We retained the mismatch and added a variant labelled 24. When
expecting a switch to negative, it can refuse positive food and
treat the following blank as part of the earlier pause. The other
controller treats that blank as a new pause. This difference is
reachable even though both passed the two 64-case panels.

Three first-set clean populations held ordinary exact trackers.
No first-set exposed pool or second-set clean pool had any match.
In the exposed replication three pools had a match of some kind.
Two held mask 8, one held variant 24 and one held the ordinary
tracker. Some categories overlap. None of these counts establishes
selection on this particular mechanism.

## Original ecology

For both selected draws, record every newborn with that complete
genotype in the actual exposed continuation, regardless of its
subsequent fate. There were 70 in 9300204 and 28 in 9300249. Require
the old rule really to be switching, the old sign to be negative,
and the cell to be in the protected state and gather the positive
cue at a loss. If another signed cue immediately follows, compare
the actual action with immediately reversing. Do not follow a
replacement as though it were the same cell.

Across the two populations 17 isolated losses gave 11 such next
opportunities, worth 87 additional energy. Twelve genuine changes
gave 12 opportunities and cost 90 energy. Five losses were followed
by another pause and one cell was displaced. Three cells experienced both kinds of losses.
The net difference of minus three covers only 23 immediate decisions
in selected relatives. It does not measure reproductive value.

## One state, then 128 ticks of competition

In 256 new clonal colonies per genotype and condition, keep the same
body, genome, food history, competitors and random streams. At a
qualifying loss, in one copy alone change the focal state from
expecting a switch to positive into preferring negative and expecting
no switch. All later updates use the ordinary inherited table.
Verify the interpretation of both states on the whole reachable
graph. Direct births count even if the child is later displaced.

The [first comparison](fork.json) samples the earliest eligible
surviving cell in the colony. Retaining the observed response in
exposed conditions yielded 147 versus 180 direct offspring for
9300204 and 137 versus 130 for 9300249. The predicted improvement
on both backgrounds failed. Without exceptions the differences
were minus 42 and minus 43 births, as expected.

An initial guess can be wrong before any rule change. In the first
exposed group for 9300204, 153 of 256 opportunities involved neither
a rule change nor a misleading payment. The protected response can
lock in that incorrect guess. In a [new assessment](LATER.md), we
let each population run for 512 ticks, then sampled one opportunity
uniformly across eligible events over the next 128 ticks before
performing the same intervention. Every colony supplied one event.
This changes both elapsed time and sampling.

The [later results](later.json) yielded 73 such wrong guesses for
9300204. Keeping its preference gave 158 versus 153 births. The
other background gave 145 versus 152. Neither difference was
convincing. In the clean colonies the differences were minus 55
and minus 52. With a correct prior and an isolated error the exposed
differences were plus 21 and plus 18. With a correct prior and a
real change they were minus eight and minus 17. These subgroups
depend on the true environment. The organism was never given that
information. The three-digit labels in the evidence record the
correct prior, change and misleading payment, in that order.

The ability to tolerate exceptions can protect a useful belief or
prolong a bad guess. Separate experience since birth from the age of
the colony before attributing these results to confidence or learning.
