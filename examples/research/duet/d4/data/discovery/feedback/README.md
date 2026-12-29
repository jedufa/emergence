# The survivor depended on the energy gain from a meal

**Discovery case 1141044428.** On scattered cells with eight-tick rank
changes, this population reached the end of both 14,400-tick challenges
using only its two most recent private energy readings at each decision.
With only the latest reading it died in fewer than 1,000 ticks. With a
constant stream it also failed, despite retaining recurrent timing.

| Private readout used for action selection | Original field | Shifted 16 columns |
| --- | ---: | ---: |
| Exact replay | 493 alive | 512 alive |
| One reading | Extinct at 653 | Extinct at 929 |
| Two readings | 512 alive | 484 alive |
| Three readings | 512 alive | 512 alive |
| Six readings | 497 alive | 465 alive |
| Always 30, repeated since birth | Extinct at 879 | Extinct at 913 |
| Omit the latest harmful intake term | 512 alive | 512 alive |
| Omit the latest beneficial intake term | Extinct at 816 | Extinct at 1,027 |
| Omit either intake term | Extinct at 805 | Extinct at 1,002 |

The last three tests change a single reading **at the next decision**
after a nonempty bite. They leave the organism's real calories, prior
private values, native current observations, fees and future circuit
updates intact. The newest observation used to reconstruct that one motor
output is adjusted to remove just the signed intake. A changed action can
of course alter every subsequent interaction.

In both placements the first decision affected by omitting a gain was
UID 173268, at challenge step zero. After a gain of seven food units it
gathered again. The altered readout rested. With the harmful intake term
omitted, the first differences arose at steps 25 and 49 in other actors.
Both the number of intervention opportunities and their effects differ.
Two readings sufficed for survival in these tests. They did not reproduce
the original trajectory or prove two is a universal minimum.

The selected population was the sole survivor among seven entrants in
both intact positions. All six others died under every tested readout.
The [two pilot entrants](../../pilot/feedback/feedback.csv) also died
throughout. Different positions are repeated observations on one lineage.
This is evidence that recent private feedback can affect population
persistence. Neither individual learning nor generality follows.

Both builds agreed byte for byte on all 126 discovery copies including
terminal states and first action changes. Replay and latest-only matched
the [earlier controls](../exceptions/README.md) independently. The
constant stream starts at birth even for older individuals. An eligible
subject on later steps is the same UID, with its own age and inherited
circuit. The billing rule is shared.
A matching UID with the same width on the same tick pays the same fee.
Births and deaths can change the roster and total charges even when both
populations persist. In the original placement, replay cost 233,925 units
and the two-reading branch cost 200,179.

[Protocol](../../../FEEDBACK.md) · [All branches](feedback.csv) ·
[Counts](audit.json) · [Alternate build](receipt.json) ·
[Primary build](main-receipt.json)
