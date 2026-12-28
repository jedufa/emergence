# Where timing changes became possible

D3-C, exploratory accounting after the [matched experiment](README.md).
The [registration](PROTOCOL.md) preceded the [roadmap](../../../../../../../ROADMAP.md#d3-evolvable-computational-organization).
The six survival tests stand as registered. Neither this opportunity
analysis nor the power calculation below was registered for that panel.
The CPU runner took 863.1 seconds through the eight alternate checks on
four workers. A separate [alternate replay](crosscheck.py) later matched
all 576 histories, with ordered CSV SHA-256
`2f9d8c3cff700ed856fb8eaac32ec1531a9934170c2d28798fd27c26560e42f0`.
These are two builds of the same model. They can share defects.

## Extra inputs also change mutation opportunities

With usable timing, **47.5%** of proposals had an eligible site when the
harvest reading was available, versus **20.6%** with energy alone.
There were 27 and 26 challenge entrants, respectively. All 96 assignments
in each arm count, including histories that ended before any edits.
The [full rows](data/main.csv) retain each founder separately.

| Sensor | Timing | Opportunities | Proposals | Eligible | Edits | Expressed | Inherited | Charges |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Energy | Ordinary | 0 | 0 | 0 | 0 | 0 | 0 | 9,688,564 |
| Energy | Paid sham | 8,644,904 | 269,870 | 73,021 | 42,829 | 36,487 | 1,430,883 | 11,922,771 |
| Energy | Usable | 8,578,370 | 267,494 | 55,090 | 32,831 | 28,756 | 872,327 | 9,758,614 |
| With harvest | Ordinary | 0 | 0 | 0 | 0 | 0 | 0 | 9,906,555 |
| With harvest | Paid sham | 8,559,792 | 267,937 | 104,578 | 61,526 | 52,717 | 3,352,874 | 15,335,240 |
| With harvest | Usable | 8,936,486 | 278,903 | 132,583 | 79,901 | 65,455 | 5,756,213 | 20,527,118 |

Each birth in the two timing arms supplies two strand transmissions. A
proposal needs a nonzero inherited input still present in the child.
A proposal clamped at its current limit does not count as an edit. The
[code](../inherit.hpp) counts inherited positive timings at individual
sites before new edits. An expressed edit changes the resolved timing
when individually reversed at birth. Paid sham can express and pay for a
timing even though scoring ignores it. Charges count paid energy units
across the entire development, including the cost of the rows themselves.

These are event totals. A long-lived history with many births contributes
more events. Different trajectories can themselves generate differences
in eligibility. Those rates do not estimate the causal value of an
individual edit.

## A changed choice need not sustain a population

| Input and timing | Any timing edit | Any sampled choice | Changed on flattening | Changed on reading replacement | Responsive at entry | Survived |
|---|---:|---:|---:|---:|---:|---:|
| Energy ordinary | 0 | 25 | 0 | 12 | 9 | 0 |
| Energy paid sham | 28 | 26 | 0 | 12 | 9 | 0 |
| Energy usable | 28 | 26 | 24 | 18 | 15 | 0 |
| With harvest ordinary | 0 | 25 | 0 | 22 | 20 | 7 |
| With harvest paid sham | 30 | 26 | 0 | 21 | 21 | 8 |
| With harvest usable | 30 | 27 | 27 | 27 | 27 | 22 |

Each number counts histories out of 96. Probes compare winning actions
at the sampled late-development decisions. Replacement targets the
third harvest or fourth balance, so the two probe types differ. Responsive
means at least one agent had a nonzero response to a unit impulse at the
target age on a row with a motor contrast. This is measured at entry.
No individual must persist from the sampled window to entry.
Across the 96 energy-only delay histories, 24 had an action switch on
flattening and **none** survived. Changed behavior alone cannot diagnose
adaptation. The [balance diagnostic](balance/PROTOCOL.md) examines a
different, earlier history.

## Sensitivity for planning

A 96-founder screen with six adjusted sign tests may easily miss an
effect. To illustrate, suppose 20% of pairs are discordant and three
quarters of those favor the predicted arm. Per-comparison detection
probability is about 27% at 96 founders, 65% at 192 and 96% at 384.
These hypothetical values say nothing about the truth of a null result.
The next [signal test](signal/PROTOCOL.md) has its own effect, power
calculation and independent keys. Both conditions enable the same
receptor and timing rules. Only one receives the signed reading.

Reproduce from the source root with the following commands.

```sh
python3 -BS -m tools.eiel assist investigate delay --opportunities
python3 -BS -m tools.eiel assist power --non-tie-rate .20 --positive-share .75 \
  --predicted-positive --assigned 96 192 384 --family 6
```
