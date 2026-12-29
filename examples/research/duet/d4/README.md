# D4 · Food quality, memory and ecological transfer

**[One population evolved an energy comparison that mattered for survival.](data/comparator/README.md)**
It began without private rows. By the challenge, 317 of 512 organisms
carried a two-row circuit favoring another harvest after an energy gain.
Silencing that row's direct output led to extinction in both placements.
This is one selected origin. Independent replication and lifetime
learning remain open.

**Where and when food stays safe changed what evolution could sustain.**
In the first 64 paired founders, 26 populations persisted when safe sites
were stable and clustered, with slow recovery. Keeping the same food
quality values but scattering them across the grid left one. Silencing
private controller output during the original static challenge cost no
population its survival. That changes how we interpret the survival gain.

[Research handoff](HANDOFF.md) · [Roadmap](../../../../ROADMAP.md#d4-a-world-in-which-richer-behavior-can-pay) · [Replay](REPLAY.md) · [Founder reservations](reservations/README.md)

## What changed in Duet?

The existing W32 model already depletes food, replenishes it, delays
part of the local environmental impact, and hides spoilage before
gathering. A bite costs a tick and energy. A harmful one also destroys
food and lowers the organism's balance. Movement and private controller
processing have their ordinary costs. D4 keeps those channels and the
existing reproduction, mutation and controller architecture.

| Independent switch | Physical effect |
| --- | --- |
| Slower recovery | Below 32 food units, halve positive net growth, rounding up. |
| Persistent quality | A separate field key assigns a hidden quality rank to each 2×2 patch. A higher risk threshold spoils more ranks. |
| Seasons | Exchange one unit of potential growth between complementary bands. Redraw quality at epoch boundaries if persistence is enabled. |

The [configuration and schedule](ecology.hpp) drive the [native habitat](native.hpp).
The [observer](observe.hpp) measures behavior outside the action rule.
No intelligence, exploration, learning or transfer score enters reproduction.
With the switches off, the [CPU checks](data/verification/README.md)
reproduce historical states and counters. The [cost study](data/performance/README.md)
found no extra persistent per-site state for the primary ecology.
Additional schedules are isolated diagnostics. CUDA qualification remains open.

## What did the organisms do?

| Question | Strongest observation | Interpretation |
| --- | --- | --- |
| Can information pay? | A designed three-row circuit retained 48 of 64 isolated copies versus 21 with only the latest reading. | [Physical opportunity](data/witness/README.md) exists in the native architecture. [Rest alone](data/calibration/README.md) kept 60 alive for this short interval. |
| Does evolution survive the higher pressure? | Existing 0, slower recovery 0, persistent quality 27, both 26 out of 64. | [Full discovery](data/discovery/README.md) includes every early loss. [Founding placement](data/placement/README.md) can change who establishes. |
| Is the advantage spatial or temporal? | Fixed clusters 26, scattered 1, rapidly rotating clusters 0, rotating scattered cells 1. | [Equal hazard counts](data/discovery/structure/README.md) show that the large advantage requires both properties here. |
| Is private history necessary? | All 53 persistent entrants survived without private output on static maps. Moving maps produced gains and losses. | [Challenge branches](data/discovery/challenge/README.md) and [624 individuals](data/discovery/individuals/README.md) reveal some choice sensitivity. There is no demonstrated lifetime learning. |
| Does a changing upbringing help? | On three transfer tests, 6 fixed, 12 ordered and 11 permuted populations passed all three out of 64. | [Population transfer](data/discovery/histories/README.md) improved in discovery. The pilot went the other way. |
| Did individuals become generalists? | Of 208 sampled carriers per history, 19, 17 and 18 gained energy across all rules at two or more sites. | [Clean individual tests](data/discovery/garden/README.md) found more one-site successes after moving conditions. The signal did not extend to multiple sites. |

[Reciprocal transplants](data/discovery/transplant/README.md) suggest
that transfer to repeated remapping mostly followed the population.
[The strongest exception](data/discovery/feedback/README.md) used recent
feedback in a harsher regime. Its response was profitable when a site
stayed safe and could misfire when [the quality changed](data/discovery/meals/README.md).

## How to read the evidence

Start with the [original design](PLAN.md), [16-founder pilot](data/pilot/README.md)
and [64-founder discovery](data/discovery/README.md). Each founder
supplies a matched comparison. Replaying a founder in another treatment,
changing its field, sampling its offspring or rerunning another CPU build
never increases the number of independent origins.

The exploratory studies reuse these founders. They cover [time and
space](STRUCTURE.md), [developmental histories](HISTORIES.md),
[individual inheritance](GARDEN.md), [environmental carryover](TRANSPLANT.md)
and [unusual survivors](EXCEPTIONS.md). The separate 64-founder
replication panel is still unopened. No GPU assignment was launched.
