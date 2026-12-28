# Food stock changed the choice even at identical harvest size

**Every one of 192 paired copies made a different choice within 13
ticks of lowering the visible stock.** The amount available per gather
remained six throughout. At the first different action, the abundant
reference gathered in every case. The lower-stock copy rested in 66
cases and moved in 126. All first differences occurred before the
first reversal, with identical prior action and feedback histories.
These copies represent just four archived individuals.

The [frozen follow-up](SUPPLY_PLAN.md) repeated both builds and all
controls at each stock. The 192 additional trajectories produced 9,406
native decisions. Each row below summarizes eight switched copies,
one of each polarity for each UID. Net includes all ticks, harmful
harvests, activity, movement and upkeep. The reference stock varied
from 76 to 159 over its recorded opportunities.

| Stock at choice | Live decisions | Rest | Gather | Move | Earned | Lost | Other costs | Net | Completed / 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 444 | 398 | 10 | 36 | 30 | 30 | 172 | −172 | 6 |
| 16 | 417 | 331 | 47 | 39 | 132 | 150 | 208 | −226 | 5 |
| 32 | 344 | 138 | 125 | 81 | 372 | 378 | 465 | −471 | 1 |
| 64 | 327 | 18 | 260 | 49 | 762 | 798 | 471 | −507 | 0 |
| Abundant | 354 | 0 | 335 | 19 | 990 | 1,020 | 418 | −448 | 2 |

## Survival and feedback diverged

At stock 8, all six completers went through their entire schedule
without gathering once. The last 96 live choices in the second reversal
window were all rests. A high survival rate alone would have promoted
a setting in which the surviving agents never experienced the hidden
harvest sign. At stock 64, all eight died of energy loss.

Each cell combines both polarities and four UIDs, with 128 scheduled
choices per reversal. The live denominator counts terminal actions.

| Stock | First reversal correct / 128 | Gathers / live | Second reversal correct / 128 | Gathers / live |
| --- | ---: | ---: | ---: | ---: |
| 8 | 46 | 0 / 96 | 48 | 0 / 96 |
| 16 | 36 | 2 / 80 | 40 | 0 / 80 |
| 32 | 28 | 17 / 70 | 8 | 2 / 30 |
| 64 | 33 | 59 / 78 | 3 | 7 / 16 |
| Abundant | 30 | 58 / 64 | 15 | 30 / 32 |

The following checks are exploratory. Only one of the 40 switched
copies across the five settings completed the schedule and used both
gather and rest in each post-change window. UID 174437 at stock 32,
initial polarity −1, scored 9 and 6 of 16 and lost five energy overall.
The corresponding neutral-cue copy scored 7 and 11 and gained five.
Resetting private values at the boundaries never changed a switched
copy's action sequence. This comparison provides no evidence of
within-life learning. Any next feasibility screen should measure
actual post-change harvest feedback alongside survival.

## Which stock input mattered?

After the run, [a scalar score check](readout.py) used the first
different choice in each matched pair. It changed one or both stock
inputs in the abundant agent's seven recorded scores, using its own
policy weights and holding every other input and private state fixed.

- Swapping native feature 3, the binned stock, alone changed zero winners.
- Swapping feature 15, stock minus impact and eight times terrain,
  changed 104 winners and matched the live lower-stock choice in 100.
- Swapping both recovered all seven live lower-stock scores in every
  pair. In 92 pairs neither input alone recovered the new winner.

The single-input combinations are scoring diagnostics. They can mix
features that never co-occur in a real world. Reused origins, mirrored
polarities and repeated controls make these counts dependent.
[Detailed counts](stock/readout.json) separate the four stock levels.

## How to verify

At each occupied site, a private [stock calculation](stock.hpp) finds
the initial amount needed for the native site update to produce the
specified stock. The helper uses current waste diffusion, impact and
growth with the ordinary site random key. Neither action nor spoilage
enters that calculation. The native decision asserts the actual stock.
All four subjects could take six units per gather in every treatment.

Each stock and both builds repeated the original development and
capture checks. [The runner](supply.py) checks all assigned trajectories
and fixture controls, compares each with the matching [baseline](README.md),
and reconstructs the full ledger. Until the first different choice the
paired trajectories must match in identity, age, prior state, location,
energy, actual feedback and every current policy feature except the two
that depend on stock. Subsequent outcomes can include altered movement,
waste and physiology.

From the repository root, run either the evidence audit or the longer
native replay.

```sh
python3 -BS -m examples.research.duet.autopilot.lifetime.ecology.supply
python3 -BS -m examples.research.duet.autopilot.lifetime.ecology.readout
python3 -BS -m unittest examples.research.duet.autopilot.lifetime.ecology.test_supply
python3 -BS -m examples.research.duet.autopilot.lifetime.ecology.supply --replay
```

[Branches](stock/branches.csv) use the original ledger fields plus the
fixed stock, first differing zero-based tick, both actions, reference
stock and gather-minus-rest score margins at that tick. Empty split
fields indicate no different action. [Summary](stock/summary.json)
contains switched-arm aggregates, source identities and evidence
digests. The four stock JSONL files follow the original receipt format.
