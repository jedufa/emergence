# Living W32 probe v1

The first obstacle was survival. **Three of four historical individuals
ran out of energy under both initial mappings.** One individual entered
with 119 energy and lived through both changes in both copies. None of
the eight switched copies rested. The controls demonstrate a functioning
cue and consequence channel. This pilot cannot establish learning.

The [frozen plan](PLAN.md) chose the first four populated young-agent
rosters in [the late census](../longitudinal/README.md). Each archived
UID survived the four intervening ticks. Each world had 511 peers removed
from the isolated evaluation copy. The native age limit allowed at least
286 further ticks at entry. The longest schedule used 72 ticks.
There were no births, mutations, resurrections or substitutions.

## Where the energy went

Both polarities of the switch arm are shown. Exposure includes every
live decision, including the terminal action. Negative balances are the
physical values written on the terminal tick.

| UID | Age | Energy at entry | Scheduled ticks | Live ticks, − / + | Final energy, − / + |
| --- | ---: | ---: | ---: | ---: | ---: |
| 174437 | 30 | 42 | 64 | 42 / 33 | −2 / −4 |
| 164608 | 20 | 40 | 72 | 30 / 39 | 0 / 0 |
| 168921 | 56 | 44 | 72 | 40 / 26 | −3 / −3 |
| 169280 | 120 | 119 | 72 | 72 / 72 | 33 / 21 |

Across 354 live switch-arm ticks there were 335 gathers, 19 moves and
zero rests. The 165 good and 170 harmful gathers transferred +990 and
−1,020. Activity cost 354, movement cost 60 and controller upkeep cost
4, leaving **−448 net energy** across the eight copies. Offering balanced
signs while gathering almost every tick does not pay those costs. A
death after a harmful gather still contributes both the cost and intake.

| First 16 scheduled in each phase | Correct / scheduled | Correct / live | Correct in last eight / scheduled | Copies never reaching 6 of 8 |
| --- | ---: | ---: | ---: | ---: |
| Initial | 62 / 128 | 62 / 128 | 30 / 64 | 7 / 8 |
| First reversal | 30 / 128 | 30 / 64 | 15 / 64 | 6 / 8 |
| Second reversal | 15 / 128 | 15 / 32 | 8 / 64 | 8 / 8 |

A reversal changes which scent indicates good food. An unseen hazard
turns the agent's own harvest into a gain or a loss. Rest physically
avoids that loss. Death and all other actions score zero. Under the
same schedule the scrambled arm had 25 and 15 correct after the two
changes, the steady arm 28 and 15. The last 32 live opportunities came
from just one UID. No causal inference or significance test is warranted.

## What the controls establish

- All 40 separate fixed-policy checks passed. A single scent coefficient
  could elicit either rest or gather. Changing hidden spoilage at an
  identical current observation changed actual intake while preserving
  the scores and action. The checks include all seven native actions
  and a fatal negative balance.
- Each surviving historical subject updated its own recurrent state
  from its resulting energy. Both native builds and a scalar calculation
  agreed on inputs, private updates and scores. The absent post-death
  update was checked too. Across all six arms, 48 copies yielded 2,106
  live decisions.
- Reversing the scent feature alone in a scalar calculation would
  change six of the 354 switch decisions. The real controller has a
  direct policy route from scent. The recurrent input remains energy.
  **Every exposed switch occurred with zero private values already.**
  Reset and sham equality therefore cannot establish a memory effect.

This treatment replaces local scarcity and scent, preserves other hazards
and removes competition and mating. Offered outcomes are balanced per
packet. The actions determine the realized feedback distribution, and
the packet structure admits timing shortcuts. The small historical panel
and repeated branches are for engineering only. The
[stock comparison](SUPPLY_PLAN.md) isolates a possible supply effect.

## Replay and inspect

Run from the repository root with Python 3 and g++.

```sh
python3 -BS -m examples.research.duet.autopilot.lifetime.ecology.run
python3 -BS -m unittest examples.research.duet.autopilot.lifetime.ecology.test_ecology
python3 -BS -m examples.research.duet.autopilot.lifetime.ecology.run --replay
```

The first command expands saved evidence, checks identity, controls,
score arithmetic, action selection, energy, private feedback and all
denominators. The last command also rebuilds the two disposable native
trees, repeats every development, checks archived entry and prior hashes,
and requires byte agreement with the saved evidence. Use
`--record --folder DIR` to recreate a separate immutable copy.

- [Branch table](data/branches.csv) records actual exposures and costs.
  Suffixes 0, 1, 2 mark phases. A zero six-of-eight time means never.
  The two switch columns mark scheduled boundaries even for steady
  controls. The terminal tick counts as live. The 16-tick windows are
  nested in the full energy ledger.
- [Summary](data/summary.json) contains aggregate counts, receipt hashes
  and translation-unit source identities. A complete copy saw every
  scheduled choice.
- [Receipts](data/receipts.jsonl) contain one origin per line. Each
  branch has its own sequence of indices into a shared step list, saving
  identical records once. In [run.py](run.py), `unpack` decodes each
  step and `audit` expands each path using the archived strands. This
  returns the exact physical trace, including cue, hidden offer, age,
  UID, balances, private values and scores. [probe.cpp](probe.cpp)
  performs the native intervention and checks lifetime events.
