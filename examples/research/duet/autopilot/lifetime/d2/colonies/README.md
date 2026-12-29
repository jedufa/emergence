# After the pause · What evolution supplied and what a cell acquired

29 December 2026 · [Roadmap](../../../../../../../ROADMAP.md#start-here) · [D2](../README.md) · [Recorded life](extra/descent/README.md) · [W32 challenge](extra/witness/README.md)

**A cell evolved a way to switch food preference once when food vanished,
however long the pause lasted.** A bad meal also changed its preference.
The genome specified how to respond. The cell had to find out which
scent currently paid through its own meals. Offspring started with
fresh memory. No controller was inserted into the evolving populations.

The clearest case came from pool 5000345. Its sampled cell had two bits
of memory. It could store which food it preferred and whether it had
already switched during a pause. We followed the line through 916
generations. It gained the exact behavior, lost it twice and regained
it twice. Of nine times food returned in the cell's recorded life,
it chose correctly eight times. Keeping the preference from just before
each pause would have given **one** correct choice on those same offers.
Each comparison replaces one decision. None predicts a second lifetime.

The strongest limit comes from [transferring the same rule](extra/witness/README.md)
to four isolated W32 bodies with unfamiliar pause lengths. The rule
made 70 of 70 reached return decisions correctly when pauses predicted
a reversal. It got **zero of 70** when food stayed the same across a pause.
Two of 72 scheduled decisions went unreached in each condition. Erasure
gave 35 of 70 in each. A simple rule that switches once matched every
trajectory. The individual never learned which kind of world it was in.

## Why these experiments

In [historical W32 copies](../tails/README.md), older experience changed
120 decisions after two common updates, including 35 improvements and
38 losses. In [D4](../two/README.md), only 21 of 52 origins with a
positive energy difference against one recent reading kept a positive
difference against two. Both findings motivate a stricter comparison
against simple behavior using recent information.

We built a separate CPU experiment. Each cell has a private food supply,
two possible scents, and a hidden paying scent that can change. It pays
to stay alive and to gather, splits energy to reproduce, and competes for
space. Mutations can change which action each state favors and where
the cell goes next after an offer and an observed energy change.
The memory architecture and food channels are supplied. Births never
use a diagnostic score. This is a test of what selection can discover
under those conditions. It makes no claim of spontaneous origin in the
production W32 or D4 genome. We did not price extra hardware separately.

## Evidence in order

1. [Pilot](PLAN.md) and [all outcomes](discovery.json). In 128 mutating
   pools with random interruptions, 32 remained occupied. A single
   random draw passed an imposed 16-answer test in 28, versus nine
   without mutation and 24 without interruptions. Thirteen passed the
   stricter voluntary test. Three of those came from the 29 pools with
   no founder passing even the imposed test. [Inspecting the draws](LINEAGE.md)
   revealed a false positive that could never reach its second state
   through its own actions. It also exposed a recurring strategy. Keep
   a preference through rests and change it after a harmful harvest.
2. [Replication](replication/README.md). In 512 fresh pools with random
   interruptions the imposed test yielded 137 passing draws with
   mutation and 62 without it. The prediction that interruptions would
   enhance this endpoint failed. Uninterrupted mutation yielded 143.
   The [separate prediction](POLICY.md) about the persistent strategy
   held. The [exact behavior](policy.json) counts were 131, 41 and 30
   respectively. In 95 of the 131, no founder matched either orientation.
   The voluntary screen yielded 52, 17 and 10. All 52 followed that
   simple strategy and 39 came from pools lacking it at the start.
3. [Native transfer protocol](TRANSFER.md) and [results](transfer.json).
   All 32 surviving pilot draws from the interrupted mutation arm
   entered four W32 bodies, two food polarities, two schedules and
   seven conditions, giving 3,584 dependent trials. Nine draws passed
   in these bodies. All nine also passed in the small ecology. Across
   all draws the simple last-informative-harvest competitor had higher
   net energy than the intact tables on both schedules. On the regular
   schedule the totals were 23,328 versus 18,805. On the irregular
   schedule they were 28,860 versus 23,163. Two builds agreed and a
   separate reader reconstructed the actions and costs.
4. [Change what happens during a pause](change/README.md). Evolution
   favored preserving, toggling or resetting a preference in different
   worlds. With one bit, toggling twice brings a cell right back to
   where it started. [Forgetting](change/reset/README.md) helped when
   the old information had become misleading.
5. [Duplicate the memory states](extra/README.md). The duplicate began
   with the same behavior. A matched control carried the same genome
   and mutation opportunities with the new bit disabled. In the first
   test 29 populations had exact carriers for gaps of two and four.
   None of the 961 carriers passed all three new lengths. A [fresh test](extra/MIXED.md)
   found the full rule in seven of 512 populations with varied lengths,
   two of 512 with even lengths and zero in both masked arms. The
   difference between seven and two was inconclusive. The seven had
   209 related carriers among 22,012 residents in 86 occupied pools.
   Only one uniform draw per occupied pool was taken. The single hit
   became the case study above.

The six stages of population generation used 128 + five groups of 512
distinct founder pools, 2,688 in total. With paired environments and
controls these produced 512 + 3,584 + 4,096 + 1,024 + 1,024 + 2,048 =
12,288 population runs. Replays, multiple checkpoints and detached
tests add no independent starts. [Remote GPU evidence](../../../../experience/erg_memory/d2/parts/README.md)
uses a different supported experiment measuring population duration.

## What would change the conclusion?

Change whether a pause predicts reversal during the same lifetime.
Hold the current scent, recent experience and physiology fixed at
diagnostic choices. Test whether earlier outcomes can change how
the next pause is interpreted. Compare against keeping, resetting,
alternating and switching once, and against a short history that tracks
the last informative change. Require a physical benefit, including
the cost of mistakes, on fresh worlds. A longer life or a new internal
state alone cannot answer that question.

## Reproduction

Use the repository root with Python 3.10 or later and g++.
The commands below regenerate the pilot, recount archived endpoints
and verify the W32 transfer on new temporary files. Additional commands
for each independent population study appear in its linked report.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies
q=examples/research/duet/autopilot/lifetime/d2/colonies
work=$(mktemp -d)
g++ -std=c++17 -O3 "$q/evolve.cpp" -o "$work/evolve"
"$work/evolve" > "$work/pools.csv"
cmp "$work/pools.csv" "$q/pools.csv"
python3 -BS -m "$m.experiment" > "$work/discovery.json"
cmp "$work/discovery.json" "$q/discovery.json"
python3 -BS -m "$m.strategy" > "$work/policy.json"
cmp "$work/policy.json" "$q/policy.json"
native=$(mktemp -d)
python3 -BS -m "$m.native" "$native"
python3 -BS -m "$m.audit" "$native" > "$work/transfer.json"
cmp "$work/transfer.json" "$q/transfer.json"
python3 -BS -m unittest discover -s "$q" -t .
```
