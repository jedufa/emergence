# A single transition separates remembering from reacquiring

[Planned experiment](PLAN.md) · [Selected tables](selected.json) ·
[Full results](results.json) · [Native test](../interrupt/PLAN.md)

The best [binary rule](../bit/README.md) can reconstruct its next
preference from just its last cue and whether its energy rose. Introduce a blank observation
and the value of retaining the older mapping becomes measurable.
Here blank means zero scent. Gathering costs energy there, while
resting still costs upkeep. The controller must decide and update.

After extending the previous rule with inactive entries for zero
scent, **one table edit increased training energy from +1,440 to
+1,981.** It changes the next state for one situation. When the
state is one, the cue is blank and energy fails to rise, keep the
one instead of writing zero. No action bit changed. The transition
now preserves either mapping through a blank.

## Search and controls

Select on net energy alone across 2,694 ticks in 16 paired schedules.
No death or ceiling in this ledger. A native replay tests these
additional constraints separately.

| Tables | Codes | Best energy | Ties |
|---|---:|---:|---:|
| Unrestricted | 262,144 | +1,981 | 16 |
| One linear scent slope per state | 147,456 | +1,981 | 16 |
| Common slope with state-dependent offset | 114,688 | −1,501 | 32 |
| Update sees only current cue and gain | 2,304 | +1,440 | 2 |
| Update cannot see gain | 2,304 | −2,694 | 104 |
| Update cannot see cue | 576 | −1,724 | 1 |

Every full optimum rests at zero and preserves both states there.
The 16 codes differ only on four unreachable gains while resting.
From the previous selected binary rule the sole improved bit adds
256 to transition 1168. The frozen one-step comparator uses 1170.
Its difference from 1168 is on an unreachable gain at rest.

## Same information, different interruptions

In 128 new pairs, present 24 informative cues per phase with a pause
after the first 12. Reverse twice per lifetime. Use the same informative
observations and both starting polarities across every delay. Only
the delay changes, so the rows cannot be pooled as independent evidence.
The full rule made 17,099 correct choices of 18,432 in every row.
On positive delays the one-step rule made 16,322. With no pause all
actions of these two rules coincide.

| Blank ticks per pause | Full net | One-step net | Additive net | Full first correct /768 | One-step first correct /768 |
|---|---:|---:|---:|---:|---:|
| 0 | +19,703 | +19,703 | −12,699 | No pause | No pause |
| 1 | +18,935 | +14,282 | −9,446 | 768 | 384 |
| 4 | +16,631 | +11,978 | −11,750 | 768 | 384 |
| 12 | +10,487 | +5,834 | −17,894 | 768 | 384 |
| 32 | −4,873 | −9,526 | −33,254 | 768 | 384 |
| 64 | −29,449 | −34,102 | −57,830 | 768 | 384 |

Each of the 384 distinct phase prefixes presented both signs in its
first 12 informative observations. A wrong initial preference must
therefore lead to gathering on the currently harmful sign before the
pause. The loss corrects the preference. It then stays correct until
the next reversal. The perfect first-choice counts follow from that
coverage and the rule. They are not estimates for arbitrary schedules.
The two polarities make resetting to a fixed preference exactly 50%
correct at the first opportunity.

Clearing the full rule at each pause end exactly reproduced the
one-step net and decisions. Relative to intact performance it spoiled
384 first answers, helped none and left 384 unchanged at each positive
length. This is a result on fixed schedules. If the mapping changes
during the pause, carrying an old answer can hurt. Correct memory
does not ensure survival. Here each extra blank costs one unit and
there are 768 pauses.

## Accessibility

A reverse search follows allowed one-bit edits among the 147,456
row-monotone codes. Some strictly improving route exists from 121,416
of them, rising to 137,648 if equal returns are accepted. Extending
4,096 binary codes with inactive blank entries leaves 2,304 legal
codes and excludes 1,792 with a nonmonotone action row. Of these
2,304, a strict route exists for 1,498, and a weak route for 2,116.
Blank needs a neutral step. Existence of a path is distinct from
finding it under selection in a population. These bits are part of
the test instrument. There is no production genome change.

Run `python3 -BS -m examples.research.duet.autopilot.lifetime.d2.ternary.run`
from the repository root with a C++17 compiler. The runner compares
the ordered score digest, frozen choices, graph and transfer ledger.
The [unit tests](test_ternary.py) independently enumerate the common
slope masks, check every update restriction and exercise a case
where clearing the stored preference helps.
