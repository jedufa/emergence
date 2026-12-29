# One transferred controller revises what a pause predicts

[Protocol](PLAN.md) · [Results and fingerprints](results.json) · [Supplement](HISTORIES.md) · [Two example lives](timeline.json) · [Roadmap](../../../../../../../../../ROADMAP.md#start-here)

An evolved four-state table controlled the actions of four isolated
historical W32 bodies. Food could switch scent after a pause or keep
the same scent. Twice per test the rule changed without warning.

**All 16 copies on each schedule chose wrongly at the first return
after each rule change. All chose correctly on each of the next three
returns.** Across both schedules, changing only the remembered rule
before one pause reversed the next action in all 384 paired tests.
That change helped when the old rule had just become wrong.

This is a transfer of a selected digital controller into a known
physical test. One genotype supplies every result. Neither 384
interventions nor repeated starts constitute independent origins.
The body never had to evolve the readout or pay for new circuitry.

## What it did

The [population experiment](../PLAN.md) sampled a uniform endpoint
resident in every occupied pool. Slow-change active pool 6000001
drew genome 878175086299854945 at rank 222. It had four copies among
256 residents. The preceding pool's draw failed all 24 relabelings
of the target rule. This draw matches under just the identity map.
The check covers every state, cue and physically possible rise at
the chosen action. A rest always yields no rise.

A low bit specifies which scent to gather. The high bit says whether
to reverse that preference at a blank. A harmful gather flips both
bits. A beneficial gather and a signed rest preserve both. The
readout senses only the cue and whether energy rose. The matching
simple adaptive rival derives the same updates from its own action
and observed rise. It and the edit-then-restore control reproduced
the entire intact trajectory including private states.

The rule has a vulnerability. Even an initial error about which
scent pays can flip the hypothesis about pauses. Here every pair
of signed offers included both scents. That guarantees an opportunity
to correct a wrong prediction if the body survives. There were no
unrelated shifts in food quality.

## Outcomes

Each schedule crossed both initial signs with both initial rules
on all four bodies. The numbers below count first offers after
pauses, all signed offers, net energy and deaths across the 16
copies. A denominator counts reached offers, including fatal ones.

| Readout | Fixed returns | Fixed signed | Net | Deaths | Variable returns | Variable signed | Net | Deaths |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Intact, sham or exact rival | 152/192 | 778/852 | 1652 | 4 | 152/192 | 776/852 | 1642 | 4 |
| Two readings | 96/192 | 685/852 | 1049 | 4 | 96/192 | 676/852 | 1004 | 4 |
| Erase after blank | 96/192 | 700/852 | 1150 | 4 | 96/192 | 688/852 | 1090 | 4 |
| Hold or switch, start minus | 96/192 | 697/852 | 1137 | 4 | 96/192 | 693/852 | 1117 | 4 |
| Hold or switch, start plus | 96/192 | 697/852 | 1137 | 4 | 96/192 | 701/852 | 1157 | 4 |
| Separate feedback | 84/140 | 380/641 | 7 | 9 | 86/146 | 389/662 | −22 | 9 |

The two fixed rules each correct the preferred scent after harmful
gathers. The two-reading control resets to zero and replays the
last two *observed* cue and rise pairs, including rises which a
reset agent might not have obtained. Separate feedback replaces
rise on voluntary signed gathers with that from one fixed decoy
mapping per body. The true starting conditions are crossed with
each decoy. Survival after that edit can skew comparisons restricted
to reached opportunities.

In both schedules all intact copies preferred the paying sign by
the end of the six initial offers. All choices from the third through
sixth were correct. By return number the intact correct counts were
8, 16, 16, 16, 0, 16, 16, 16, 0, 16, 16, 16. In each changed phase
the intact 48/64 beat the strongest specified nontracking comparator's
32/64 by 25 percentage points with every scheduled return counted.
Separate feedback gave 26/64 fixed and 27/64 variable in each changed
phase. An exact simple adaptive rival ties, so there is no advantage
over that rival.

Each intact schedule had 144 preference changes and 48 mode changes
after 48 harmful gathers. Every copy still alive after two signed offers
following any pause had the correct sign and rule at that point. All
four intact deaths were health losses on tick 63 in body zero, at
the twelfth return. This removed 12 of 864 scheduled signed decisions
per schedule. Native upkeep and action debits are included in energy.
Whole-life net energy was higher than every listed nontracking
control in each body after summing the four starts.

## What the interventions isolate

In each schedule the 192 edits preserved the body, sign preference
and earlier experience up to the blank. The two copies then had
identical current physical inputs. Intact was right on 152 first
offers and the edit was right on 40. At each unexpected change the
edit gained 96 energy units across the 16 immediate comparisons.
At each of the following three returns intact gained 96. These are
separate experiments at each return. They cannot be concatenated
into a projected life.

The [post hoc comparison](histories.json) asks whether natural
histories also separate. Each schedule gave 96 pairs matched on
body, return index, preferred sign before the blank, last two actual
cue and rise pairs, and current cue. In 88 the modes and actions
differed. Both choices were correct in 72 such pairs and wrong in
16. Those matched readings alone cannot reproduce every action.
Requiring all current feature bins left only eight pairs. None
differed in action, even before requiring exact physiology. This
observational test leaves a shortcut through physiological inputs
open. The transferred policy itself has those other weights zeroed.

## Records and reproduction

In the [results](results.json), each life follows the top-level
column order. A plus is correct, a minus is wrong, and a dot means
unreached. Signed sequences end at death. The final string on intact
lives marks a better, worse or equal factual action against the paired
edit. E and H indicate energy and health deaths. The 12 intervention
summaries store matched counts, deaths and immediate intact-minus-edit
contrasts. Zero counts can be omitted. Body order follows the original
four [historical entries](../../../../reference/data/8.jsonl).

The [timeline](timeline.json) uses the third body on the fixed tape,
starting with negative food. Each tick shows pre-choice preference
and belief, the action, the actual energy change and post-choice
state. Mode and belief use zero for stable and one for reversing.
Offset minus one marks a blank. Its paying sign is given before
the possible switch. Each edit belongs only to its own matched return.

Two temporary CPU builds reproduced the archived stock-eight bodies
and yielded byte-identical traces. A separate scalar reader checked
the original body dynamics, native scores and costs, private state
transitions and all edits. To rerun from the repository root use a
fresh private folder outside the checkout.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.native
p=examples/research/duet/autopilot/lifetime/d2/colonies/shifts/native
d=$(mktemp -d)
python3 -BS -m "$m.native" "$d"
python3 -BS -m "$m.audit" "$d" > "$d/results.json"
python3 -BS -m "$m.histories" "$d"
for f in results histories timeline; do cmp "$d/$f.json" "$p/$f.json"; done
python3 -BS -m unittest "$m.test_native"
```
