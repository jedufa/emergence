# When does the additional memory pay for itself?

[Plan](PLAN.md) · [Results](results.json) · [Independent replay](audit.json) · [Roadmap](../../../../../../../../../ROADMAP.md#start-here)

In slowly changing worlds the controller could afford to spend an
eighth of a tick's upkeep on its extra bit at every step, plus a
whole meal each time that bit changed. It still gained **577 energy
per life** against **344** for the best free two-state rival. When
the same pauses became unpredictable, those prices left **36**
against **310**. A small energy lead without charges in that control
disappeared at the first positive price tested on either axis.

These are isolated digital lives using the colony energy rules.
There is no claim that a bit costs this much in a real device or
animal. No population evolved under the additional charges.

## Whose lives count

Of the 1,024 slow-change [confirmation pools](../confirmation/PLAN.md)
with duplicated founders, 115 were extinct at the final checkpoint,
828 supplied a nonmatching uniform draw and 81 supplied an exact rule
tracker. All 81 entered. The unrestricted founder arm is separate.
The selected genotypes were distinct but their actions fall into only
four starting interpretations, with 22, 21, 22 and 16 pools. A
cost-matched direct implementation of the simple adaptive rule is
equivalent by construction and replay.

Each draw faced the same 32 new cue tapes in all four hidden starting
conditions per environment. Thus each line below covers 10,368 copies
with 3,324,888 signed opportunities and 655,452 first offers after
a pause. Repeated copies share tapes. The two environments share cues,
pauses and underlying change draws. They differ in whether each pause
changes the rule with probability 1/16 or 1/2.

| Environment and price | Net per life | Survived | Missed signed | Missed returns | Correct returns |
|---|---:|---:|---:|---:|---:|
| Slow, free | 662.85 | 10,368 | 0 | 0 | 604,004 |
| Slow, combined | 576.90 | 10,346 | 6,754 | 1,408 | 602,662 |
| Unpredictable, free | 316.91 | 10,330 | 7,822 | 1,346 | 326,360 |
| Unpredictable, combined | 35.79 | 5,805 | 1,080,851 | 212,204 | 219,852 |

A correct return is a gather on positive food or a rest on harmful
food. Misses include all scheduled offers after death. At the combined
price, scheduled return accuracy was 91.95% in slow change and
33.54% in unpredictable worlds. Even free, it was 49.79% in the
unpredictable control. A free tracker changed the rule bit 4.59 times
per life in slow change and 26.51 times under unpredictable change.

## Break-even observations

The primary comparison uses pooled terminal minus initial energy,
including the entire lethal payment. A tick costs one, a gather one
more, a meal adds or removes eight. Extra storage is charged every
tick. Only a change to the remembered rule incurs an extra update
fee. Changing the preferred sign costs no extra. The extra fees can
end a life immediately. They are charged on logical operations,
independently of the genome's physical bit layout.

- With slow change, storage alone kept a net lead at 13/16 energy
  per tick and lost it at 14/16. Every tracker survived both prices.
  Updates alone kept a lead at 34 per change and lost it at 36,
  a bracket of 4.25 to 4.5 meals.
- With unpredictable change the respective brackets were zero to
  1/16 per tick and zero to two per change. There was one crossing
  in each of the four sampled comparisons.
- As a descriptive survival check, in slow change the update-only
  survival lead over the energy-winning free rival disappeared
  between 20 and 22 per change. At 34 the tracker still won on
  energy but only 7,213 copies lived through the test, against the
  rival's equivalent 9,477. Survival and total energy answer different
  questions. No threshold between sampled prices is asserted.

## Rivals

Among all 10,816 effective free two-state threshold tables, the
unique slow-change winner was the simple always-switch policy starting
negative. Always holding with the better start gained 337.50. The
unpredictable environment had two winners tied at 310.44. The best
table in each environment was chosen after seeing all those outcomes.
Each used one policy throughout its panel. There was no selection
among trackers on the test tapes.

At the combined price, an active bit updated as usual but ignored in
favor of holding or always switching gained 106.43 or 106.40 under
slow change. Under unpredictability they gained 31.24 or 38.98.
The prices are equal, while realized operation counts can differ.
A free eight-state rival that uses gap parity achieved up to 658.24
in slow change. The charged tracker does not beat that free adaptive
rival. All four tracker starting groups beat the free two-state
envelope under slow change at the combined price.

## Reproduction and data

The Python reader checks every sampled ID against the pinned ledger
and all-state certificate. It reuses event prefixes across prices.
Even the largest tick fee leaves a good gather positive. A resting or
harmful action cannot produce a rise. The update fee follows this
observation. Hence added costs can shorten the path without changing
any pre-death decision. A separate C++ reader paid both fees in real
time on the original raw tables for all 2,363,904 life runs and
agreed on all 13 counters aggregated by genome, price and environment.

The columns in [results.json](results.json) order all score arrays.
Each free score and each element of `switch` covers 128 copies.
The tracker and blind totals weight those starts by assigned pools.
Subtract reached counts from `opportunities` times the corresponding
weight to recover misses. Values ending in 16 count sixteenths of
one energy unit. Oracle `best` is whole energy over 128 lives.
`margin16` compares the weighted tracker to 81 copies of this sum.
The tick price `h16` uses sixteenths and the update price `w` whole units.
Each oracle row lists its three-bit action mask and transition mask
indexed by cue then energy rise.

From the repository root, use a temporary folder for the checks.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.price
p=examples/research/duet/autopilot/lifetime/d2/colonies/shifts/price
d=$(mktemp -d)
python3 -BS -m "$m.price" > "$d/results.json"
cmp "$p/results.json" "$d/results.json"
python3 -BS -m "$m.audit" > "$d/audit.json"
cmp "$p/audit.json" "$d/audit.json"
python3 -BS -m unittest "$m.test_price"
```
