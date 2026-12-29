# How much can the retained bit pay?

29 December 2026 · [Plan](PLAN.md) · [Uncharged interruption assay](../interrupt/README.md) ·
[Roadmap D2](../../../../../../../ROADMAP.md#d2-learning-within-one-lifetime)

When only the full rule paid extra, it still earned more net energy
than the one-step rule at **one unit every four ticks** on the short
schedule and **one every eight** on the long schedule. Those are the
most frequent tested charges that kept the pooled difference strictly
positive for every offset and every slower tested rate. For a strict
advantage in **every individual pairing**, both schedules required a
16-tick interval.

Charging both rules equally preserved the full rule's entire margin
even at one extra unit **every tick**. Both predictions held. These
are hypothetical prices for supplied software on four historical
bodies. They provide no estimate of real hardware costs. The two
schedules also differ in cue order, so this comparison cannot
isolate the effect of pause length.

## Pooled net energy

Each row pools four bodies and two starting polarities. N is the
interval between payments in live choices. For positive N the extra
unit is due when the zero-based tick within the copy modulo N equals
the offset. All offsets 0 through N−1 are included. The clock runs
through pauses and switches. The last column compares charged full
with **uncharged** one-step. Ranges give the extremes over offsets.

| Pause | N | Charges per rule | Full | One-step | Full minus free one-step |
|---|---:|---:|---:|---:|---:|
| 4 | Free | 0 | +724 | +600 | +124 |
| 4 | 1 | 480 | +244 | +120 | −356 |
| 4 | 4 | 120 | +604 | +480 | +4 |
| 4 | 8 | 56–64 | +660 to +668 | +536 to +544 | +60 to +68 |
| 4 | 16 | 24–32 | +692 to +700 | +568 to +576 | +92 to +100 |
| 12 | Free | 0 | +670 | +563 | +107 |
| 12 | 1 | 622 | +48 | −59 | −515 |
| 12 | 4 | 154–156 | +514 to +516 | +407 to +409 | −49 to −47 |
| 12 | 8 | 74–80 | +590 to +596 | +483 to +489 | +27 to +33 |
| 12 | 16 | 36–42 | +628 to +634 | +521 to +527 | +65 to +71 |

With equal payment schedules every paired difference was positive.
Pooled margins stayed at +124 and +107. On the long schedule with a
charge every tick, three full copies lost energy and one broke even.
Four one-step copies lost energy. On the short schedule two one-step
copies lost energy at that rate. Every other tested interval gave
strictly positive net energy to each copy under both rules.

## Who could pay?

These are the shortest robust intervals when only full pays extra.
The [paired records](pairs.csv) use the same body order as the
original archive. The two signs are starting polarities. Each
“both” column combines opposite polarities **before** testing the
advantage. It can therefore hide an individual loss.

| Body | 4, negative | 4, positive | 4, both | 12, negative | 12, positive | 12, both |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 8 | 4 | 4 | 16 | 8 |
| 2 | 4 | 16 | 8 | 4 | 8 | 8 |
| 3 | 4 | 8 | 4 | 8 | 8 | 8 |
| 4 | 4 | 16 | 8 | 8 | 16 | 16 |

For example, the pooled short-schedule margin at N = 4 was +4,
but four of the eight copies lost the comparison at every offset.
At N = 8 the long schedule produced 48 gains, one tie and 15 losses
across the 64 copy and offset combinations. The [threshold table](thresholds.csv)
gives all ranges, ties and losses. Body zero pools all bodies and
sign zero pools both polarities. There were no decreases in paired
margins when removing payments from a calendar. This compares only
aligned offsets for which the slower charges form a subset of the
faster charges. The table does not interpolate between rates.

## Physical checks

Both CPU builds reproduced the complete earlier uncharged recordings
byte for byte. They also agreed on **63,916 decisions in 928 charged
copies**. Of 8,816 extra debits, 2,880 fell on zero scent and 128
coincided with ordinary upkeep. The combined debit crossed an energy
bin edge at 1,191 choices. The original recurrent values differed
from their uncharged counterparts at 15,240 choices. Those inherited
motors remain silent in the [supplied readout](../interrupt/readout.cpp).

No action or death time changed. The full rule still scored 24/24
and 22/24 scheduled first offers after pauses. One-step scored 12/24
and 11/24. All eight copies per rule survived the short schedule and
four per rule survived the long one. The long-schedule deaths were
from health loss. The [per-offset totals](totals.csv) give the live
tick counts, first-offer and 16-choice phase scores, ordinary and
extra charges, and survival for each arm.

The [disposable instrumentation](native.py) counts ordinary charges
unchanged and subtracts the combined amount once. The native energy
weight correction still uses the original bin for scoring. The
[scratch buffer test](charges.hpp) checks nonzero weights on every
positive signed 16-bit balance for both possible charges. Debiting
two units from one can leave −1 before action. The choice still
settles, with death checked after intake. This boundary was exercised
by [synthetic controls](test_debit.py). No recorded prepaid balance
was nonpositive. Only a survivor receives its new private state.

An independent bound explains the unchanged decisions here. A good
gather earns at least four, with at most three units of total activity,
upkeep and additional cost. Its net gain stays positive. Rest and bad
gathers never produce a gain. By induction the one-bit feedback, hence
the next action, is unchanged while the copy survives. The signed
balance equals the original balance minus the cumulative extra bill.
With an extra unit every turn, both the smallest prepaid and smallest
settled balance were five. Charging on **any subset** of those turns
leaves at least as much energy at each tick. Thus on these fixed
histories a charge capped at one extra unit per turn cannot bring
death forward. This reasoning depends on the fixed harvest sizes,
silent inherited motors and unchanged timing of health damage.

## Reproduce

Run the [interruption replay](../interrupt/README.md#reproduce) for
the private control records and keep its `work` variable set.
The first two commands use only public records and synthetic checks.
Run the other commands from the same checkout root, writing private
observations into a new owner-only directory outside the checkout.

```sh
p=examples.research.duet.autopilot.lifetime.d2.debit
python3 -BS -m unittest "$p.test_debit"
python3 -BS -m "$p.run"
control=$work
work=$(mktemp -d)
python3 -BS -m "$p.native" --control "$control" --work "$work"
python3 -BS -m "$p.run" --control "$control" --work "$work"
```
