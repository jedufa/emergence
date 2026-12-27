# Where a silent copy first changed an action

A new row with no output can change a descendant's choice without
first acquiring its own output. In eight of 69 strictly attributable
copy cases, the motor contrast came entirely from the other parent.

Take seed **3956418389**. At step 2,845 agent 6895 received a duplicate
with a positive sensory input and no motor weights. After two inherited
transmissions the duplicate was still missing every motor weight. The
other strand of agent 7166 supplied +1 for gathering. At step 2,952
the combined controller gathered. Restoring just the duplicated row
to its blank counterpart changed the choice to attack. Inserting that
same row into the blank counterpart changed attack to gathering.
No new advantage is implied by the action's name. See the [event and
its six balances](data/events.csv) and [strand weights](data/rows.csv).

## Count every assigned start

We followed the [plan](PLAN.md) on the same 512 starts as the
[growth study](../PLAN.md). These are first differences from ordinary
blank growth through step 4,800. Both alternatives began with zero
motor weights, the same nonzero input positions and equal width.
In copy we used the actual signs. Random drew independent signs.

| First difference from blank | Copy | Random signs |
| --- | ---: | ---: |
| Starts | 512 | 512 |
| An eligible growth by the stop | 174 | 174 |
| A nonempty write by the stop | 148 | 148 |
| Changed decision by 2,400 | 28 | 27 |
| First change at 2,401–4,800 | 49 | 51 |
| Total changed | 77 | 78 |
| No change, extinct by stop | 380 | 380 |
| No change, still alive | 55 | 54 |
| Median first step among changes | 2,988 | 3,013 |

On 77 starts **both** variants changed an action relative to blank.
One changed only under random signs and 434 under neither. Even among
the 77, the first changed step coincided in just 39. We observed all
seven actions. This comparison alone gives little reason to prefer
exact signs. It measures a first departure, never the desirability
of the departure. Later choices can be consequences of that earlier
change. The stopping time also limits opportunities to observe writes.

## Which strand provided the motor contrast?

At the first changed step choose the lowest changed slot. A row is
strictly attributable when replacing just that physical row on its
own strand restores the blank action **and** adding it alone to the
blank controller gives the actual action. There were 69 such events
in each arm. In both, 60 showed a motor contrast on the written strand
only, eight on the partner only, and one on both. None had neither.
The row was inherited between one and eleven times. The recorded
input values still differing from the blank controller matched the
values at writing in all 69. This compares endpoint values. Temporary
changes that subsequently reversed are possible. Other positions
could also have evolved. The test attributes the effect to a physical
row. The motor classification describes contrasts present at this
decision, without separately intervening on the two motor vectors.

[Summary](data/summary.csv) · [Action pairs](data/actions.csv) ·
[All contrast counts](data/motors.csv) · [First examples](data/examples.csv)

## Why some decisions resist single-row attribution

In 11 copy and 13 random comparisons more than one physical row differed.
For the [follow-up](SUBSETS_PLAN.md) we tried all combinations of their
actual and blank versions. Eight copy and nine random cases each had
two separately sufficient rows. In every such case, **both traced to
a single writing birth**. One row was inherited down two paths and
reunited in a descendant. Erasing only one left the other available.
None of these 24 required a combination of rows to produce the action.
This differs from asking whether multiple coefficients within a single
row were required, as in the [packet test](../../linkage/pivot/PROCEDURE.md).

The [subset table](data/subsets.csv) gives the chosen action under every
mask, starting with mask zero. Bit i uses row i from the [row table](data/rows.csv)
within that seed and mode. Mode 1 copies, mode 2 randomizes signs.
The decision characters are action numbers. The [failed assumption
and repair](INTERRUPTION.md) at 3954842236 led us to investigate these
multiple paths.

## Verification

Run the following here. The first two commands use only the saved data.

```bash
python3 -BS audit.py
python3 -BS subsets.py
python3 -BS run.py new-traces --jobs 3
python3 -BS audit.py --data new-traces --record --replay
python3 -BS subsets.py --data new-traces --record --replay
```

With a complete growth panel add `--panel ../data/panel.csv` to the
first command. Each simulated history maintained a blank alternative
using the same parental strands, point draws and size changes. Every
different action was checked against a separate ordinary blank history
run from founding with an exact native world comparison before charging.
With no difference, final native bytes had to match. We also replayed
the first three changed and unchanged starts of each mode with an alternate
build, and every multiple-row example independently. The [receipts](data/alternate.csv)
hash a single event and all its rows together in canonical CSV form.
