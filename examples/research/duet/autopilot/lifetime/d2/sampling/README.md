# The same loss can lead to different retry times

29 December 2026 · [Plan](PLAN.md) · [Clock selection](../patience/PLAN.md) ·
[Roadmap D2](../../../../../../../ROADMAP.md#d2-learning-within-one-lifetime)

**An earlier gain changed when the living copies sampled again.**
In 127 of 136 full and reset pairs, identical physical histories led
to a surviving loss after a gain. The full clock chose six rests.
The cleared clock chose sixteen. In 126 pairs both reached their
different retry dates. The remaining pair died from health loss
before the first retry. The full rule earned more net energy than
reset under the planned weighting. Its smaller advantage over no-bit
depended on how often quality stayed fixed. One-step earned the most.

## A matched loss

Consider body 1, slow sequence 0, initially bad. On offer 1 the full
copy lost seven units and scheduled sixteen rests. Offer 18 paid.
On offer 26 it lost exactly seven again. This time it scheduled six
rests. Across the panel, 63 full copies experienced equally costly
losses on both sides of their first gain and chose different waits.

The reset intervention cleared the bit after each update, preserving
the delay just chosen. On offer 26 both copies had the same physiology,
site, scent, private recurrent state, action and loss. They remained
physically identical through offer 32. Full gathered on 33 and lost
seven more. Reset rested and next gathered on 43, gaining five. Both
died from health loss on 63. Full finished at **+74**, reset at
**+108**. The first matched example shows the mechanism even though
the earlier retry hurt. Sham preserved every original decision.

## All paid choices

Each historical body saw both starting qualities on one stationary
sequence and eight sequences per changing regime. Each case had 96
scheduled offers. The tables count actual change in energy through
each final choice, including the terminal one. The planned equal
weighting multiplies stationary sums by eight. Its denominator is
192 weight units across **136 observed cases** per arm.

| Rule | Stationary (8) | Slow (64) | Fast (64) | Equal-weight sum | Raw sum | Survived |
|---|---:|---:|---:|---:|---:|---:|
| Full | 1,516 | 7,810 | 4,421 | 24,359 | 13,747 | 67 |
| One-step | 1,421 | 8,222 | 4,921 | 24,511 | 14,564 | 67 |
| No-bit | 1,435 | 7,626 | 4,909 | 24,015 | 13,970 | 67 |
| Reset | 1,516 | 8,177 | 804 | 21,109 | 10,497 | 67 |
| Sham | 1,516 | 7,810 | 4,421 | 24,359 | 13,747 | 67 |
| Retry-three | 1,415 | 6,740 | 3,565 | 21,625 | 11,720 | 66 |

| Full minus comparator | Equal-weight sum | Raw wins | Ties | Losses | Worst | Best |
|---|---:|---:|---:|---:|---:|---:|
| One-step | −152 | 30 | 16 | 90 | −66 | +70 |
| No-bit | +344 | 20 | 68 | 48 | −66 | +56 |
| Reset | +3,250 | 92 | 10 | 34 | −102 | +124 |
| Sham | 0 | 0 | 136 | 0 | 0 | 0 |
| Retry-three | +2,734 | 82 | 4 | 50 | −62 | +98 |

All four bodies took in six units on a good gather and lost six
on a bad one. Each gather cost one additional activity unit. Rest
had no activity cost. Ordinary upkeep still applied to both actions.
These costs differ from those in the selection ledger. Full gained
on 4,109 of 6,528 scheduled good offers. It declined 1,586 while
alive and never reached 833. It paid for 942 bad gathers, of which
12 were terminal. It lost energy overall on the four always-bad
cases. Of its 69 deaths, 68 were from health and one from energy.

## Which offers mattered?

After any gain all six clocks sample again immediately. On loss,
retry-three schedules three rests. One-step schedules six rests
after an initial loss or a loss following a gain, and five after
another loss. The reset rule always schedules sixteen rests on loss.

Once the first sample pays, the full bit stays set and its waits
match no-bit exactly. All 68 initially good pairs had identical
physical paths. On initially bad pairs full waited sixteen after
losses until a gain. No-bit always waited six. With fixed quality
full paid for twelve fewer bad probes and three more upkeep charges,
earning 81 more units. On slow schedules it avoided 52 bad probes
but missed 36 gains relative to no-bit, earning 184 more. On fast
schedules it avoided 36 bad probes but missed 148 gains, losing 488.
The equal-weight differences by body were +28, −20, −36 and +372.
Omitting body 4 would reverse the pooled sign.

Relative to reset, full gained on 208 additional slow offers but
paid for 201 more bad probes, losing 367 units. On fast offers the
corresponding differences were 988 gains and 189 bad probes, a
net advantage of 3,617. Full and reset had identical exposure and
survival in each case.

Two supplementary checks show the sensitivity of the comparison.

* Let \(s\) be the share of stationary cases, splitting the remainder
  equally between slow and fast. The mean advantage over no-bit is
  \(81s/8 - 304(1-s)/128\). It is positive only above **19%**
  stationary. The planned one-third share clears this mark. The raw
  share of 8/136 does not, giving a raw sum of −223. Against one-step
  the corresponding boundary is **37.5%**.
* On three always-bad cases full stayed alive longer than no-bit
  and one-step, continuing to pay for probes after the other copy
  died. Comparing only through the earlier final offer of each pair
  gives equal-weight margins of +704 over no-bit and +320 over
  one-step. The latter reverses the registered −152. No outcome
  after death enters either comparison.

## Checks and records

Both CPU builds reproduced the original entry, prefix, census and
calibration checks. They agreed byte for byte on 816 isolated copies
and 67,846 choices. The [readout](readout.cpp) implements a supplied
private countdown and bit through opposing constant motor scores.
Only a surviving gather returns the sign of its net gain. All seven
native scores and the original physical and private transitions are
checked [independently](audit.py). The site always displays the same
positive scent and replenished stock 8. The replay verifies that
changing quality cannot alter the physical prefix before intake.

[Compact records](results.json) give common upkeep dates, health
cutoffs and observed horizons for each body in archive order. All
arms agreed wherever exposed. A zero cutoff means no observed health
death. The [public reconstruction](ledger.py) checks these inputs
against the earlier receipts on overlapping ticks and implements
the clocks using absolute retry dates. It stops at death and rejects
any need to extrapolate the environment. The original recordings
remain private. The supplied rules, countdowns and assisted offers
give no evidence of an evolved controller. Repeated bodies and
offers do not constitute independent population trials.

* [Cases](cases.csv) use one-based offer positions and zero for
  missing events. A negative sign means initially bad. The `before`
  and `after` fields identify equal-sized losses around a first gain.
  The `loss` field marks the first matched loss after that gain.
* [Totals](totals.csv) keep activity, ordinary charges, live missed
  opportunities, unreached good offers and deaths separate.
* [Pairs](pairs.csv) use body zero for the combined comparison.
  In `equal` rows only the four delta columns use regime weights.
  Pair counts, survival cells, extrema and directions remain raw.
  The `common_delta` column uses the earlier final offer.

## Reproduce

From the checkout root the first two commands use only public data.
The last three reproduce both disposable native observers and check
the private observations against the public reconstruction.

```sh
p=examples.research.duet.autopilot.lifetime.d2.sampling
python3 -BS -m unittest "$p.test_sampling"
python3 -BS -m "$p.run"
work=$(mktemp -d)
python3 -BS -m "$p.native" --work "$work"
python3 -BS -m "$p.run" --work "$work"
```
