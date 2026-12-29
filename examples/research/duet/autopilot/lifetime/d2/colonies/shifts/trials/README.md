# How often did a fresh copy adapt twice?

29 December 2026 · [Plan](PLAN.md) · [Discovery](discovery.json) · [Confirmation](confirmation.json) · [Independent audit](AUDIT.md)

**482 of 1,024** fresh slow-change colonies with duplicated founders
supplied a uniform draw that passed the voluntary challenge. This is
a measured performance threshold on particular tests. Just 124 also
passed all eight matched histories. Only 81 were exact matches for
the adaptive switch on every reachable history.

An isolated copy had to learn which sign paid, then change what it
expected after a pause, then change back. No reproduction, mutation,
clock or marker of the changes. Each inherited table faced 16 new
tapes in all four combinations of starting food and rule on each of
two schedules. One schedule ensured both scents in every pair of
offers. In the other, scents were independent. Both used the same
kind of food. A change after 16 pauses and another after 32 divided
the 48 returns into equal phases. The whole score includes exploration
costs, lethal mistakes and loss of all later credit at death.

## Who passed

| Experiment | Founder and condition | Assigned | Occupied | Qualified | Also all paired histories | Exact switch |
|---|---|---:|---:|---:|---:|---:|
| Discovery | Duplicated, fixed | 512 | 512 | 153 | 46 | 7 |
| Discovery | Duplicated, slow | 512 | 455 | 246 | 63 | 35 |
| Discovery | Duplicated, unpredictable | 512 | 205 | 0 | 0 | 0 |
| Confirmation | Duplicated, slow | 1,024 | 909 | 482 | 124 | 81 |
| Confirmation | Unrestricted, slow | 1,024 | 433 | 204 | 38 | 21 |

Zero qualified in any of the three discovery conditions with the
extra state bit masked. The confirmation challenge was prespecified
for the two slow-change samples with mutation. A missing table in
an extinct pool scores no qualification. The gap between 482 and
204 is largely due to how often occupied colonies were available.
Within occupied colonies these were 53.0% and 47.1% respectively.

Each changed phase required at least 103 extra correct first decisions
out of 1,024 over every fixed rival and both controls, plus 257 or
more correct in its final 512 returns. Each schedule also required
higher net energy than those competitors over the entire life.
Controls included uninformative feedback at the same rates and
reconstructing memory from only the two latest observations.
No qualified draw beat the best adaptive competitor on net energy.
A small algorithm for correcting a prediction accounts for the most
reliable behavior. This is a material limit on a broader learning claim.

## What the additional checks found

A separate analysis bounded the performance of **every deterministic
policy of only the last two cue and rise pairs**, given the current cue
and even a clock shared across each quartet. Every qualifying draw
beat that bound in all four scored cases. Of the 482, **202** beat
it by at least ten percentage points every time. The bound is limited
to these tapes and inputs. It does not cover a policy with an extra
private bit. See the [proof, replay and counterexample checks](AUDIT.md)
for the scope of the 12,537,113 independently verified decisions and
a limitation of the recent-history control.

## Reproduce

The reports retain population IDs, control outcomes, score digests
and grouped totals. The optional save argument writes per-table
records to a new file. The rapid and fixed retests condition on
earlier success and are exploratory.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.trials
d=examples/research/duet/autopilot/lifetime/d2/colonies/shifts
python3 -BS -m "$m.run" | cmp - "$d/trials/discovery.json"
python3 -BS -m "$m.run" --confirmation "$d/confirmation/ledger" | cmp - "$d/trials/confirmation.json"
```
