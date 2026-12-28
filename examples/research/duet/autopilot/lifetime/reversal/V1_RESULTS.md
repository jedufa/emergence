# Reversal v1 · synthetic holdout

Both reference learners passed the [behavioral screen](PLAN.md) in all
100 scenarios per task. The [eight negative strategies](CALIBRATION.md)
each passed in 0/100 on each task. All 2,000 evaluations were complete
and replayed identically in a separate process. These are matched
strategies on 100 schedules per task. A 95% Wilson interval per 100
runs is 96.30–100% for detection and 0–3.70% for false flags.
No inference about sensitivity to unknown wild strategies follows.

## Where a stricter comparison fails

Each column counts out of 100. Margin columns require two extra hits
in each 16-choice window. All learners earned positive proxy net.

| Family | Reference | Screen | Beat noise | Beat shuffle | Beat shortcuts | Screen and all margins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Level | One-shot | 100 | 79 | 60 | 27 | 12 |
| Level | Rule inference | 100 | 100 | 81 | 38 | 30 |
| Order | One-shot | 100 | 76 | 59 | 41 | 16 |
| Order | Rule inference | 100 | 100 | 78 | 64 | 50 |

The full conjunction misses **50–88%** of known learners. It is
unsuitable for deciding which individuals can adapt. Retain the screen
as a discovery signal and show every margin separately. The strongest
shortcut per window is often the binding comparison. A rule fixed in
advance can already match a balanced association by luck. The next
[paired diagnostic](PAIRED_PLAN.md) changes the unit of comparison
without altering v1. Its development cases must stay separate.

- [Frozen counts and trace digests](data/held-out.json)
- [Development counts](data/development.json)
- [Control strategies](controls.py)
