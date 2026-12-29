# A challenge with room for losses and rescues

[Selection rule](../../gradient.md) · [Calibration](calibration/audit.json) · [Check](check/audit.json) · [Two-build comparison](calibration/replay.csv)

**Use a challenge threshold of 288 per 1,024 to study changes in
occupancy after rapid scattered development.** Keep the original 384
for exact replay and severe stress tests. These are working settings
for the eight-tick rotation and W32 ecology. The thresholds refer to
scheduled ranks. Realized exposure depends on the field and the agents.

Both panels had 512 assigned populations and 85 live at tick 57,600.
After the threshold changed, mutation stopped and billing became
individual. The primary intact branch preserved all private observations.
The other branch applied only the newest observation from zero at scoring
on every decision. Processing charges stayed in effect. The choice of
pressure used intact **calibration** outcomes only.

| Panel | Threshold | Intact alive at +512 | Intact at +2,400 | Intact at +14,400 | Latest at +14,400 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Calibration | 144 | 85 | 85 | 85 | 85 |
| Calibration | 192 | 85 | 85 | 85 | 85 |
| Calibration | 240 | 85 | 85 | 84 | 83 |
| Calibration | 288 | 85 | 57 | 40 | 39 |
| Calibration | 336 | 85 | 12 | 8 | 5 |
| Calibration | 384 | 85 | 0 | 0 | 0 |
| Check | 288 | 85 | 62 | 41 | 47 |
| Check | 384 | 85 | 1 | 1 | 0 |

On the separate check panel, **41/85** entrants persisted at 288,
48.2% with a 95% Wilson interval of 37.9–58.7%. The prediction of
20–80% held. Including the 427 earlier losses gives **41/512**.
No original individual remained at the horizon. The intact copies
had 1,651,533 births during the challenge. Of 46,583,972 repeated
harvest visits, only 10,098 followed a departure.

## Feedback could help or hurt

At 288 intact scoring saved three check populations and lost nine
compared with latest-only, with 500 ties. The difference was −1.17
percentage points per assignment. The two-sided sign test gave
p = 0.146. In calibration there were five wins and four losses.
A mixed outcome is useful for detecting tradeoffs. There is no clear
overall survival advantage to earlier readings here.

The Autopilot investigator cross-checked both directions against
[all check copies](check/copies.csv). Taking latest-only persistence
as a prediction of intact persistence gives nine false alarms and
three misses. The blind control was 1167981807. The [first
panel](calibration/copies.csv) has a second-build check on the first
and last entrant in each block. The two panels overlap with the
original expansion, which remains unchanged. Do not combine their
counts as additional independent origins.

To replay from the [restored tables](../expansion/README.md), call
`python3 -BS -m examples.research.duet.d4.gradient` with that directory,
a fresh private study path and `calibration`, then the same paths and
`check`. The latter reads the selection from calibration. The [Assist
guide](../../commands.md) shows how to configure a separate CPU request.
