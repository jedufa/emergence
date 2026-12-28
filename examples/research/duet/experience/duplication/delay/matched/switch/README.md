# The signal mattered after the challenge began

**All eight selected populations survived both fields with continuous
signed harvest. All eight lost both fields when new readings stopped.**
For populations developed with the sensor held at zero, turning it on
at the challenge rescued none on either field. Both [predictions](PROTOCOL.md)
held for these eight pairs.

We started from the [128-founder comparison](../signal/README.md).
Eighteen of the 20 founders surviving with the signal also had a living
population at the end of silent development. We chose eight evenly spaced
ranks among those 18, fixing the [selection and predictions](https://github.com/jedufa/emergence/commit/2b9163790ee0b783c5f18860834d6e84d17de203)
before switching. The design selects successful histories. This is a
D3-C pilot on those cases, with no new founders or prevalence estimate.

## Survival at tick 72,000

| Development through tick 57,600 | New challenge readings | Original field | Alternate field |
|---|---|---:|---:|
| Signed | Signed | 8/8 | 8/8 |
| Signed | Zero | 0/8 | 0/8 |
| Zero | Signed | 0/8 | 0/8 |
| Zero | Zero | 0/8 | 0/8 |

Within each development we copied the same world into the two continuations
for a given field. The first challenge choice still used the stored history.
The intervention changed only future observations, leaving existing readings
and the pending queues intact at the switch. Billing, spoilage, physical
energy updates and mutation freeze followed the parent challenge. The two
fields share the same development.

Withdrawing the signal led to extinction within **682 to 1,047** challenge
ticks across the two fields. Merely having developed in its presence was
insufficient. Turning the signal on late produced no surviving population
but changed time to extinction in every comparison. It prolonged five of
eight histories on the original field and three on the alternate field.

Development can change genomes, age structure, food, location and population
as well as stored experience. The late switch alone cannot say which of
those differences prevented recovery. This result leaves individual
learning unresolved. A direct next comparison would hold the controller
and immediate environment fixed while changing only the prior feedback
received by a single identified agent.

## Challenge ticks until extinction or completion

Each pair is **original / alternate**. All entries at 14,400 had positive
final populations. Earlier ends were extinctions.

| Founder | Signed throughout | Withdraw | Enable late | Zero throughout |
|---:|---:|---:|---:|---:|
| 1707194579 | 14,400 / 14,400 | 688 / 825 | 900 / 1,022 | 855 / 882 |
| 1707336191 | 14,400 / 14,400 | 1,047 / 791 | 845 / 1,147 | 857 / 858 |
| 1707713823 | 14,400 / 14,400 | 855 / 731 | 827 / 735 | 789 / 764 |
| 1707772828 | 14,400 / 14,400 | 682 / 796 | 764 / 907 | 733 / 696 |
| 1708150460 | 14,400 / 14,400 | 757 / 1,037 | 633 / 705 | 734 / 843 |
| 1708327475 | 14,400 / 14,400 | 934 / 844 | 961 / 848 | 769 / 1,169 |
| 1708445485 | 14,400 / 14,400 | 931 / 1,028 | 940 / 1,042 | 766 / 1,081 |
| 1708516291 | 14,400 / 14,400 | 717 / 694 | 1,160 / 855 | 1,220 / 873 |

## Verification and reproduction

On 28 December 2026 four CPU workers replayed both builds in about
229 seconds before the offline audits. Per build the 16 development
histories and 112 challenge branches accounted for 1,257,963 world
ticks and 582,157,424 agent decisions. This includes 80 parent controls
and 32 new continuations. All parent rows reproduced exactly. The
[main](data/main.csv) and [alternate](data/alt.csv) rows match byte for
byte, including all endpoint counters and state and live memory digests.
Each build's 128 snapshots contained 16,748 live agent records with
52,426 hidden values. Separate decoding checked the stored histories,
cells and pending queues. Agreement cannot exclude shared model errors.

The [input receipt](data/identity.json) binds the runner and sources.
The [summary](data/summary.json) retains field-specific outcomes, ticks
and hashes. From the repository root, the first three commands check
published data. The remainder rerun both builds on CPU and verify the
private snapshots.

```sh
d=examples/research/duet/experience/duplication/delay/matched/switch
python3 -BS -m tools.eiel assist investigate switch
python3 -BS "$d/test_switch.py"
work=$(mktemp -d)
python3 -BS "$d/run.py" "$work/replay"
python3 -BS "$d/audit.py" "$work/replay" --record
python3 -BS "$d/audit.py" "$work/replay" --cells
cmp "$work/replay/main.csv" "$d/data/main.csv"
```
