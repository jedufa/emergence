# A second bit can remember that the interruption has already been counted

[Design](PLAN.md) · [Results](results.json) · [Variable gaps](MIXED.md) · [Transfer counts](mixed.json) · [Ancestry](descent/README.md) · [W32 challenge](witness/README.md)

A cell needs to remember which scent it prefers. If the paying scent
switches once when food disappears, a cell can also benefit from
remembering that it already changed preference at the start of the gap.

One private bit has two possible states. At a blank where the cell
rests, energy cannot rise. With no clock, the next state must be
constant, unchanged or inverted. Applying that transition twice
cannot invert both possible preferences. A second bit allows up to
four states. We duplicated the original two rows. All founders
start using the original pair. Mutations can recruit the copies.

## Paired worlds with only even gaps

The two arms have equal genome length, edit supply and costs. One
masks the extra bit after every update. Evaluate every living
controller off the selection path on all histories of signed offers
and interruptions of length two or four. A hit matches the exact
action policy in the plan. A carrier population has at least one
hit. The separate endpoint draw samples one resident uniformly.

| Ticks | Occupied per arm / 512 | Active carrier populations | Active draws | Masked draws | Active births minus masked |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 57 | 5 | 2 | 0 | +51,903 |
| 16,384 | 57 | 28 | 6 | 0 | +1,003,805 |
| 65,536 | 57 | 29 | 4 | 0 | +5,725,570 |

All 57 occupied populations had more births with the extra bit enabled
at the end. The other 455 pairs tied. More turnover at capacity
does not imply better survival. Occupancy was identical. Both
predictions held but **none of 961 final carriers generalized to all
three new lengths**. Eligibility depends on the chosen behavior.
An alternative capable policy could miss this exact screen.

## Changing the distribution of interruptions

The next 512 fresh starts all ran with the same four conditions,
including both masked controls. The mixed schedule replaces two or
four with one, two, four or five, retaining mean three. The new
test requires exact performance for every positive gap length.

| Final condition | Occupied / 512 | Any carrier on development lengths | Any carrier on all lengths | Uniform draw on all lengths |
|---|---:|---:|---:|---:|
| Even, active | 79 | 47 | 2 | 0 |
| Mixed, active | 86 | 7 | 7 | 1 |
| Even, masked | 79 | 0 | 0 | 0 |
| Mixed, masked | 86 | 0 | 0 | 0 |

Seven mixed-only and two even-only carrier populations gave a paired
two-sided sign probability of 0.180. The directional prediction
held. A reliable advantage of variable exposure remains unresolved.
At the last checkpoint 209 of 22,012 mixed active residents and
102 of 20,224 even active residents carried the full rule.
These counts include relatives. Report prevalence per founder pool.

For every recorded exact carrier, the verifier follows each possible
signed cue with each possible quality, with or without a subsequent
blank run. It compares all reachable pairs of internal state and
reference preference. Blank states are traversed until a repeat.
This covers arbitrarily long interruptions for the **decision rule**
in this finite model. A real body can die long before food returns.
No target behavior was used to reward births or select parents.

## Reproduction

The initial residents.txt and the four shards under each of even and
mixed preserve all endpoint genomes in slot order. Each line contains
pool ID, active flag, cut, ticks, births, deaths, replacements, decisions,
decisions using the upper bit, live count, zero-based draw rank or −1,
then occupied genomes as decimal 60-bit integers. Use integer-safe readers.
The first experiment has 512 pools and two conditions. The second has
512 fresh pools and four conditions. Do not count checkpoints as starts.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.extra
python3 -BS -m "$m.run"
python3 -BS -m "$m.mixed"
python3 -BS -m unittest "$m.test_extra"
d=$(mktemp -d)
python3 -BS -m "$m.generate" "$d"
python3 -BS -m "$m.mixed" "$d"
```

All three population ledgers matched an alternate build that moved the
unobservable sign change to just after the preceding signed decision.
The separately constructed positive control is confined to tests.
