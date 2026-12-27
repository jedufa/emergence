# Fifty-one decisions at site 706

The [thrift study](../thrift/PLAN.md) identified agent **204139** at
absolute tick **68407**. We kept that individual, that world and every
tick from 68380 through 68430 inclusive. Each frame also includes all
other living agents. The selection is retrospective. The clip illustrates
the mechanism in that one history and contributes no new origins.

## What happened to this agent?

| Tick | Starting balance | Action | Gross intake | Memory fee | Ending balance |
| ---: | ---: | --- | ---: | ---: | ---: |
| 68388 | 43 | Gather | −7 | 0 | 35 |
| 68403 | 35 | Gather | 7 | 0 | 41 |
| 68404 | 41 | Rest | 0 | 0 | 41 |
| 68405 | 41 | Gather | 7 | 0 | 47 |
| 68406 | 47 | Rest | 0 | 0 | 47 |
| 68407 | 47 | Gather | 7 | 0 | 53 |
| 68408 | 53 | Rest | 0 | 0 | 53 |
| 68409 | 53 | Gather | 7 | 1 | 58 |
| 68411 | 58 | Gather | 7 | 0 | 64 |
| 68413 | 64 | Rest | 0 | 0 | 64 |

Gathering costs one unit before fees. At 68407 the circuit had received
41, 47, 47 from successive completed ticks. Its three states were −47,
0 and −6. Gathering scored 757 and resting 402. In the [separate decision
test](../thrift/replay.py), substituting 55 for the oldest 41 made resting
win. No substituted reading appears in these frames. At 68409 the one-unit
memory payment reduced the net gain to five. By 68413 resting won despite
a recent gain. The memory signal is only one part of the decision.

## Reproduce

From the repository root on little-endian Linux, with Python 3.10+ and
a C++20 g++ supporting automatic variable initialization for the optional
direct build, use a fresh output directory.

```bash
m=examples/research/duet/experience/microscope
python3 -B "$m/extract.py" new-frames --direct
python3 -B "$m/extract.py" new-frames --check
python3 -B "$m/test_microscope.py"
```

This replays seed 3710088572, arm own32, from the 256 prepared founders
with zero added loci, continuing through tick count 72,000. It checks all
24 mild and four hard windows against the original digest. To compare
the bytes against the first 28 rows of a longer thrift run as well, add
`--reference path/to/thrift/world.raw`. The output contains three files.

| File | Meaning |
| --- | --- |
| world.raw | The 28 original measurement rows with the [upkeep schema](../upkeep/run.py) and no header |
| frames.json | Complete recorded values for the 51 frames, encoded as compact ASCII JSON and a final newline |
| frames.json.gz | A lossless gzip copy using level nine and timestamp zero. Checking works with the gzip file and world.raw alone. |

The JSON occupied 1,416,078 bytes or 313,371 bytes with gzip on the test
machine. The decompressed SHA-256 is
`53643e9f11bf5052044b7dfbd4195e127d03ea14b25db82a2c25d6fe7e4d385e`.
Different gzip implementations may produce different compressed bytes.
Every recorded quantity is an integer except the missing value on death.
The extract is an observation of the simulation. Restarting a world also
requires state such as the full genomes and site clocks.

## Frame dictionary

The root fields are seed, arm, side, focus, columns and frames. Root
focus identifies the selected tick, UID and site. Site indices are
zero-based, with x equal to site modulo 32 and y equal to site divided
by 32 rounded down. Both axes wrap. North decrements y and east
increments x. Site 706 is at x = 2 and y = 22.

* **tick** is the absolute action tick, starting at zero. A frame shows
  the decision context after waste diffusion and site update. Actual
  actions and their outcomes appear alongside this starting state.
* **food** and **waste** hold 1,024 pre-action resource and waste integers
  in site order. **spoiled** holds the hidden 0 or 1 spoilage flag for
  every site, including empty sites. The observer evaluates the same
  deterministic alternating hazard as the world. The agents cannot see
  this flag. Waste and spoilage are different quantities.
* **agents** has one record per living decision maker. Use UID for
  continuity. Native storage slots may be reused in this very tick.
* **births** contains rows of child UID, birth site, two parent UIDs and
  child width. Parents each transfer 15 energy. Newborns start with 30
  energy, age zero, no action and no maintenance fee until the next tick.
* **deaths** contains pairs of UID and site at death, after any movement.
  A site can be reused before the next frame.
* Frame **focus** contains the selected individual's last three ending
  balances oldest first, its three hidden values and all seven combined
  action scores in action order, under keys history, state and scores.
  At these balances the circuit maps a, b, c to −c, c − b, a − b.

The root columns array gives the ordered keys for each agent record.

| Index | Key | Meaning |
| ---: | --- | --- |
| 0 | uid | Permanent individual identifier |
| 1 | site | Pre-action location |
| 2 | energy | Balance used for scoring, before this tick's payment |
| 3 | age | Number of ticks already lived |
| 4 | width | Expressed memory size, the longer of two copies |
| 5 | action | 0 rest, 1 north, 2 east, 3 south, 4 west, 5 gather, 6 attack east |
| 6 | fee | Maintenance cost charged this tick, zero or one |
| 7 | intake | Realized signed gross harvest, before any costs |
| 8 | endSite | Actual location after movement. Failed attempts retain the old site. |
| 9 | endEnergy | Surviving ending balance including parent payments, null for a death |
| 10 | health | Pre-action health |
| 11 | depth | Longest structural path from a sensor to differing motor weights. This bounds potential access to earlier readings. |

## Checks and boundaries

The extractor inserts read-only observations into a temporary copy of
the serial kernel. It copies the site row after site update, takes scores
from the actual scoring loop and collects actions and realized intake
before a slot can be reused. It joins native births and deaths by UID.
The normal build saves the prepayment balance before the study's score
correction. The second build debits in the action effects instead.

The C++ checks cover harvest sign, magnitude, depletion, movement,
balances, deaths, mating transfers and reconstruction of the focal states.
Python independently reconciles consecutive frame identities, ages,
locations, widths, balances, parent eligibility and nonmovement energy
calculations. The digest covers all fields, including the first and last
frames. The selected interval contained 24,792 choices, 189 births and
163 deaths. Of 279 movement attempts, 116 changed the individual's site.
There were 19,498 rest actions, 5,008 gathering actions and seven attacks.
A rest can enable automatic mating. No separate mating choice is encoded.

## Explore the replay offline

After extracting `new-frames` above, use the thrift replay’s `decision.raw`
or recreate it in a fresh directory with the first command.

```bash
python3 -B "$m/../thrift/replay.py" --out new-case
python3 -B "$m/build_viewer.py" new-frames new-case/decision.raw world-microscope.html
```

The builder checks the frames, window rows and decision digest. Open
the single HTML file in a current browser with JavaScript and gzip
`DecompressionStream` support. It opens paused at tick 68407. Select a
resident to follow it, use the arrow keys to step, or press Space to play.
The hypothetical loss replaces 41 with 55 in the fixed comparison only.
All map layers, counts and energy histories stay on the recorded path.
