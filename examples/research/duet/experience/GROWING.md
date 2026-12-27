# From empty memory to an inherited energy comparison

27 December 2026 · W32 serial CPU research · continuation of
[internal memory](LOG.md) from b017b5c.

Continue with [the tests of memory costs, mating and repeated changes](PAID.md).

**A single mutation changed the fate of a selected population.** A newborn
acquired a link that let one unit subtract its previous balance from its
current balance. In the exact history, 420 agents were still alive at
72,000. Prevent just that edit at birth, leave all subsequent mutation on,
and the population dies at 59,042. Across 32 additional site-risk maps
the original population survived 11, the altered one zero. The 32 maps
share a history. They cannot tell us how common such a discovery is.

The original W32 mutation operator cannot add a memory cell. This CPU
experiment adds that capability. The rare example starts from a
byte-identical native founder row with zero additional memory loci. From
the first decision the constant input is reduced from 32 to 1. The energy
sensor, ordered update, mutation law, foraging economy and risk change
are supplied. No conditional action for responding to a gain is installed.
This is evidence that a specific computation evolved under those rules.
It does not reproduce the original CUDA history, establish open-ended
complexity or demonstrate learning during one lifetime.

## Start with one uninterrupted simulation

Use Python 3.10+ and a C++20 g++ on little-endian Linux, from the repository
root. No saved state, GPU, external data, or third-party Python package is
needed for these individual runs. The shorter examples are selected for
survival. The earlier series also offers an extinction replay.

```bash
e=examples/research/duet/experience
python3 "$e/from_zero.py"
python3 "$e/timing/replay.py"
python3 "$e/timing/replay.py" --other
python3 "$e/one_world.py"
python3 "$e/chronicle/replay.py" --origin 0
```

| Command | Starting condition | What it checks |
| --- | --- | --- |
| [from_zero.py](from_zero.py) | Seed 3310814471. Native alleles and reserves, reduced constant, empty added genome | 72,000 ticks, 28 measurements and 29 state and event records. Add --verify for a second implementation of the scoring change. |
| [timing/replay.py](timing/RESULTS.md) | Two separate seeds with the same starting rules | 129,600 ticks through a change in timing and then risk. All 52 measurements in each run. |
| [one_world.py](one_world.py) | Seed 2001120458. Random native policy draws, one blank unit | 72,000 ticks, 209,040 births and 28 measurements. |
| [chronicle/replay.py](chronicle/README.md) | One of 96 earlier prepared two-unit histories | Original measurements plus the new event and state checks. |

The full research program cannot be one trajectory. Comparisons require
alternative histories, and the engine changed between experiments.
Each displayed path starts at its own founders and continues without
replacing the population. The counterfactual branches in the full studies
do not guide parent selection or subsequent actions in the intact path.

## What happened in the selected native-row world?

1. The first new blank unit at step 1 died with its carrier. Only two
   of 256 founders contributed to the final family. Their child 264 used
   the existing parity feature to alternate gathering and resting before
   it had any additional memory. Close relatives mated. The first
   grandchild at step 29 left no terminal line. A later one at step 81 did.
2. On the [traced chromosome path](roots/README.md) a row appeared at
   10,726 and disappeared. The first continuously retained row dates
   from 23,594. A fifth row arrived at 31,546, then two inputs acquired
   positive weights at 32,618 and 40,348.
3. At 49,926 the second transmitted chromosome of child 155667 gained a
   0 to −1 change at address 63. Its other copy lacked that site. Unit 1
   read the balance and unit 4 subtracted the previous reading. Three
   decisions later a matched sign change could already switch a choice.
4. Removing and restoring just this link during private rescoring changed
   the number of gather-after-gain-only responses from 74 to zero and
   back to 74 across 78 eligible contexts in three selected lifetimes.
   At 71,999 a descendant gathered on 71 → 75 and would rest on 81 → 75.
   The same 75 was visible in both contexts.
5. The [birth intervention](edge63/README.md) first changed an actual
   action at 49,934. Reversing the intervention before any choice restored
   the measurement history. Both populations were full at 57,600.
   The original locus was transmitted to 793 of 840 final chromosome
   slots. In 792 the value stayed negative even as its magnitude changed.

Eleven other agents already expressed a negative link at the same address
before the selected edit. After prevention, 52 later edits recreated a
0 to −1 change there by the shock. The link was neither unique nor a
guarantee of success. Which relatives inherited it, their existing genes
and subsequent ecology all mattered. Prevention estimates its total
effect, including changed descendants and later random events.

## Work plan, changes and results

The prior question was why an easy first birth seemed to dominate
behavior. We tested the ability to leave grandchildren, then the ability
to grow a circuit, influence choices and survive without intervention.
Study-specific plans document selection of development cases, seeds,
controls, stopping rules, statistics and reruns. Each row below names
the revision or report that fixes its scope.

| Study | Design and observations |
| --- | --- |
| [Replay, 931425f](chronicle/README.md) | All 2,688 archived measurements matched over 96 histories, 20,183,933 births and 6,604,761 ticks. 72 survived. The old archive held measurements. The two builds agreed on new hashes for eight histories. |
| [Capacity audit, 0b88ad2](limits/README.md) | W32 can change existing coefficients. The ranked extension can acquire useful connections but cannot exceed two readings. Some other engines in this repository have different operators. |
| [Reversal, 0b88ad2](reversal/README.md) | With total exposure held fixed, the average reaction followed clustered, spaced, then clustered spoilage. Only 11/80 origins sustained all three signs. Matched genomes harvested more per decision and produced fewer breeding children. All 1,280 economic transfers reached capacity. Replacement rate complicates that metric. |
| [Growth, 79735ed](growth/RESULTS.md) | 176 development settings informed the 64-origin paired tests. Prepared one-unit populations survived ordinary, alternating and artificial cue challenges in 37, 40 and 60 cases. Corresponding low ceilings and lifelong restrictions yielded zero. The ordinary single-reading substitution was method-sensitive. |
| [Founder diagnosis, 09634ab](launch/RESULTS.md) | Compare policy, reserves and placement. All 64 bare populations had children, none a grandchild. Restoring random weights resulted in 53 grandchild worlds and one long survivor. |
| [Random replication, b1ffe4b](unforced/RESULTS.md) | Of 1,024 new starts, 786 reached grandchildren, six reached the shock, one survived. All six surviving sources were narrower than their silent controls. The one survival does not establish a general survival benefit. |
| [A three-reading decision, b1ffe4b](lineage/README.md) | A change of 161 to 173 at the third balance while both later balances stayed 166 flipped a second difference from −5 to +7 and gathering to rest. |
| [Schedules, 8dd7caf](sparse/RESULTS.md) | Matching neighboring random two-action policies yielded 48/48 worlds with grandchildren versus 1/48 after rearrangement. Of 48, 20 survived after gradually rising risk, 12 after equal time at low risk, zero with restricted access after the rise. The 20 vs 12 comparison is method-sensitive. |
| [Accessible history, 396a315](horizon/RESULTS.md) | Across 32 new maps of one selected population, two readings with repeated padding gave 16 survivals, one gave zero and the full circuit gave 15. Reconstructing from zero changed the outcomes. |
| [Zero width, 3cb6a11](empty/RESULTS.md) | No added genes at founding. At high risk 9/32 ordinary and 14/32 alternating prepared populations persisted, versus zero for their restricted copies. The same 1,024 random starts all failed at high risk. |
| [Early family, 22a7083](spark/README.md) | The initial random survivor had a severe bottleneck before comparison was possible. Even an early change outside the surviving family could prevent establishment. |
| [Exact native founder row, c24bf78](bias/RESULTS.md) | Three constant-feature scales on 2,048 matched origins. Gain 0 gave more grandchild worlds than gain 1, but only five versus 22 worlds still alive at 2,400. At 72,000 the counts were 1, 3 and 0 for 0, 1 and 32. No long-term difference passed. |
| [Higher ceiling, 1915ccf](ceiling/RESULTS.md) | The maximum observed width and depth reached twelve. Alternating survival was 34/64 with cap twelve and 40/64 with cap six. Cutting history to the latest six by repetition did not change which 34 survived. Cutting to two killed all. |
| [Inherited multiplier pilot, 021e0fc](inherited/README.md) | All 15,312 control births came from the two specially endowed rest founders. With gain changes only at birth, 36 of 2,048 high-supply worlds reached grandchildren, but none reached 2,400. Changing just one child's gain sufficed in 17 worlds. |
| [Timing, 021e0fc](timing/RESULTS.md) | Of all 24 established sources, two survived alternating high risk after experiencing alternating mild risk. Both failed when the third reading was replaced. No adjusted advantage passed. |
| [Seven-tick cue, 62222fd](seven/RESULTS.md) | No survivors among 48 new pairs at either ceiling. The larger circuits occasionally depended on the seventh sign. Capacity and access alone were insufficient. |
| [Linked addition, 1d798af](relay/README.md) | Adding one incoming connection per new unit instead of a completely blank row gave two survivors in those same 48 pairs. This rule deliberately favors delay chains. [Fresh replication](relay/REPLICATION.md) uses 64 different matched origins. |

The [fresh paired result](relay/RESULTS.md) changed the interpretation.
A linked extension increased the fraction at depth seven or greater from
3.65% to 16.66%, but survival of 5/64 versus 1/64 was inconclusive.
The lone blank-extension survivor did something especially informative.
After replaying that single world, we enumerated all 4,096 sign histories
for each eligible final agent. Of twelve input ages, changing the seventh
sign changed the most choices. The relevant horizon was provided by the
environment. No initial seven-tick chain or response rule was supplied.

## Interpretation and next work

The key distinction is between a behavior the engine can encode, a
reachable mutation path to that behavior, and enough reproductive time
for that path to persist. A source at maximum population can still be
fragile. A new locus can be silent, an effective comparison can be rare,
and a beneficial mutation can be lost. The case for more memory is
strongest where the intervention changes both action and survival.

Next, hold the exact founder and structural rules fixed. Test a modest
resource cost for maintaining units against a matched cost independent
of individual width. Test a second source of timing variation with no
clock parity feature, and record close-kin matings explicitly. Repeat the
birth intervention on independent lines using a rule that selects a
carrier before challenge outcomes are known. Compare population retention,
energy per decision and successful descendants jointly. Do not select
winners by raw births or interpret more chromosome positions as more
useful memory.

The [existing GPU week](../../week/README.md) addresses a supplied
warning mechanism. It can estimate that design. It does not carry the
resizable chromosome, so more samples there cannot test this mechanism.
No default kernel or running GPU campaign was changed.

## Checks and boundaries of the evidence

The earlier two-unit bridge initially diverged in a restricted challenge.
The earlier observer did not have two balances at the switch. We aligned
the two decisions in the parity test and kept the actual protocols intact.
An early CSV smoke test split a native-gain record across two lines. That
formatting issue was fixed before data collection. Two negative-test
assertions initially expected the wrong error text for malformed ledger
fixtures. The fixtures now test a missing field separately from a zero
length. Those tests never generated or replaced a population.

The focused validation ran 54 tests with 10 additional subtests and
five more tests for the birth intervention and linked additions. All
passed. The representative CPU suite passed 398 tests with one skip,
two historical deselections and three expected failures tied to absent
native runtime fixtures. These checks cover the CPU work. No live CUDA
parity or GPU speed claim follows from them.

## Verification

The full raw tables are kept in the accompanying evidence archive. The
committed [fingerprints](MEASUREMENTS.json) and [verifier](verify_series.py)
check the principal tables, cross-study identity, selected transmissions
and the replay examples. From the repository root, with NumPy and g++,
point DATA to the extracted data directory.

```bash
e=examples/research/duet/experience
python3 -B "$e/verify_series.py" "$DATA" --against "$e/MEASUREMENTS.json"
```

The numbers of origins in these studies overlap. Summing all arms or
all probe calls would overstate the evidence. Most prospective plans
were committed before running the relevant panel. The linked-growth,
inherited multiplier and individual mutation investigations are explicitly
exploratory. The history includes the first unsuccessful probes and
technical corrections, including the challenge-observer boundary and
alternative missing-history initializations.
