# Can a single blank unit give rise to useful longer memory?

## Decision before the new origins

Repeat the [continuous foraging experiment](../memory/UNBROKEN.md) with an
opt-in, variable-length controller. Test the original energy input, a more
demanding change of timing, and a separate artificial cue with known timing.
One ordinary run keeps the world intact from founding through the shock.
Extra trajectories provide counterfactuals. No parent choices, deaths or
mutations depend on a human evaluation. The experimenter still supplies
the sensor, mutation map, timing of the change and a bounded architecture.

Earlier development starts in [pilot.py](pilot.py) were used to select the
design. Those runs include changes of topology, duplication, gain precision,
timing, hazard and mutation rates. Short runs often failed to acquire the
response. Some longer pilots did use a fourth reading. The six-unit ceiling
and high structural supply give favorable conditions for a search. Select
one common, blank-extension architecture across tasks to avoid giving each
a separate solution. Keep the 5-tick developmental failures. Do not mix
pilots, tests, replays or challenge forks into the count of independent
origins. See [inheritance checks](../crosscheck/README.md).

## Mechanism

Use the CPU W32 native policy and birth process with both mutation systems
on. Start 256 agents at 30, the native gathering cutoff at 64 and minimum
pairing balance at 60. Each parent pays 15 and the child starts at 30.
Keep divisor-four conservative waste exchange, symmetric jungle and the
ordinary seven actions. There is no separate fee for sensing or additional
memory. No controller state or observation history passes to offspring.

Each founder has two copies of a **one-unit** blank chromosome. Each birth
selects a whole copy from each parent. A copy of width n physically contains
n² + 9n signed loci. One input, one reserved rank and seven motor weights
per unit, plus all ordered links including the diagonal. Point mutation
precedes resizing. Each present locus steps ±1 with probability 8/1024,
clipped to ±3. On each transmitted copy attempt a blank unit addition
with probability 24/1024 or deletion of the last unit with probability
24/1024, mutually exclusive. Reflect by staying at the boundary. Never
delete the last remaining unit. A new row preserves all old loci and
introduces zero incident weights. Two extra pairs of lengths follow the
same parental choices with independent size draws and no effect on action.
They measure growth from inheritance, boundary bias and drift on the
selected pedigrees. They can hitchhike and are not independent worlds.

Express the larger width, treating absent alleles as zero. In this experiment
only connections from lower to higher indices are active. The original
two-unit study used heritable rank instead. Signed input and link sums are
reduced to their signs. Update all units together from the previous vector
and one input per completed tick. Clip the result to ±1023. Multiply the
sign of each state by its diploid motor weights and gain 96, then add to
the ordinary scores. Under this ordering the exact sensor history needed to
rebuild a width n state is at most n readings. This does not bound what the
environment or the native policy can encode. Depth is the longest path from
a nonzero input to a difference between two motor weights. It is an upper
bound on behavioral memory because paths can cancel or saturate.

## Paired environments

Use the same 64 unique seeds for all nine combinations. Draw in order with
NumPy default_rng(2700627).integers(2070000000,2140000000,64). Retain every
failure and tie without replacement. Permit only identical technical
retries. No tuning on this set. Train for 24 windows of 2,400 ticks and
increase risk in place for four windows of 3,600. Preserve population,
individual state, clock, fields and controllers across all boundaries.
Only counting windows reset. Every newborn starts with zero working state.

| Task | Extra input | Hazard | Target reading age K |
| --- | --- | --- | --- |
| blocks | Ending energy | Original staggered eight-tick hazard blocks, risk 144 then 384 per 1024 | 2 |
| alternating | Ending energy | Independent even and odd series at each site, each with eight samples per block at the same risks | 3 |
| cue | A fair sign at the occupied pre-action site, available after that tick | Four ticks later at that site only a negative sign permits spoilage, conditional risk 336 then 768 per 1024 | 4 |

For the first two tasks a change across adjacent balances can carry evidence
of the harvest one or two ticks ago. K denotes the age of the **earlier**
balance. For the cue, the unconditional risks are 168 and 384 per 1024.
No prediction or elapsed-time label is given to the extra units. The cue
is a designed positive control. Neither the alternate timing nor this
engine modification occurred in the historical GPU campaign.

| Arm | Width ceiling | History available to extra units at scoring |
| --- | --- | --- |
| grow | 6 | Full |
| cap | K−1 | Full |
| recent | 6 | Only the latest K−1 readings, throughout evolution |

For recent, replay the real history from zero, replacing earlier readings by
the oldest accessible one. Preserve the true number of inputs up to width.
Leave factual updates alone. At the end of grow training, additionally
copy the whole world into three simultaneous paired challenges. **Short**
uses the recent intervention from the shock onward. **Target** replaces just
the input of age K by that of age K−1 in energy tasks, or a separately keyed
fair sign for cue. **Older** makes the same type of substitution at age K+1.
The latter is an adjacent-age comparison and might also be useful. The
ordinary hard challenge follows the actual source with zero intervention.
All changes are confined to scoring. Future behavior can diverge normally.

## Observation and decision rules

On intact source and hard windows, sample absolute ticks equal to 7 modulo
19. Recreate the native action including the site update on scratch storage.
Check the observed action and factual state. Change only the Kth observation
for an alternative action. For energy require a nonempty harvest of magnitude
above one at the present site one or two ticks ago, a one-unit debit, exact
balance arithmetic, and both possible previous balances in 1 to 1023.
Hold the end balance, harvest magnitude and all later inputs fixed while
reversing the implied sign of intake. For cue use both signs for all agents
old enough. Young agents are never treated as old agents. Count gather after
a gain or safe cue only, minus gather after a loss or dangerous cue only,
over all matched probes. This is a controlled sensitivity measure, without
advancing the alternative. A width below K must give identical actions.

Use the 36 contrasts in [study.py](study.py) as one family. Resample whole
origins jointly 20,000 times with seed 2700631. Give percentile 95% and
two-sided Bonferroni bounds with tails 0.025/36. Use strictly positive
adjusted lower bounds for the stated directions and strictly negative
upper bounds for the opposite. Percentile intervals are descriptive at
boundaries, especially for constant outcomes. Missing ratio denominators
score zero. Report probe availability and donor losses separately.

For each task evaluate these twelve contrasts.

1. Grow survival through the hard window minus 0.5.
2. Grow survival minus each of cap, recent, short and target (four effects).
3. Older survival minus target survival.
4. Hard minus target breeders summed across the four windows. Count children
   born and becoming a parent in the same window, once per individual.
5. Final source mean expressed width minus silent width and minus recent
   expressed width (two effects). The silent mean includes both pairs.
6. Final fraction with depth at least K minus recent, and minus 0.5 (two effects).
7. Signed decision sensitivity over the last three grow source windows.

Require the cap, recent, short and target survival advantages plus positive
sensitivity for a claim that allowing growth yielded useful extra history
under this design. Require older over target for selective timing. Treat
excess width above silent and recent as a separate question, requiring both.
Depth alone cannot pass the test. Do not interpret present storage as a
universal limit or infer learning, unbounded growth or cooperation.

## Reproduction

From the repository root with Python, NumPy and g++ supporting C++20.
Use a new output file for each run. The single command with --one runs
one intact 72,000-tick schedule, with no branches and early stop on death.

```bash
g=examples/research/duet/experience/growth
python3 "$g/study.py" fresh.csv --jobs 4 > fresh-effects.csv
python3 "$g/study.py" fresh.csv --check > checked-effects.csv
python3 "$g/study.py" example.csv --one 0 --task alternating
```

[genome.hpp](genome.hpp) specifies inheritance. [field.hpp](field.hpp)
specifies sensing, probes and interventions. [study.cpp](study.cpp)
fixes the episode. The pre-existing default engine is unchanged.
