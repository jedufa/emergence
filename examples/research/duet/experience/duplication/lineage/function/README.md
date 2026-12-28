# What did the copied connection do?

The selected population needs a **timed vote to gather**. It can
survive with a simpler calculation than the one it evolved. Clearing
either of two coefficients throughout the population caused extinction
on all five challenge fields. Clearing both together produced **512
survivors on each field**, with every surviving agent expressing the
earlier change in energy.

This follows the [ancestry study](../README.md) at origin 3957669562,
copy rule 1. All comparisons start from the same 512 agents at tick
57,600. They reuse the original field and four previously tested
alternative hazard fields. These are five tests of one selected history.
Mutation is off during each 14,400-tick challenge. Inheritance, mating,
energy fees and the native action competition remain active. The
[protocol](PROTOCOL.md) records how earlier findings motivated later
tests. No production engine code changed.

## The direct action vote matters

Let A, B and C denote the newest three observed energy balances, newest
first. The third memory row computes **D = −A + 2B − C** before
clipping in 162 agents. Among these, 161 carry the copied inward link
at site 31. Removing just the marked copies changes D to −A + B − C
in 137. These 137 agents are the targets at the fork. The target rule
is re-evaluated in every newborn. Shared ancestry can produce the
same computation in different backgrounds, including 123 distinct
unordered target pairs of memory strands at this fork.

[The first study](data/results.csv) keeps the actual genome and
history intact, testing changed scores in private copies of the
controller. Ninety-two of the 137 targets also route this row to later
rows. The direct and downstream votes can therefore be tested separately.

| Intervention on the marked input | Fields surviving |
| --- | ---: |
| Intact or exact formula reconstruction | 5/5 |
| Remove in all carriers | 0/5 |
| Remove only in targets | 0/5 |
| Preserve in targets, remove elsewhere | 5/5 |
| Remove only for the target row's own motor vote | 0/5 |
| Remove only for signals to later rows | 5/5 |

With at least three readings, setting the target value to 0, +1, −1,
−D, B−A or A−C, including propagation to later rows, gave 0/5 each.
Simply rotating signs between targets with **identical seven motor
weights** also led to extinction at 957–1,315 ticks. The rotation
preserves the instantaneous distribution of that row's motor scores
within each group. Assigning the right vote to the right individual
matters. Other scores and total action preferences need not have the
same distribution.

## What information is sufficient?

D equals (B−C) − (A−B). In this environment each site has two
interleaved hazard streams. The change B−C spans the earlier decision
in the current phase. A−B spans the intervening phase. Balances also
reflect costs, births and other events.

* Substituting B−C for D from the third reading onward retained all
  five populations with full propagation or just a changed direct vote.
  Even **one bit** indicating B>C, encoded as +1/0 or +1/−1 and
  propagated to later rows, retained 512 agents in every field.
  The corresponding negative-versus-other partitions lost all five.
  The rest of the controller and the first two readings were unchanged.
* In a separate [timing comparison](data/direction.csv), all arms
  start changing the direct vote only after six readings. Using the
  sign of the change ending one through five ticks earlier retained
  **0, 4, 0, 4, 0** fields, respectively. The observer can supply
  lags some genomes cannot access. The shared minimum age differs
  from the first experiment.
* [Private action probes](data/probe.csv) sampled 1,611,902 mature
  target decisions on intact trajectories. Of 306,889 same-site
  cases with a simple earlier harvest and both hypothetical balances
  admissible, 231,833 gathered only under a positive earlier result,
  zero only under a negative result, 24,737 under both and 50,319
  under neither. Only the direct vote was rescored.
* In the [matched action audit](data/audit.csv), intact choices
  gained 588,622 immediate energy units over rotated votes across
  419,209 gather/rest switches. Opposite-phase hazard labels on
  these same switches gave −415,520. Independent risk at 384/1024
  gives an expected −30,782.75. The comparison with B−C instead of
  D gave a net −37 units on 84,277 gather/rest switches. These totals
  omit other action changes and all subsequent consequences. Sampled
  actions are correlated, and the alternative hazard labels are
  private valuations of fixed choices.

## A continuing dependence

[Pulses](data/pulse.csv) removed only the direct contribution of
the marked input. Restoring it after 1, 16 or 64 ticks rescued all
fields, after 256 ticks four fields, and after 512 ticks none.
Allowing ordinary behavior for 7,200 ticks before switching off
the contribution still led to extinction within another 542–1,066
ticks. Under intact controls, every original agent was gone by tick
512. The target became a lasting majority of at least half the living
population by ticks 277–309, then reached sustained 100% by ticks
1,988–5,879. [Birth and death counts](data/flows.csv) balance over
every recorded interval.

## A genetic rescue with ordinary scoring

The [physical edit experiment](data/deletion.csv) clears specified
addresses once, then replays each changed circuit's own past balances.
All descendants use ordinary scores and the actual donated strands.
Site 22 is the third row's current input, 31 the link from row zero
and 33 the link from row one. Site numbers are zero based.

| Globally cleared | Initial agents with B−C | Survivors |
| --- | ---: | --- |
| Neither | 14 | 480, 512, 512, 505, 512 |
| 31 | 17 | Extinct by tick 1,289 in every field |
| 22 | 27 | Extinct by tick 926 in every field |
| 31 and 22 | 187 | 512 in every field |

All four combinations also clearing 33 failed in every field. The
double edit clears 901 nonzero alleles in 307 agents. Restricting
the two cuts to the 137 targets also rescued 5/5 fields. This
population-wide compensation leaves the controller width and its
cost unchanged. A simultaneous replacement across a large population
does not measure whether a rare variant can establish itself.

## Introduce one variant at a time

Exactly 20 targets can be changed by one +1 edit at each of 31 and
22 on the same marked chromosome with a partner too short to express
that row. [Background counts](data/background.csv) show 14 distinct
unordered memory pairs, 13 focal strands and 12 expressed circuits
among them. We edited one agent per world, paired each with its own
intact outcome, and followed its focal strand through real inheritance.
The intact world is shared among all 20 owners on each field.

| One owner edited | Births as parent | Direct transmissions | Labels at 256 | At 1,024 | At 14,400 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Intact | 255 | 125 | 51 | 9 | 3 |
| Clear 31 | 163 | 79 | 28 | 0 | 0 |
| Clear 22 | 179 | 91 | 40 | 5 | 0 |
| Clear both | 257 | 129 | 50 | 6 | 0 |

Counts pool 100 owner-field contexts per arm. Grouped by
[unordered memory pair](data/donor_groups.csv), each single edit
reduced the sum of owner births in 12 of 14 backgrounds, tied in one
and increased it in one. The double edit reduced it in five, tied in
one and increased it in eight. In 582 of 789 births carrying a doubly
edited strand, the new pairing expressed D. Only 207 expressed B−C.

[Individual records](data/individual.csv) stop at irreversible label
loss or the horizon. Later copies of an extinct label are zero.
Population at that stop does not measure final world survival.
The three intact end labels all came from owner 168761 on different
fields. Double editing recovered much of the early reproductive output
in aggregate. These trials provide little information about long-term
establishment because even unedited labels usually disappear.

## How narrow was inheritance?

Tracking [all 1,024 starting strands](data/natural.csv) in each
unchanged world left just **3, 2, 4, 2 and 4** original strand labels
at the horizon. The [15 surviving records](data/retained.csv)
represent nine physical strands from eight owners and seven distinct
memory sequences. All 5,042 terminal chromosome copies carry the
marked link. The 14 original B−C agents contributed 48 births as
parents across the five fields. No strand label from these agents
remained by tick 1,024. Their backgrounds, locations and histories
differ from those of the D carriers. These data describe the outcome
of the population and cannot assign that difference to the polynomial
alone.

## Reproduce

From this directory with Python 3 and a C++20-capable g++ supporting
`-ftrivial-auto-var-init=pattern`, run

```sh
python3 -BS verify.py
python3 -BS verify.py --replay /tmp/duet-function-new
```

The first command checks the retained tables, historical comparisons
and [paired receipts](data/receipts.csv). The optional full replay
requires a new directory. It regenerates and checks raw state and
observer digests as well as every retained table. Allow about 1 GiB
of scratch space. Each study builds in a temporary source copy using
the existing serial opening harness. Two builds use different g++
optimization flags and equivalent implementations of the opening
mating predicate. Each regenerates the development trajectory, three
historical challenges and all five archived state hashes. The two
builds agreed on all recorded outputs, including raw digest manifests.
One const-qualification compile error in the first individual observer
was corrected before simulation.

The six studies execute 595 challenge branches per build, including
305 one-agent and shared-control branches. Including repeated historical
checks the two builds executed 5,265,010 CPU world ticks. No GPU or new
evolutionary origins were used.
