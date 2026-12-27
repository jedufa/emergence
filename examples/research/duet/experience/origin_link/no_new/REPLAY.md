# Audit and replay the no-new-mutation panel

The [protocol](PLAN.md) fixes the branches and two paired comparisons.
Use Python 3.10+ and, for simulation, g++ with C++20 on little-endian
Linux. Commands start at the repository root. No GPU or installed
Python package is needed.

## Check the observations

```bash
g=examples/research/duet/experience/origin_link/no_new
python3 -BS "$g/verify.py"
python3 -BS "$g/origins.py"
python3 -BS -m unittest examples.research.duet.experience.origin_link.no_new.test_no_new
```

[Verification](verify.py) reconstructs all 40,960 scheduled observations,
checks controls, validates the chronology, checks the hashes and
regenerates all summaries byte for byte. [Key checking](origins.py)
covers the recent studies and adjacent field and draw assignments.
To include the older 16 primary panels and check their published
digests, pass the extracted evidence directory as the sole argument
to `origins.py`.

* Each key has 24 developmental windows through 57,600, then four
  windows on each of four continuations. Every numbered entered table
  retains observations for windows begun with a living population,
  including those ending in extinction. After extinction the clock
  stops, cumulative records persist and new activity stays zero.
* The phase `source` denotes development. `hard` is the ordinary
  challenge with continuing mutation. In `frozen`, `third` and
  `fourth` all new mutations are disabled throughout the challenge.
  Only the last two replace an observation for scoring. The phase
  called fourth is mapped to blind inside the older accounting
  routine, which accepts this name for an extra private restriction.
* Each origin record includes the SHA-256 prefix from the opening
  observer, the first 512 steps or the earlier extinction. Its total
  births, ticks, decisions and charges cover development followed by
  the ordinary challenge. Branch and summary tables instead count
  each phase separately. A zero in a living-count field means no
  agents survived to that boundary.
* The 16 control histories retain every window from the original
  [driver](../../opening/follow.py), including its own two private
  interventions. Only development and the ordinary continuation have
  identical treatments here. We compare all 28 common records for
  each control, including founder and ancestry information.
* [Paired tests](measure.py) use each seed once, record the full
  contingency table, and compare the two-tailed binomial sum with
  twice the smaller tail capped at one. Both methods drop ties from
  the sign calculation. The difference column uses all 1,024 worlds.
  Each unadjusted probability is doubled and capped at one. Other
  pairings report descriptive counts and differences only.

## Check what changed

The [CPU driver](run.py) builds a private copy of the earlier
[opening experiment](../../opening/long.cpp). It reuses the established
mating and cost rules. The mutation switch passed into
[play](../../growth/field.hpp) controls both the native engine mask
and the additional [chromosomes](../../growth/genome.hpp). Disabling
mutation preserves natural parent choice and inheritance.

At every frozen birth the [inheritance check](inherit.hpp) traces
each chosen parental strand using the child's identity and tick key.
It compares width and every extra allele, both silent loci, and all
native policy and trait alleles from the chosen recombination blocks.
There must be two checked copies per birth. The native mutation
increment, memory point changes, size attempts and size edits must all
be zero. The raw `max_birth` field can be positive from inherited width.

In a restricted continuation `eligible_age` counts decisions with
sufficient observed history and network width for replacement.
`unequal_readings` also requires the two values to differ. `altered`
counts decisions whose action scores differ from the unmodified
calculation on that same branch. An altered vector can still give
the same winning action. The first reporting window with a difference
from the unrestricted frozen history in non-audit fields is recorded
as `first_different`. Zero means none observed. No such divergence
may precede the first score change. Exposure totals reflect different
times at risk after paths separate.

## Repeat from founders

Choose a fresh output directory for each run. To repeat one history
and its three private continuations use any index from 0 to 1,023.

```bash
python3 -BS "$g/run.py" one-frozen --index 0
python3 -BS "$g/verify.py" --raw one-frozen --index 0
```

For the full study use the following commands. The driver compiles
once for the study and again afterward for the unmodified controls.
The default is eight CPU workers.

```bash
python3 -BS "$g/run.py" frozen-study --jobs 8
python3 -BS "$g/verify.py" --raw frozen-study
```

The raw audit compares all reporting windows and controls as well as
the SHA-256 digest of each living native boundary. [Frame checks](frames.py)
verify the key, clock, births, deaths, recombination and mutation
counters, reconstruct the hidden states from actual readings and
check structural reach. At a frozen endpoint every additional
memory strand, including width and signed bases, must occur among
the entry strands. The `outside_source` column counts copies absent
from that set. It excludes silent loci, which are checked directly at
birth. Recombination can still produce new pairings.

Git retains the compact observations, control records, summaries and
frame digests. Native frame bytes are generated by the simulation.
No saved state is an input to a run. To generate another compact
directory from a complete run, use `verify.py --raw frozen-study
--write new-evidence`.

## Independent implementation check

An optional [technical replay](crosscheck.py) uses the alternate
implementation of mating eligibility with different compiler flags.
It runs the three private copies in reverse order. For each eligible
decision it copies the actual balance history, directly overwrites the
one selected ring-buffer slot with the next newer balance, and calls
the ordinary reconstruction. This checks the original scoring-time
substitution routine. Every observation and full boundary digest must
match after reordering the branches.

```bash
python3 -BS "$g/crosscheck.py" 0
```

Pass several distinct indices separated by spaces to check multiple
origins with a single compilation. These are replay checks only.
