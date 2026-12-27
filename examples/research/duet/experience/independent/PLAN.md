# Can a single reading support self-funded families from generation one?

## Design fixed before fresh origins

Every source founder, primary recipient founder and newborn starts with
30 units. Mating requires 60 per parent. A committed pair contributes 15
each to the child. Thus each first payment requires at least 30 units of
net earnings, twice the fee. The ledger observes actions, harvest, movement
charges and balances by UID. It checks each founder and the first payment
of each newborn cohort within its own window. Repeat payments require
only the usual mating eligibility.

Use 96 paired origins, in order, source `1340000011 + 2111*i` and host
`1350000031 + 2179*i` for `0 <= i < 96`. The two-unit ordered circuit and
the single raw ending-energy reading match `../memory/acquire.cpp`. All
circuit alleles and states begin at zero in the source. Two heritable ranks
permit at most one directed connection, with no cycle. Signs of input and
connection weights, rank order, and motor weights can evolve. The state
clips at ±1,023 and motor readout at ±1 with gain 96. This architecture
makes a one-step comparison accessible. No sign of change, previous value
or time difference is provided. The ordinary controller still sees native
features. Both source copies of its initial foraging cutoff locus are set
to the value corresponding to 64 to allow gathering above 32. This is a
designed founding policy and a strong architectural prior.

Use symmetric jungle, native clearance plus conservative waste transport
with divisor four, and independently staggered eight-tick hazard blocks.
Source risk is 144/1,024 for 57,600 ticks. Source mutation stays on, with
native mutation and a separate circuit rate of 8/1,024 per allele. Count
every 2,400 ticks and challenge a copy at 14,400 and 57,600. Sample living
donors with replacement into a matched fresh host. Copy native policy,
traits and circuit together, leaving hidden state, environment, age and
energy behind. Set recipient balances to 30. A missing source contributes
zero throughout its challenge. There are no retries. Both challenges run
at risk 384/1,024 for 1,800 then 5,400 more ticks in the same host.

## Matched interventions

At both checkpoints run **ongoing** with both mutations continuing, and
**intact** with both off. Recombination continues in each. At the final
checkpoint also run these controls with the same recipient population.

* **same** duplicates the newest level in place of the previous level at
  scoring once two readings exist. **cut** removes all state connections.
  **drop** duplicates only the channels carrying an algebraic first
  difference up to sign. Each also runs with mutation on (`_on`).
* **keep** duplicates only the other channels under frozen mutation. This
  isolates what the difference channels add to the rest of the system,
  including the ordinary policy.
* **reserve** leaves founders at native host balances and keeps mutation
  frozen. This diagnostic is outside the all-30 claim.

At absolute ticks congruent to 7 modulo 19 the intact and disconnected
frozen hosts also replay actual decisions against the updated world. For
the matched probe require two readings, realized harvest magnitude greater
than one, no truncation and feasible alternative previous balances. Keep
the ending balance, earlier hidden state, present native inputs, action
RNG and one-unit debit fixed. Substitute equal positive and negative
harvest magnitudes by changing the earlier balance. Count decisions that
gather only after a gain (`prefer`) or only after a loss (`avoid`).
These are selected feasible decision contexts. Check actual action identity
and count departures from algebraic differences due to clipping. These
observations never become a controller input.

## Prespecified family

Use one observation per origin including extinction and ties. Survival
means any living agent at host tick 7,200. Breeders are distinct agents
born after tick 1,800 who reproduce at least once within the same late
window, including those from later-extinct worlds. Use the final checkpoint
unless otherwise indicated. The ten paired contrasts in `study.py` are

1. Ongoing survival minus 0.5.
2. Ongoing late breeders minus the larger within-origin count under
   `same_on` and `cut_on`.
3. Ongoing late breeders minus `drop_on`.
4. Frozen intact survival minus 0.5.
5. Intact late breeders minus the larger count under `same` and `cut`.
6. Intact late breeders minus `drop`.
7. Keep late breeders minus the larger count under `same` and `cut`.
8. Late intact `(prefer - avoid) / matched`, zero if no matched probes.
9. Ongoing survival minus ongoing survival after only 14,400 training ticks.
10. The same duration difference for frozen intact survival.

Use 20,000 shared paired origin bootstrap draws with seed 134771. Report
percentile limits and two-sided Bonferroni family limits with 0.025/10 in
each tail. A positive contrast requires a strictly positive adjusted
lower limit. The priority claim of a majority under continuing mutation
requires 1. Dependence on earlier information and the specific difference
channels requires 2 and 3. Report the other tests separately. This design
tests finite transfers under chosen conditions, without claiming general
intelligence, lifelong persistence, or superiority to other architectures.

## Reproduction

Run from the repository root with C++20 g++, Python and NumPy. Use empty
output locations. Development pilot CSVs are headerless and separate from
the confirmation cohort. The payment observer is inserted into a private
temporary copy of the memory loop. The engine is unchanged.

```sh
d=examples/research/duet/experience/independent
python3 "$d/pilot.py" pilot --jobs 2
python3 "$d/pilot.py" extended --long --jobs 2
python3 "$d/study.py" development.csv --development --jobs 2
python3 "$d/study.py" fresh.csv --jobs 2 > effects.csv
python3 "$d/study.py" fresh.csv --score-only
python3 -m pytest -q "$d/test_independent.py"
```

## Development selection

Only the four old eligibility pairs, `1050000013 + 2111*i` and
`1060000019 + 2179*i` for `0 <= i < 4`, informed this selection. The pilot
compared ordered raw (model 0 here) with centered dense (model 1 here) at
risks 96, 112, 128, 144 and 224. At 28,800 ticks ongoing survival counts
were 0, 2, 2, 2, 0 for ordered and 0, 1, 0, 2, 0 for dense. At 224 both
lost every source. We extended ordered at 112, 128 and 144, reproducing the
first two checkpoints exactly. At 43,200 ticks ongoing counts were 2, 3,
3. At 57,600 ticks they were 3, 3, 4. We chose the last setting for its
ongoing count. One of those four ended at only 60 agents. Frozen intact
survival there was 3/4. These reused pilot outcomes give no reliable
estimate of the chosen setting's success probability.
