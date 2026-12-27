# Is longer memory reachable when the cue arrives seven ticks early?

After [doubling the ceiling](../ceiling/PLAN.md), the alternating energy
task showed little evidence for use of more than six readings. Test a
separate, intentionally favorable problem with an exact causal delay.
This is a new designed positive control. It does not show that early
agents discovered a new sensor or that longer memory spontaneously
helps ordinary foraging.

Use [growth's cue task](../growth/PLAN.md) unchanged except for delay
seven, ceiling and fresh origins. Start from the prepared energy policy
and one blank unit per chromosome. The sign delivered after each completed
tick is keyed to the pre-action site. Seven ticks later at that site only
a negative sign permits spoilage. Conditional risks are 336 and 768 per
1024 over 57,600 and 14,400 ticks. Native features including clock and
body state remain. The added circuit receives no harvest amount. The
ordinary policy and all memory mutations continue throughout.

## Before running the 48 pairs

Use 3440000009 + 47111 × i for i from 0 to 47. The development check at
1050000013 is excluded. No tuning or stopping on partial data. Keep
failures. Only retry identical inputs after technical failures.

Run each seed with ceiling six and twelve. The six-unit ordered circuit
must be invariant to changing the seventh reading at fixed native inputs.
At 57,600 also challenge copies of the larger-capacity trajectory.

* Repeat and zero keep just six readings, using the two reconstruction
  methods of the ceiling study.
* Target replaces only the seventh sign. Older replaces only the eighth.
  Both use the same separately keyed random sign. It may equal the
  factual one. Alter only scoring. Factual state keeps updating.

Test intact survival at 72,000 against six, repeat, zero and target,
then older against target. Finally, compare the number of twelve-unit
origins with a positive versus negative matched gather response over
source windows 22 to 24 combined. Zero counts, including no probes, tie.
Use the direction of the within-origin sum of favors minus avoids.
The probe compares positive and negative inputs even if the agent
changed site, hence measures sensitivity rather than predictive accuracy.

Use exact two-sided sign tests on discordances, Bonferroni adjusted for
six tests. Require favorable direction and adjusted p below 0.05 in
all six for a claim that the larger ceiling enabled useful, selectively
timed memory here. Report outcomes separately even when this joint
criterion fails. A few interesting lineages or an isolated decision
are insufficient. Absence of success does not imply impossibility.

```bash
d=examples/research/duet/experience/seven
python3 "$d/study.py" seven.csv --jobs 4 > effects.csv
python3 "$d/study.py" seven.csv --check > checked.csv
python3 "$d/study.py" one.csv --one 0 --cap 12
```
