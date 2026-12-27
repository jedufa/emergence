# Neighboring policies helped founders reach a second generation

We [fixed two placements](PLAN.md) before 512 paired origins. No
prepared rest or foraging action entered the full policy draw. The
initializer drew all seven action rows symmetrically, made each
founder homozygous and assigned a common matrix to each designated
pair. Direct clock parity was masked. UID parity, age, resources and
other cues remained. The prepared aspects were the distribution of
pairs, the native body and layout, the balance input, the growth rule
and the hazard. Founders and newborns started at energy 30. A parent
needed 60. All expressed units including blanks cost 1/128 per tick.

The first placement put 127/128 designated pairs on neighboring cells.
Rotation of the odd slots left zero such pairs adjacent. Both used the
same multiset of matrices in each slot parity. The adjacent designated
pairs also had opposite sexes. The manipulation changed associations
with local conditions and access to a compatible partner. Identical
policies can make different decisions. These data do not establish
recognition or deliberate cooperation.

| Milestone per origin | Near | Split | Near only | Split only | Ties | Adjusted p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Any nonfounder became a parent by 2,400 | 175 | 65 | 134 | 24 | 354 | 7.96 × 10⁻¹⁹ |
| Two nonfounders had a child together by then | 117 | 31 | 97 | 11 | 404 | 1.91 × 10⁻¹⁷ |
| Alive at 2,400 | 30 | 5 | 27 | 2 | 483 | 0.0000130 |
| Alive at 57,600 | 28 | 5 | 25 | 2 | 485 | 0.0000452 |
| Alive at 72,000 | 1 | 0 | 1 | 0 | 511 | 1 |

Every count uses the same denominator of 512. The establishment rule
passed. There was no established population-level protection from the
shock. No two-reading near copy survived. Gradual and flat delays both
left exactly the same one origin alive at 86,400 with 512 agents. Its
restricted gradual copy failed. All three of these extra tests had
adjusted p = 1. Eight two-sided paired sign tests were adjusted together.
The raw children_reproduced field counts births with a nonfounder
parent. For this test we used the indicator of at least one such birth.

## One exceptional family

Index 114, seed 4011361055, was the sole direct near survivor. Its first
blank unit appeared by step 109, a nonfounder reproduced at 138 and the
first path reaching three readings appeared at 12,660. By 57,600, 470 of
512 agents had depth at least three, and 84,450 of the first 166,422
births involved a parent-child or shared-parent pairing. After 210,767
births the population numbered 509 at 72,000. Only original IDs 45
and 46 appear as ancestors of the final population and both are
ancestors of every remaining agent. That statement concerns the
pedigree, not physical survival of particular alleles. See the
[uninterrupted extension](../return_path/RESULTS.md).

## Is the start failing because storage is expensive?

These additional [payment schedules](../opportunity/PLAN.md) reused the
same 512 near starts. Only three distinct histories survived any direct
challenge, and each under a different cost rule.

| Cost from start → at shock | Living at 57,600 | At least one deep agent then | Alive at 72,000 | Sole surviving seed |
| --- | ---: | ---: | ---: | --- |
| All → all | 28 | 4 | 1 | 4011361055 |
| Connected → connected | 24 | 13 | 0 | — |
| Free → free | 24 | 17 | 1 | 4015945631 |
| Free → all | 24 | 17 | 1 | 4012065456 |

All four restricted groups had zero survivors. Every one of the ten
additional comparisons had adjusted p = 1. Free and delayed had an
identical pre-shock history. None of the apparent differences identifies
a preferred schedule. Making the intermediate changes cheap alone did
not make success routine. This result is distinct from the easier
prepared-founder experiment. The development pilot reports −1 when a
two-action or single-feature diagnostic is undefined. Removing the
unused telemetry from those fields left all 192 outcome records unchanged.

```bash
e=examples/research/duet/experience
python3 -B "$e/random_pair/run.py" pairs.csv --jobs 4
python3 -B "$e/random_pair/analyze.py" pairs.csv pairs-out
python3 -B "$e/random_pair/run.py" one.csv --one 114
python3 -B "$e/opportunity/run.py" schedules.csv --jobs 4
python3 -B "$e/opportunity/analyze.py" schedules.csv pairs.csv schedules-out
```
