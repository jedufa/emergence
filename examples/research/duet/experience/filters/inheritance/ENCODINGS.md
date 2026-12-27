# A one-time edit can propagate despite imperfect copying of the intended behavior

The [earlier experiment](../JOINT_RESULTS.md) overrode scores on every
decision, including those of newborns. [Withdrawing that help](../WITHDRAW_RESULTS.md)
left no survivors. This time we changed only existing physical alleles
of living agents at 57,600, replayed their actual observations and let
the normal simulator run. The two changes together yielded survivors
on all nine original fields, including the original failed world.
Descendants inherited the changes without further help.

This was a deliberate intervention on a selected population. A
[different solution in an unedited child](history/README.md) emerged
during the subsequent investigation.

## What was changed

In population 4082144908, 192 of the 512 living agents had an output
favoring rest over gather in proportion to C−A. Here A is the newest
stored energy reading, B the previous one, C the one before that.
Of these agents 191 also used B−A. Their first three rows in the linear
range computed A, A−B and A−C. Output signs oriented both differences
the other way. The interleaved food task gives a reason to compare
specific dates. The most recent energy change may concern the other
food stream. Movement and other energy costs make this an imperfect cue.

* **I** clears the sensor and the edge from row 0 on row 2. That row
  then takes the previous value of row 1, B−C. Its negative vote gives C−B.
* **R** negates all seven output alleles on row 1, on each strand of
  joint carriers. The vote becomes A−B. **N** zeros those alleles instead.
* **IR** and **IN** apply both corresponding operations. The one
  gap-only carrier gets I alone. IR changed 2,589 physical sites in
  192 agents, costing 6,647 unit steps. Among the 191 joint carriers
  the median was 14 sites and 36 steps, range 18–46 steps.
* **Sham** spends the same number of steps on each strand at silent
  addresses. Same step count does not equate evolutionary consequences.
  See the [failed identity check](LOG.md).

[Entry census](data/entry.csv) · [all physical edits](data/doses.csv) ·
[protocol](SCREEN.md) · [implementation](screen.py)

## How well did the encoded operation match the score override?

**Zero of 7,303,614** one-address replacements or pairs of unit steps
exactly reproduced the full joint target. Every candidate had a
counterexample by the sixth mature history. This [bounded search](small/README.md)
says little about approximation, other circuits or survival.

The [probe results](data/probes.csv) below count joint carriers matching
their **own** intended intervention on every history in each set, across
all seven extra-memory action scores. These are counts of controllers
with no discrepancies, including clipping at ±1,023. The age gate on
the old intervention kept it off for early histories. The new wiring
acts at every age.

| Operation | Feasible of 191 | All 133 mature | All 64 stress | All 4 early | Actual entry |
|---|---:|---:|---:|---:|---:|
| Unchanged or sham | 191 | 191 | 191 | 191 | 191 |
| I | 191 | 18 | 13 | 0 | 191 |
| R | 191 | 191 | 191 | 0 | 190 |
| N | 191 | 191 | 0 | 0 | 190 |
| IR | 191 | 18 | 13 | 0 | 190 |
| IN | 191 | 18 | 0 | 0 | 190 |
| IR with compensation | 44 | 44 | 39 | 0 | 44 |
| IR by changing internal signs | 191 | 18 | 13 | 0 | 190 |

Later units used row 2 in 186 of the 192 carriers. Changing the
information it carries also changes those units. IR missed 4,842 of
25,403 joint-carrier mature vectors. Errors reached 1,536 score units.
The 173 affected controllers all showed effects outside the two rows.
Compensation adjusts inputs from row 1 to later rows. It is infeasible
when an edge would need magnitude two. The gap-only carrier failed the
full mature grid under I or IR and passed with compensation. Setting
motors to zero can also differ from the original neutralization when
the substituted B exceeds the clipping bound. A finite probe pass is
only evidence on the tested inputs.

## Inheritance on the original nine fields

[Plan](RUN.md) · [117 endpoints](data/episodes.csv) ·
[windows](data/windows.csv) · [transmission records](data/traces.csv)

| Change at entry | Surviving fields | Living at end, summed | With both linked changes and both expressed comparisons |
|---|---:|---:|---:|
| Unchanged, sham, I, R or N separately | 0/9 each | 0 | 0 |
| IR | **9/9** | 4,433 | **4,137** |
| IN | 5/9 | 2,465 | 1,918 |
| Compensated IR on 45 feasible carriers | 1/9 | 443 | 408 |
| IR by internal signs | 8/9 | 3,771 | 3,536 |
| IR with C replaced by B during scoring | 0/9 | 0 | 0 |

Across 338,874 births in IR, each mark followed the transmitted
strand. Mutation away from the introduced value or deletion permanently
removed that mark. At the endpoint 4,391 agents retained at least one
interval and one companion change **on the same strand**, 4,148
expressed both oriented comparisons, and 4,137 met both criteria.
All nine fields contributed. Only 172 retained every introduced site
on at least one linked strand. These counts reuse a starting population.

On the original field an [independent replay](check/README.md) checked
26,210 births. Of 512 final agents, 478 met both criteria and 354 met
a stricter three-site criterion. No final strand matched the whole
edited sequence of the two successful source copies. The alternative
internal signs produced equivalent decisions at entry but diverged
after mating. [Mixed parental encodings](coordinates/README.md) caused
different decisions within ten ticks even without new memory mutations.

## Fewer recipients and other backgrounds

In a [second panel](FOLLOWUP.md) each of twelve new food fields got a
deterministic order of joint carriers. Each larger group included the
smaller one on that field. Here are [all 144 outcomes](dose/episodes.csv).

| IR recipients | 0 | 1 | 4 | 16 | 64 | 191 | All 192 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Surviving fields out of 12 | 0 | 0 | 0 | 1 | 4 | 11 | 12 |

Four single-recipient trials transmitted at least one marked site,
yet all died. The relation was not monotone on individual fields.
At 64 recipients, I alone survived once, R and the sham never did.
One of four IR successes and the I success lost **every recipient
family**. They prompted the [ancestry investigation](RESTORATION.md).
Among the same 44 feasible joint recipients, compensation gave one
survivor and direct IR none. There is too little evidence to rank them.

The [historical census](transport.csv) covers 1,024 S2400 starts with
236 entrants. Only this one had the matching early rows with the
negative companion. Five others had the opposite companion sign.
Flipping it there moves away from the sign introduced above.

| Other population | Eligible | Unchanged | I | R | IR |
|---|---:|---:|---:|---:|---:|
| 4085692848 | 31 | 0 | 0 | 0 | 0 |
| 4086305674 | 128 | 3 | 1 | 3 | 1 |
| 4130911568 | 5 | 2 | 2 | 2 | 1 |
| 4132619319 | 29 | 4 | 4 | 4 | 4 |
| 4272000488 | 133 | 2 | 3 | 2 | 2 |

Each row covers the original field and three more. The [80 outcomes](other/episodes.csv)
show no general rescue. These populations have different genomes,
some already survive, and none supplies a second matching failure.
