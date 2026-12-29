# How far can every legal two-state threshold policy get?

29 December 2026 · [Detached threshold study](../PLAN.md)

## Frozen diagnostic before reading scores

Give the benchmark the advantage of choosing a single table after seeing all
the evaluation schedules and their outcomes, separately for T1 and T2.
No table changes between repeats, phases or polarities. No tuning or
selection of living populations. Do not read any four-state performance
to choose this class or objective.

Use the informative offers in the fixed packet file for origin 10500000,
entry 57600, repeats 0 through 63 and both starting polarities. Start every
one of the 128 lives per task at state zero and energy 64. No reproduction,
replacement, stock limit, deadline input or raw energy input. The table
reads the cue, chooses rest or gather, then updates from the cue and actual
energy rise. Every tick costs one, gathering costs another, and a gather
adds eight for good food or subtracts eight otherwise. The lethal action
and full payment count. At zero or below stop. Later scheduled decisions
count as misses. The target column scores actions. Only actual quality
affects physical energy. Decoy quality never enters this diagnostic.

A state has one of six threshold masks 0, 1, 3, 7, 6, 4 in increasing cue
bit order. It has a binary destination after each cue without a rise and
another for each gathered cue with a rise. A rest cannot give a rise.
The middle cue is food here and can pay. In T2 both extremes also have
both outcomes. Therefore the row count is 8 + 16 + 32 + 64 + 32 + 16
= 168 and there are **28,224 ordered tables**, covering either start
by labeling. The smaller blank-cue class would incorrectly forbid some
middle responses. In T1, dropping impossible negative rises and positive
gather losses reduces the number of row descriptions to 72. Check all
28,224 on both tasks and verify the T1 equivalences.

## Outcomes

* Maximize total final minus starting energy over all lives per task.
* Separately retain policies with at least 90% correct extreme actions
  across both extremes and all scheduled phases together. Maximize the
  smaller of the two fractions correct on middle offers during the first
  and second changed phases. Each fraction pools scheduled offers across
  all repeats and both polarities. Use integer comparisons without rounding.

Keep ties, deaths, scheduled counts, correct decisions and net payment.
For context report the unconstrained middle ceiling and the joint frontier
of net energy and worst changed-phase middle accuracy under the extreme
constraint. Replay representative winners independently. Audit packet
structure, controller enumeration and physical accounting. Success of
a four-state policy beyond a ceiling would rule out this entire two-state
class on these schedules for the same metric and conditions only. It
would not establish the need for four states, generalization, or how the
behavior arose.
