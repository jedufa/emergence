# Two ordinary births that depended on assembled policies

These examples were selected to show individual decisions, not to
estimate frequencies. Run one continuous history from random founders
with no checkpoint input or archived data. From the repository root,
the default command runs the survivor. The second runs the extinction.

```bash
e=examples/research/duet/experience/assembly
python3 "$e/replay.py"
python3 "$e/replay.py" --after
```

## A survivor on the exact threshold

In the [independent panel](LINKAGE.md), seed **4201051125** was the
first surviving mix origin with a parent who would never rest under
the four tested alternatives. Mixing policy blocks within inherited
strands was possible from the first birth. No mutations or added memory
were present. The first pair of resting nonfounders reproduced at
step 313. At step 2,400 the population numbered 486.

At **2,461** the first two parents themselves born after closure produced
child 6524. Parent 6485 had exactly 60 energy, the minimum for eligibility.
It chose rest. Replacing just its received action policy with any of
the four intact pairs available from its two progenitors at its own
birth changed that choice to gather. The nearest margin was three.
The action rule disqualifies a gatherer even when it could afford a child.

| Policy of agent 6485 | Rest | Gather | Winning action |
| --- | ---: | ---: | --- |
| Received | 139 | 131 | Rest |
| 00 | 92 | 98 | Gather |
| 01 | 104 | 174 | Gather |
| 10 | 137 | 147 | Gather |
| 11 | 171 | 174 | Gather |

Each digit selects one of the two homologs of a progenitor, lower UID
first. We checked all seven scores. The other parent of child 6524 was
6427 and would rest with three of its four intact pairs. The pedigree
is unusual. The parents of 6427 were 5459 and 5914. The parents of 6485
were 5914 and 6427. The two resting agents were therefore both a
parent–child pair and a pair sharing a parent. The engine allows this.
No evidence of active kin recognition follows from those IDs.

Across the 2,400 steps following closure there were 4,957 ordinary
births. Of those children 2,268 became parents. At step 4,800 the world
had **429 living agents**. The private choice test establishes a local
effect in the actual context. It does not show that the lineage would
have failed without this particular birth.

## A birth where both policies mattered

The following example was chosen after seeing the decision records. It
is the first seed in the [after treatment](WHEN.md) where **neither**
parent at the first qualifying birth could have rested with any intact
pair of policy copies from its own two progenitors. No point mutations,
extra circuits or charges operated. The population later died.

### One history

Seed **4200186154** started with 256 random policies at energy 30. Each
founder carried its own policy on both homologs. The first birth was at
step 6 to two gathering parents. The first two resting nonfounders to
have a child did so at 413. By step 2,400 there had been 6,148 births
and 424 agents remained. Until this point every parent passed on one
intact policy homolog.

Starting with step 2,401, both parents had to rest simultaneously and
the 14 policy blocks could pass independently to each new child. Trait
blocks continued passing independently as before. The first ordinary
birth came at 2,403. At **2,515**, child 6575 was the first one whose
two parents had both been born after the change. They stood on adjacent
sites 710 and 742. Parent 6465 was born at 2,441 and had 86 energy.
Parent 6471 was born at 2,446 and had 62. The required minimum was 60.
Both chose rest, contributed 15 each and the newborn received 30.

### Holding the decision context fixed

Keep each agent’s site, energy, age, body, UID, sensory inputs and
everything else in the world fixed on this step. Replace its policy
alone with each possible pair of intact homologs available at its
birth. The first digit selects a copy from its lower-UID progenitor
and the second from its higher-UID progenitor. For 6465 their IDs were
5887 and 6373. For 6471 they were 5889 and 6081. Scores below are
integer decision scores, not energy. The highest wins.

| Agent | Policy | Rest | North | East | South | West | Gather | Attack | Choice |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 6465 | Received | 43 | −8 | −74 | 18 | −52 | 36 | −90 | Rest |
| 6465 | 00 or 01 | 2 | −1 | 8 | −14 | −20 | −5 | −98 | East |
| 6465 | 10 or 11 | 24 | 19 | 46 | 8 | −37 | 34 | −132 | East |
| 6471 | Received | 86 | −59 | −24 | −95 | −35 | 63 | −92 | Rest |
| 6471 | 00 | −16 | −22 | 50 | 111 | 22 | 104 | −111 | South |
| 6471 | 01 or 10 | −2 | −49 | −51 | 25 | 11 | 111 | −108 | Gather |
| 6471 | 11 | 22 | −61 | −87 | −129 | 3 | 42 | −142 | Gather |

Every control choice would have disqualified its agent. Even the east
move into an occupied site would count as an attempt to move. A failed
move does not count as rest. Neither real decision was a tie. The
private scores did not influence the simulation. The [Python check](linkage.py)
reconstructs the native inputs, six physical policy strands, integer
midpoints and first-maximum choices independently of the C++ controller.

This is evidence that reassortment can produce a specific mating
opportunity. It does not show that the same agents would have reached
those states with different policies throughout life, or that this one
birth made the population viable. Despite 722 births after closure,
including 360 to two post-closure parents, **the population went extinct
at step 3,648**.
