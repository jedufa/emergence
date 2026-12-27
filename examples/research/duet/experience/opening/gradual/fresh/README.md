# Fixed local mating and storage fees from the start

**None of 256 populations survived to 72,000 with personal fees from
the first decision.** Thirty-eight reached the increase in risk.
Sharing early costs gave 36 entrants and one survivor. This repeats
the earlier observation that a fixed local mating rule can produce a
survivor under shared early costs. The experiment leaves open whether
personal pricing can produce one. All nine planned comparisons missed
the cutoff.

The [prospective design](PLAN.md) used 256 new seeds, each with
independent random founder policies, no extra memory strands, no
calendar in the mating rule, and the same scheduled risk increase.
A gathering parent could have at most two occupied cardinal neighbors.
PL pays personally throughout. SL redistributes each assessed bill
through 57,600, then becomes personal. Each decision can generate
a one-unit charge with probability expressed width divided by 128.

| Endpoint | Personal PL | Shared early SL |
|---|---:|---:|
| Origins | 256 | 256 |
| At least one birth | 253 | 253 |
| Alive at 2,400 | 38 | 36 |
| Alive at 4,800 with a rest/rest birth after 2,400 | 38 | 36 |
| Alive at 57,600 | 38 | 36 |
| At least one agent with a deep path then | 5 | 17 |
| Intact survival at 72,000 | 0 | 1 |
| Keep two readings | 0 | 0 |
| Replace third with second | 0 | 0 |
| Replace fourth with third | 0 | 1 |

A deep path spans three or more readings. Its presence does not tell
us which decisions use it. None of the personal entrants had a
majority with such paths. Two shared entrants did, and one of the
two still died. Thirty-four origins reached risk under both laws,
four under personal only and two under shared only. The same split
held for establishment at 4,800. Both two-sided tests had raw p
0.6875. Every [adjusted p](data/paired.csv) was 1.

## Similar numbers of births concealed different populations

After seeing the endpoints we compared the [34 matched entrants](data/matched.csv).
Both arms had reached exactly 512 agents in every one of these
populations by 57,600. Their total numbers of births in development
differed by just 0.23%. Their numbers of agents carrying deep paths
differed substantially.

| Through the increase in risk | Personal PL | Shared early SL |
|---|---:|---:|
| Developmental decisions | 970,091,538 | 969,146,157 |
| Developmental births | 5,570,814 | 5,558,118 |
| Storage debits | 8,775,354 | 12,723,872 |
| Living agents at 57,600 | 17,408 | 17,408 |
| Sum of expressed widths | 20,867 | 32,641 |
| Agents with a deep path | **22** | **740** |
| Populations with a deep path | 4 | 16 |

This is exploratory. The comparison conditions on reaching high
risk in both arms. Agents share ancestry within each population.
The two largest shared groups of deep agents account for 656 of
740. Neither individual agents nor repeated births are independent
origins. The result illustrates why counting births alone can miss
a change in inherited structure. It cannot establish that sharing
charges generally improves survival.

## A second survivor with no mating calendar

Seed **3971460853** reached the risk increase with 512 agents in
each arm. Under personal pricing there were 164,862 developmental
births and zero agents with a deep path at entry. The intact world
died 966 steps later. None of its three scoring restrictions ever
changed a score. Under shared early pricing there were 165,851
developmental births and 371 agents with a deep path at entry.
This population finished with 492 agents, 488 with deep paths.

| Shared early challenge | Steps lived | Decisions | Changed score vectors | Births | Living at 72,000 |
|---|---:|---:|---:|---:|---:|
| Intact | 14,400 | 6,290,364 | 0 | 39,387 | 492 |
| Two readings | 819 | 94,289 | 19,853 | 301 | 0 |
| Third replaced | 742 | 89,206 | 15,144 | 305 | 0 |
| Fourth replaced | 14,400 | 6,600,334 | 714,417 | 42,084 | 479 |

The fourth-reading intervention changed many scores and still left
the population alive. The third-reading intervention led to rapid
extinction. The copies change scoring only, preserving actual history
writes, pricing and inheritance. Later opportunities can differ
once behavior changes. Exposure also differs because one restriction
lived much longer. This comparison supports a role for the third
reading in this selected case. It does not show the fourth was
unused, identify a unique circuit or establish population-level
dependence.

Across the [whole panel](data/restrictions.csv), replacing the third
reading altered some scores in only three of 38 personal entrants
and 13 of 36 shared entrants. The fourth-reading replacement did
so in zero and five respectively. A null effect with zero changes
cannot demonstrate that an available computation would be useless.

## Coverage and verification

All 512 intact histories together had 4,671,259 elapsed ticks,
2,133,163,191 decisions, 12,184,044 births, 12,314,624 deaths and
23,580,557 debits. Births involving one or two gathering parents
numbered 1,642,357 with personal fees and 1,548,107 with shared
early fees. Private continuations and repeat checks are excluded.

The [audit instructions](REPLAY.md) reproduce the experiment and
tables. To regenerate the [matched comparison](matched.py), run
`python3 -BS examples/research/duet/experience/opening/gradual/fresh/matched.py`.
All 20,480 reporting rows reconstructed exactly. Both implementations
agreed on all 200 control rows, covering both arms at indices 0 and
128 plus the intact survivor. The age fixtures and four synthetic
audit tests passed. The origin comparison confirmed no overlap with
the 2,296 archived seeds or the 72 earlier local starts.

[Totals](data/totals.csv) · [all histories](data/origins.csv) ·
[all private copies](data/branches.csv) · [fingerprints](data/records.json)
