# What did the agents actually inherit?

**They inherited a way to compare past energy readings.** The energy
values themselves came from each agent's own life. A newborn could
inherit a different way of combining them, use that comparison when
choosing an action, and pass the wiring to its children.

The evidence comes from three different questions. We tested the
effect across independent starting populations, traced two recoveries
in one unusually fragile population, and changed the price of storing
information and the rules for becoming a parent. The answer depends
on which question we ask.

## How often did memory matter across new populations?

Each world started from 256 random policies on a 32 × 32 grid with
empty additional memory. Food quality followed two interleaved streams.
After 57,600 steps, risk rose and agents began paying for their own
memory. We kept each population, its environment and its past. We
then compared its ordinary future with two copies in which decisions
had limited access to the agent's own previous energy readings.

| Paired experiment | Starts | Reached higher risk | Survived intact | Two readings only | Third replaced by second |
|---|---:|---:|---:|---:|---:|
| [Earlier discovery](opening/LONG_RESULTS.md) | 256 | 46 | 4 | 0 | 0 |
| [Earlier repeat](origin_link/REPLICATION.md) | 256 | 64 | 7 | 0 | 0 |
| [Earlier forecast](origin_link/REPLICATION.md) | 512 | 126 | 7 | 0 | 0 |
| [New independent test](origin_link/independent/README.md) | **1,024** | **209** | **10** | **0** | **0** |

The earlier paired survival tests missed their planned threshold.
In the new test
each comparison yielded ten wins, zero losses and 1,014 ties. Both
passed with adjusted p = 0.0078125. Both tests rely on the same ten
survivors. Survival means at least one agent was alive at step 72,000.
It happened on fewer than one percent of starts in the new panel.

Among the 209 entrants, the prespecified forecast based on how many
agents carried one of three comparison circuits found nine of the
ten successes with two false alarms. A behavioral response forecast
found seven with one false alarm.
[All prediction errors](origin_link/independent/data/errors.csv)
are retained. These results concern this particular setting, with
a temporary early mating rule, shared developmental charges and a
scheduled change in food risk.

## Did survivors have to invent anything after risk rose?

In a [follow-up](filters/inheritance/EXTENSION.md), **all ten** new
survivors still survived on their own fields when mutation stopped
at 57,600. They also survived on four additional fields per origin
under the same restriction. When we replaced the third energy reading
by the second for scoring in those frozen populations, all failed.
Birth, inheritance and selection continued after mutation stopped.
This was a selected follow-up. It cannot give an unbiased survival
rate for all new starts.

The terminal wiring contained [two recurring comparisons](filters/inheritance/resilience_audit/README.md).
Call the latest reading A, the preceding one B and the third one C.

* In eight populations every survivor had a C−B output. It measures
  the drop from the third to the second reading.
* In two, every survivor had A−2B+C. That expression compares the
  most recent change with the one before it.

These are structural measurements before clipping, oriented by the
difference between rest and gather weights. They do not prove which
output won each decision. An agent may carry several comparisons.

## Does the same result hold without selecting winners first?

We ran [1,024 more worlds](origin_link/no_new/README.md) from random
policies. This time we stopped mutation at the risk increase in
**every** population that reached it, before knowing how it would
fare. Of 1,024 starts, 243 got that far. The other 781 count as
failures in every arm.

| Scoring during high risk | New mutations | Living populations at 72,000 |
| --- | --- | ---: |
| Ordinary | Allowed | 10 |
| Ordinary | Stopped | 12 |
| Use the second reading for the third | Stopped | 0 |
| Use the third reading for the fourth | Stopped | 14 |

All 12 frozen survivors died when we changed the third reading.
All 12 survived when we changed the fourth. Against third-reading
replacement, ordinary frozen scoring passed with adjusted
p = 0.0009766 and fourth-reading replacement passed with adjusted
p = 0.0002441. Both substitutions
changed scores in all 14 populations surviving the fourth-reading
test. Replacing the fourth reading was an active intervention.

We checked transmission at 1,302,614 births across the three arms
without mutation. In the 12 ordinary-scoring frozen endpoints,
**5,452 of 6,006 living agents carried a pair of memory strands never
seen together in the entry population**. Every individual strand
matched one present at entry. Reproduction could bring inherited
material together in new combinations.

The [wiring census](origin_link/no_new/census/README.md) also found
two exceptions to the earlier split. One population combined C−A
with A−B. Another contained two groups, one carrying A−2B+C and the
other twice C−B. These patterns describe the state at 72,000.
They may have different effects after clipping or weighting.

## Which parts of the circuit depended on that reading?

We [split the intervention](filters/inheritance/outputs/README.md)
across the outputs contributing to all seven action scores. We
changed the third reading only for the exact C−B, A−2B+C and C−A
rows, then only for the remaining rows in a separate run. In nine
of the 12 populations the first change caused extinction while the
second preserved survival. Two survived either change on its own
and one died after either change. These are selected comparisons.

Each of the 12 populations contributed four more field trials.
In **38 of 48**, changing the named outputs alone caused extinction
and changing the remaining outputs alone preserved survival. Of
those 38, changing all outputs together caused extinction in 37.
In the exception it left **337 agents alive**.

### An older reading mattered when the third was unavailable

The [337 survivors](filters/inheritance/outputs/exceptions/README.md)
had two copies of the same additional memory sequence. At 57,600,
just five agents carried the sequence. None had two copies.
Call the fourth, fifth and sixth energy readings D, E and F. In
the 326 surviving agents with a full six-step history, the sign
of the memory contribution to resting versus gathering behaved
like a sequence of questions. Did energy change from B to A?
If it stayed the same, did it change from E to D? If that too
stayed the same, did it change from F to E? This describes
one part of an action score. Agents also use other inputs.

We kept the third reading replaced and [ran to 86,400](filters/inheritance/outputs/older/README.md).
The population survived field 3820034805 and three more. Replacing
D with E killed it on all four. Replacing F with E instead changed
6,430 choices in 301,992 matched probes on field 3820034805.
All four populations still survived. A change can influence many
individual decisions without deciding whether a population persists.

### When did that older comparison matter?

We [split the test](filters/inheritance/outputs/older/ties/README.md)
according to whether the last two energy readings agreed. We
specified the split after seeing the four earlier fields, then
tested it on 12 additional food fields starting from the same
337 agents. In all four arms the third reading remained replaced.

| When we replaced the fourth reading with the fifth | Fresh fields with survivors at 86,400 |
| --- | ---: |
| Never | 12 / 12 |
| Whenever possible | 0 / 12 |
| Only when the latest two readings were equal | 0 / 12 |
| Only when the latest two readings differed | 11 / 12 |

Both planned tests used replacement only on ties as the comparison.
The baseline passed with adjusted p = 0.0009766. Replacement on
non-ties alone passed with adjusted p = 0.0019531. These trials locate a condition under which a single
population relied on older information. Even on unequal readings,
some decisions changed. One field lost survival under that condition
too. The tests do not establish how often such a strategy evolves.

### Was older information visible with the third reading intact?

A [separate check of saved states](origin_link/no_new/census/older/README.md)
kept real histories at 72,000. It covered the ten ordinary and 12
frozen survivors, with ten starting populations shared between
the two groups. We compared the same agents on all three probes,
requiring six readings and six memory rows. Each probe substituted
one reading at a time.

| Agents tested | Replace third with second | Replace fourth with fifth | Replace sixth with fifth |
| --- | ---: | ---: | ---: |
| 1,605 ordinary | 316 | 102 | 3 |
| 1,477 frozen | 248 | 229 | 25 |

The counts give agents with any difference in the seven memory
scores. All 25 frozen responses to changing the sixth reading
came from the same origin as the exceptional 337, this time on
its own field without the earlier third-reading substitution.
Four changed the sign of the rest versus gather contrast. In all
four the two latest energy readings were equal. This check is
exploratory. It cannot tell us whether the chosen action changed
or whether the population needed the older information to survive.

### A control can become a dependency

We also [returned the true fourth reading](filters/inheritance/outputs/restore/README.md)
after 14,400 steps of scoring with the third in its place. Thirteen
of 14 populations survived every variant of restoration. In one,
all 512 agents had a D−B output. The substitution had let it use
C−B instead. When we restored D, that population went extinct at
78,432. When we restored it only in D−B outputs, extinction came
at 77,015. Retaining the substitution at those outputs sufficed
for 512 agents to survive to 86,400, even when all other outputs
regained D. An unaltered branch of this same origin had survived
the earlier challenge with real inputs from the start.

## Where did a useful connection come from?

A forecast failure led us to look at one population in much greater
detail. See [the complete inheritance investigation](filters/inheritance/README.md)
for protocols, failed interventions, physical inheritance and controls.

We first [deliberately edited](filters/inheritance/ENCODINGS.md) the
wiring of 192 living agents once. The combined change saved all nine
familiar fields and all twelve fresh ones. On the original field 478
of 512 final agents both retained linked changes and expressed the
two comparisons. No newborn needed re-editing. The edit was large,
and it reproduced the intended scores exactly on only 18 of 191
joint carriers over the mature probe set. The population-wide result
cannot be attributed solely to the intended action contrast.

The most informative observation came from **two partial interventions
where the edited families disappeared completely**. Every final memory
strand in those two examples passed through an ordinary birth in an
unedited family. We went back to the original population and ran it
without editing anyone.

1. With the original mutation draws, 24 of 512 new food fields
   supported survival. In the [first success](filters/inheritance/history/README.md),
   child 171459 gained a connection on step 57,601. The connection
   added B to C−2B, giving C−B while another row retained A−B.
   The population fell to 12. It recovered to 396. Every final
   memory strand passed through that child's second copy.
2. On [256 separate fields](filters/inheritance/birth/contrasts.csv),
   survival fell from four to zero when we undid that mutation. The
   adjusted test missed. On [512 more](filters/inheritance/confirm/contrasts.csv)
   it fell from 14 to zero, passing the planned test. Supplying the
   connection as the only new mutation yielded 78 surviving fields
   out of 512. Disrupting access to the third reading lost all 78.
   Moving the change
   to the partner strand preserved the newborn's immediate scores
   and changed survival from 14 to 35 fields. That gained 34 fields
   and lost 13. Placement mattered. We have not isolated which
   other alleles contributed.
3. Changing the point mutation stream gave just **one unassisted
   recovery in 1,024 trials**, compared with 21 on the same food
   fields under the original draws. In that case 171459 missed
   the change. [Child 171944](filters/inheritance/alternative/README.md)
   acquired the same connection at 58,289 on another strand. Undoing
   it led to extinction at 59,003. Keeping it left 425 agents.
4. The later recovery failed on every one of 128 immediate food
   switches with mutation continuing. At 64,800 both histories
   survived all 24 [later switches](filters/inheritance/TIMING_RESULTS.md).
   Earlier tests left more time for extinction. This is evidence of
   changing sensitivity along two selected histories.

Both births arose from the same developmental population, 4082144908.
The later survivors all had 171459 in their family trees, but none
inherited its memory strands. Both changes occurred on the second
copy at site 45, on different strands present at the risk increase.
Their occurrence rates in independent founder populations remain unknown.

## What happens with less assistance?

**Mating.** A [fixed local rule](opening/gradual/README.md) lets a
gatherer become a parent only with at most two occupied cardinal
neighbors. Its eligibility test uses no date. One survivor from
the repeat still reproduced after we withdrew this permission.
In one [earlier cutoff](opening/gradual/CUTOFF_RESULTS.md), 165,747
births followed the return to rest-only mating. Several later cutoffs
failed. In a [fresh paired panel](opening/gradual/fresh/README.md)
just one of 256 populations with shared early costs survived.
None paying personally throughout survived. None of nine tests passed.
With a [wider constant rule](opening/gradual/WIDE_RESULTS.md), the
share of births involving gatherers fell during development then
rose again. All 17 entrants from 11 distinct founder seeds died
during high risk.

**Longer memory.** This is a separate task with prepared foragers,
a clock and a site signal predicting future risk. With the price
assessed from the first decision, a growth rule that can delay an
existing output produced [two lag-seven survivors in 24](headroom/from_birth/RESULTS.md).
Both survived substitution at ages six and eight, and both died with
age seven replaced. All eight planned tests missed. A five-step signal
under the same growth rule gave 14/24, and even a six-row ceiling
gave 17/24. That comparison was descriptive.

An [independent repeat](headroom/from_birth/repeat/README.md)
with 128 pairs yielded four intact survivors and none at cap six.
Three survived substituting either neighboring sign alone and died
with the seventh sign replaced. The fourth died with any of the
three substitutions. All four tests missed. After inspecting the
outcomes we noticed the four survivors had the largest positive
responses to the seventh sign during the last 7,200 mild steps.

### Could we predict survival before risk rose?

We [froze a rule](headroom/from_birth/forecast/PLAN.md) based on the
response observed in that repeat. During the last 7,200 mild steps,
we compared two versions of the same decision. We measured how much
more often agents chose to gather when the sign seven steps back was
positive instead of negative. We flagged the
population when the difference reached 1.5 percentage points.

On [256 fresh populations](headroom/from_birth/forecast/README.md),
we set the rule before starting the simulations. Afterwards a reader
used only developmental rows. We committed its [predictions](headroom/from_birth/forecast/data/predictions.csv)
before examining the high-risk outcomes.

| Prediction | Survived | Died |
| --- | ---: | ---: |
| Flagged | 14 | 3 |
| Unflagged | 0 | 239 |

Twelve of the 14 also survived when either neighboring sign was
replaced separately and died when the seventh was replaced.
Both planned enrichment tests passed. These tests ask whether early
behavior predicted two later outcomes. The earlier survival tests
comparing interventions still missed. The supplied foraging policy,
signal, clock and growth operation limit how far we can generalize.

## Audit trail

The [earlier investigation](OPPORTUNITY.md) and its
[archive receipts](OPPORTUNITY_RELEASE.md) retain their original
scope. Start the new audit with the [inheritance log](filters/inheritance/LOG.md),
[replay commands](filters/inheritance/REPLAY.md) and
[founder verification](origin_link/independent/REPLAY.md). These
are CPU research studies. No GPU campaign was restarted and no
production simulation rule was changed.

The [publication audit](CONTINUATION_AUDIT.md) lists seven earlier
manifest discrepancies and their scope. The current snapshot is
checked directly, including every protocol copy in public history.
From repository root, run the retained analyses and publication checks
with Python's standard library.

```bash
d=examples/research/duet/experience
python3 -BS "$d/verify_continuation.py"
python3 -BS "$d/check_publication.py" --history
```

## Examine the two births

The [interactive timeline generator](filters/inheritance/viewer.py)
makes one offline HTML file from the saved evidence. Use the date
control to inspect the recorded population, the share of strands
descending through the child's copy and the outcomes of food switches.
The points are observations from two selected histories. Lines between
observations are visual guides.

```bash
d=examples/research/duet/experience/filters/inheritance
python3 -BS "$d/viewer.py" Emergence_Two_Mutations.html
python3 -BS "$d/viewer.py" Emergence_Two_Mutations.html --check
```

[The protocol ledger](CONTINUATION_PROTOCOLS.csv) identifies 34
study plans by file, Git snapshot, date and SHA-256. It includes the
original inherited plan and exploratory protocols written after an
earlier result. All 34 have identical snapshot and current bytes.
The first two metadata columns refer to the study snapshot. Some
snapshots were local commits whose identifiers may not resolve on
GitHub. The public columns give the first matching branch commit
and its date. Publication can follow the collection of observations.
The dates record our workflow without independent timestamping.
