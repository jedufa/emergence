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
| [Earlier repeat](origin_link/VALIDATION.md) | 256 | 64 | 7 | 0 | 0 |
| [Earlier forecast](origin_link/FORECAST.md) | 512 | 126 | 7 | 0 | 0 |
| [New independent test](origin_link/independent/README.md) | **1,024** | **209** | **10** | **0** | **0** |

The earlier repeats missed their planned threshold. In the new test
each comparison yielded ten wins, zero losses and 1,014 ties. Both
passed with adjusted p = 0.0078125. Both tests rely on the same ten
survivors. A living endpoint means at least one agent reached 72,000.
It happened on fewer than one percent of starts in the new panel.

A frozen forecast based on how many agents had one of three comparison
circuits found nine of the ten successes with two false alarms. A
behavioral response forecast found seven with one false alarm.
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

The end populations used [two recurring comparisons](filters/inheritance/resilience_audit/README.md).
Call the latest reading A, the preceding one B and the third one C.

* In eight populations every survivor had a C−B output. It captures
  the change over the older of two consecutive intervals.
* In two, every survivor had A−2B+C. That expression compares the
  most recent change with the one before it.

These are structural measurements before clipping, oriented by the
difference between rest and gather weights. They do not prove which
output won each decision. An agent may carry several comparisons.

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
   connection as the only new mutation gave 78 survivors, all lost
   when access to the third reading was disrupted. Moving the change
   to the partner strand preserved the newborn's immediate scores
   and changed survival from 14 to 35 fields. The way the change
   travels with other alleles matters.
3. Changing the point mutation stream gave just **one unassisted
   recovery in 1,024 trials**. In that case the first child missed
   the change. A [later child](filters/inheritance/alternative/README.md)
   acquired the same connection at 58,289 on another strand. Undoing
   it led to extinction at 59,003. Keeping it left 425 agents.
4. The later recovery failed on every one of 128 immediate food
   switches with mutation continuing. At 64,800 both histories
   survived all 24 [later switches](filters/inheritance/TIMING_RESULTS.md).
   Earlier tests left more time for extinction. This is evidence of
   changing sensitivity along two selected histories.

Both births arose from the same developmental population. Two routes
to the same comparison are documented here. Their occurrence rates
in independent founder populations remain unknown.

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
A wider density rule [reduced dependence on gathering parents](opening/gradual/WIDE_RESULTS.md)
during development, then became more permissive again. Every one of
its 17 entrants died during high risk.

**Longer memory.** This is a separate task with prepared foragers,
a clock and a site signal predicting future risk. With the price
assessed from the first decision, a growth rule that can delay an
existing output produced [two lag-seven survivors in 24](headroom/from_birth/RESULTS.md).
Both survived substitution at ages six and eight, and both died with
age seven replaced. All eight planned tests missed. A five-step signal
under the same growth rule gave 14/24, and even a six-row ceiling
gave 17/24. That comparison was descriptive.

## Audit trail

The [earlier investigation](OPPORTUNITY.md) and its
[archive receipts](OPPORTUNITY_RELEASE.md) retain their original
scope. Start the new audit with the [inheritance log](filters/inheritance/LOG.md),
[replay commands](filters/inheritance/REPLAY.md) and
[founder verification](origin_link/independent/REPLAY.md). These
are CPU research studies. No GPU campaign was restarted and no
production simulation rule was changed.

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

[The protocol ledger](CONTINUATION_PROTOCOLS.csv) identifies 29
study plans by file, Git snapshot, date and SHA-256. It includes the
original inherited plan and exploratory protocols written after an
earlier result. All 29 have identical snapshot and current bytes.
Some snapshots were local commits while the GitHub branch was being
updated. Those object identifiers may not resolve through GitHub.
The ledger documents sequence and integrity. It is not a third-party
timestamping service.
