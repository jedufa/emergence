# A copied connection became an indispensable inherited computation

**CPU-only selected-history investigation, 28 December 2026.**
Seed 3957669562, copy rule, original six-row controller. The starting
point is the [earlier row withdrawal](../withdrawal/README.md).
The [staged plan](PLAN.md) records which questions were chosen after
the previous result. All conclusions below are conditional on this
one selected founder history, not independent-founder tests.

## What happened next?

* [Assembly](assembly/README.md) follows the two copies at birth,
  the first changed winner and the later branch that learned to
  distinguish opposing harvests. It tests the second copy separately.
* [Function](function/README.md) identifies which motor vote mattered.
  Two simultaneous edits rescued the population where each single
  edit caused extinction. A separate introduction into one agent at
  a time tests whether this result transfers to a rare variant.
* [Accessible paths](routes/README.md) derives the physical edit
  distances and counts possible strand pairs at all actual births.
* [Natural carriers](natural/README.md) follows all 35 agents that
  already expressed the simpler rule in the original history. Some
  made better individual choices with this calculation. Its last
  remaining strand combination disappeared at challenge tick 856.

[Changing the food schedule](phase/README.md) separates information
that is available but unused from information that is no longer
encoded. Under a three-phase schedule an external reader of existing
memory rescued all five fields. Under four phases it rescued none.
Evolution did not discover this reader during these diagnostic tests.

## Two writers of 365 inherited entries

The third physical row's 365 marked physical entries descend from
exactly two birth events:

| Writer | Tick | Strand | Copied position | Surviving alleles |
| --- | ---: | ---: | --- | ---: |
| 114612 | 39,025 | 1 | Inward link from row 0, −1 (site 31), copied from row 1 | 308 |
| 123314 | 41,941 | 1 | Sensory coefficient +1 (site 22), copied from row 0 | 57 |

The [365 leaf records](data/frame.marks.csv) and [1,220-node ancestry
table](data/frame.ancestry.csv) retain every transmission on the surviving
paths, including both strands. A mark disappears after a value change
or deletion; the table does not claim that later independent edits
to the same site never occurred. The observed paths have 77–120
parent-to-child transmissions. The 308 links occupy 207 living agents;
57 sensors occupy 43, with overlap.

## Separate what was copied

All three old controls regenerated the old result and all five state
hashes. The two row controls also reproduced the archived endpoints.
At the original challenge fork, development is complete and mutation
stops; every intervention leaves all unmarked alleles, widths, fees,
and the boundary population in place.

| Removed at fork | End population | Challenge ticks |
| --- | ---: | ---: |
| Nothing | 480 | 14,400 |
| 365 third-row marks | 0 | 801 |
| Other 1,308 marks | 505 | 14,400 |
| 57 third-row sensor marks | 512 | 14,400 |
| 308 third-row incoming-link marks | 0 | 1,085 |

On the four prespecified previously tested alternate fields, removal
of just the incoming-link marks gave **0/4** survivals; sensor-only
removal gave **4/4**. Both older row controls matched their stored
hashes on every field. Including the original field, the split was
0/5 versus 5/5. These five fields share identical development, so
they are not five independent evolutionary discoveries.
See [split outcomes](data/splits.csv) and [field outcomes](data/fields.csv).

At the first actual challenge decision, deleting the links changes 128
score vectors and 30 winning actions (29 gather to rest, one rest to
gather); deleting the sensor marks changes 23 score vectors and seven
actions. Replacing the third reading with the second changes 19
actions, 16 of which are also changed by link withdrawal.
The [512 matched action evaluations](data/frame.actions.csv) hold
the real current native state, fee, random key, observation history
and tie rule fixed. The factual prediction matches the executed action
for every agent in the real first challenge tick.

## Prevent the original write

A second experiment prevents just the −1 coefficient at birth in
114612, **not** the row, the growth event or its other inputs.
The sham clears and immediately restores that same coefficient.
All subsequent development mutation remains enabled in every arm.
The [full outcomes](data/prevention.csv), including the altered
challenge, reproduce across two builds.

| Arm | At 57,600 | Agents with path depth ≥3 | Intact challenge end | Challenge ticks |
| --- | ---: | ---: | ---: | ---: |
| Factual | 512 | 211 | 480 | 14,400 |
| Prevent the original write | 512 | 10 | 0 | 749 |
| Clear/restore sham | 512 | 211 | 480 | 14,400 |

The first different executed action occurs at decision 43,403,
4,378 ticks after the original writing event. Agent 127625
gathers in the factual run, rests in the prevented run.
The two original strand paths reach this very agent after 28
transmissions each; both end at writer 114612 at tick 39,025.
The [factual](data/witness-factual.csv) and
[prevented](data/witness-prevent.csv) witness contain the complete
phased genomes, paths, hidden values, recent history and scores.

Both native-state byte images are identical before the decision.
The only two physical allele differences in this agent are the same
site 31 on each strand (−1 versus 0). Its last six energy readings
(newest first) are 18, 12, 20, 14, 22, 16. The three hidden values are
−18, 12, 12 in the factual circuit and −18, 12, 0 in the prevented
circuit. The original silent copy has acquired influence: the third
unit now reads the previous energy balance. Removing it changes the
memory adjustment for rest from 96 to 192, while the gather adjustment
is unchanged at 192. With the identical native scores and stochastic
key, rest instead of gather wins.

Both the second and third units at this decision repeat B. Once
two positive balances exist, the repeated unit always casts the same
positive sign vote. This first example alone shows no discrimination
between earlier positive readings. For a test of discrimination, the
matched opposite-harvest probes in the final 7,200 development ticks
changed 6,501 of 32,068 choices (20.27%) in the factual and sham
worlds, compared with 7 of 33,741 (0.021%) after prevention. Those
histories had already diverged. The probes within them are dependent.

By the development
fork, 161 of the 207 link carriers have the third-row linear polynomial

    -A + 2B - C = (B - C) - (A - B)

where A is newest, B second and C third. Of these, 137 become
`-A+B-C` when the marked link is removed; 28 change the actual first
challenge action. For the other 24 the same expressed polynomial
persists through diploid sign masking and their action is unchanged.
The independent decoder reconstructs the original hidden states
exactly from the saved genomes and readings. No clipping mismatch
occurs in the observed third-row histories of the link carriers.
The [mechanism table](data/mechanism.json) includes every polynomial
pair, including exceptions.

Descendants of the same copied coefficient used it in at least
two distinct ways. Some repeated an earlier reading, others compared
successive changes in energy. These can be different branches of the
pedigree. The simulation supplied the energy sensor and sign-based
update rule. The observed formula arose within that architecture. Preventing the original write estimates its total effect in
this trajectory, including later mutation, mating and ecology. It
does not establish that the exact coefficient is essential in every
possible history or that second differences are generally necessary.

## Engine limit audit

The current [ordered growth controller](../../growth/genome.hpp)
and [observation path](../../growth/field.hpp) impose several distinct
constraints:

1. **Memory horizon:** edges point only from lower physical indices
   to higher; updates use previous hidden states. Six rows can convey
   at most six consecutive energy readings to the motor. No evolved
   self-loop, recurrence, independent register write, or arbitrary
   memory of another sensor is possible under this rule. Native body
   and world state can still convey history indirectly.
2. **Effective rather than physical capacity:** at the selected fork
   91/512 agents are at the six-row ceiling; no agent has a structural
   input-to-motor path of depth six, and 193 have no such path at all.
   Only 111/1,024 physical strands are at the ceiling. This census
   provides little evidence that the maximum width is the main
   immediate constraint in this population. Previous [12-row
   tests](../../ceiling/RESULTS.md) also did not show a general
   survival improvement from extra width in their tested ecology.
3. **Mutation access:** the ordered interpretation disables rank,
   reverse links and self-links but the physical point-mutation
   operator still proposes edits there. At the observed fork we
   enumerated all 68,164 equally weighted +/-1 adult strand edits.
   261 hit a saturated allele; 18,709 were nonsaturated edits at disabled addresses;
   7,647 were hidden by signed diploid expression. Another 20,302
   changed the expressed circuit but not its score contrasts on the
   actual history. 21,245 (31.17%) changed a memory score contrast.
   These are local opportunity counts, not newborn mutation rates,
   selection coefficients or a measure of viable mutations. A
   contrast change need not change the winning action.
4. **Activation and interference:** terminal copy creation is
   behaviorally silent. Future motor/edge edits and sexual pairing
   determine whether it has useful effects. Changing width costs
   energy even when it supplies no new distinction. The selected
   case spent 4,378 ticks before the first executed action changed.
   The observed successful link then passed down many generations.
5. **Expressivity:** sensory and incoming coefficients are signs,
   regardless of nonzero magnitude; output depends on hidden signs
   rather than their magnitudes. This makes some distinct reading
   sequences indistinguishable and constrains computation even with
   enough physical rows. The phenotype can nonetheless form a useful
   second difference from three readings via its intermediate values.

The [enumeration](inspect_fork.py) independently parses the exact
archived fork and verifies all 512 hidden states before any edit.
The complete [census and mutation accounting](data/access.json)
separate forbidden addresses from sign masking and history-specific
contrast neutrality. Neutral edits are not necessarily harmful:
they can store genetic variation or become exposed on a later
pairing. The numbers above should not be used to predict a speedup
or population survival benefit.

## Recommended next experiment

Prioritize **access to useful new computations** over increasing
the width ceiling. The [existing residual-copy construction](../access/decisions/RESIDUAL.md)
offers a clean start: an initially behaviorally neutral copy with
independent incoming deviations and output deviations, allowing
an edit to expose an alternative distinction. It has not yet been
used in an evolutionary campaign. Specify how references survive
sexual pairing and shrink, keep price, mutation opportunity and
output range explicitly controlled, then compare ordinary copy,
random wiring and residual variants on a small prospectively assigned
CPU panel. Measure time to useful actual distinction, inheritance,
and high-risk survival, not merely increased structural depth.

A separate later experiment could address the genuine finite-history
limit with an evolvable bounded recurrent state. Do not mix it into
the copy experiment; an intervention that supplies a ready-made
memory operation is a positive control, not a discovery by evolution.

## Reproduce

No production CPU or CUDA source was modified. These observers are
compiled in disposable copies using the established two independent
compiler/mate-predicate variants.

From this directory (Python 3.10+ and g++ with C++20):

    python3 -BS verify.py
    python3 -BS run.py /tmp/new-lineage
    python3 -BS run.py /tmp/new-lineage-alt --mode alt
    python3 -BS inspect_fork.py /tmp/new-lineage
    python3 -BS mechanism.py /tmp/new-lineage
    python3 -BS fields.py /tmp/new-fields
    python3 -BS fields.py /tmp/new-fields-alt --mode alt
    python3 -BS prevent.py /tmp/new-prevention
    python3 -BS prevent.py /tmp/new-prevention-alt --mode alt

The output folders must not exist. See [receipt table](data/receipts.csv)
for exact full-state and action-tape digests. The public witness text
has trailing spaces on lineage-list rows trimmed; the raw emitted
text identity is retained in the receipts. No private raw archive is
published. All final tables, both kinds of controls, actual first
decision and every ancestry edge for the 365 surviving marks are
retained here. The full deterministic raw files can be regenerated.
The preliminary compile failed on ambiguous observer identifiers;
the naming and disposable-main isolation were repaired before
any simulation. Both successful builds agree on the retained results.
