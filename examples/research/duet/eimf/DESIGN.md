# EIMF 1.1 development design

[Roadmap and starting point](../../../../ROADMAP.md#start-here) ·
[Original scientific design](../../../../docs/research/Emergence_EIMF_Design_v1.md) ·
[Using the instrument](README.md)

EIMF investigates emerging cognitive capabilities, the computational and
evolutionary conditions they require, experimentally supported limitations
and unexpected adaptive behavior. It must leave the evolutionary process
independent. The current implementation is a detached instrument for Duet.
This revision changes the implementation sequence in v1.0 `8. The original
document remains available for the scientific definitions and stronger
experimental requirements.

## Four questions for every investigation

| Pillar | First implemented question | Evidence and boundaries |
|---|---|---|
| Computational capability | Which part of the controller can express a change after different histories? | [Threshold](THRESHOLD.md), [recorded choices](REALIZED.md), [readout](READOUT.md) and [score interventions](COMPENSATION.md). Separate algebraic exclusions from observed failures. |
| Evolutionary accessibility | Can a specified response be constructed, found and reached through small edits? | [Access](ACCESSIBILITY.md) and [selection](SELECTION.md). Direct search, local edits and natural reproductive success have different denominators. |
| Intelligence assessment | Did experience improve subsequent choices and produce a consequential benefit? | [History](HISTORY.md), [detached tasks](LAB.md), [evidence](EVIDENCE.md) and [time profiles](PROFILE.md). A hidden difference alone earns no cognitive claim. |
| Open-ended discovery | What changed, and what else should we investigate? | [Observation](OBSERVATION.md), [captures](CAPTURES.md) and [investigation](INVESTIGATE.md). A deterministic mixed sample includes unusual, ordinary and lost cases. |

### Historical investigation across all four questions

For each capability, ask when the mechanism first appeared, if its carrier
had a chance to use it and whether the same behaviour later reappeared
through another family. Include unsuccessful births and every assigned
origin. State which observations can be reconstructed and the domain on
which two controllers agree. Report missing history separately. A terminal
sample alone cannot answer a first-appearance question.

Use [Retrospect](retrospect/README.md) for executable historical checks.
The [architecture](retrospect/ARCHITECTURE.md) binds source, behaviour,
ancestry and intervention timing. Freeze any candidate rule before testing
it on independent prospective origins. The historical analysis leaves
Investigator's draw and the evidence grades unchanged.

The [first complete study](retrospect/FINDINGS.md) adds two checks to
this workflow. First, test whether the world can supply any sequence that
separates the tables. Second, preserve the original genomes when two
action graphs agree. Their descendants may differ under matched mutations.
The [reproduction guide](retrospect/BATCH.md) covers the study boundaries.

### Preserve freedom to evolve

The only interface from a reference experiment to EIMF is a copy of
evidence. The CLI writes answers to standard output. It has no campaign
launcher, GPU dependency, reward callback, mating filter, RNG stream,
command queue or write path into a world. The detached studies use
separate controller state, copied inputs and hash-addressed schedules.
Every envelope denies execution authority. No anomaly, capability label or
assisted policy may affect admission to a reference population. A future
online integration must compare reference outcomes with and without the
observer, including RNG and continuation identity. Collecting additional
evidence must respect existing retention and resource rules.

### Diagnose several causes at once

`diagnose` gives one independently scoped finding and follow-up at each
of twelve stages. `subject` preserves multiple limitations for one UID.
An exclusion can be structural, limited to a recorded context or evidence
of low opportunity. Failing an experiment never proves the stage is the
only obstacle. Especially distinguish the following.

1. **Observability and connectivity.** What reaches the private update?
   Which rows can affect relative action scores?
2. **Representability and reachability.** Which choices are algebraically
   permitted? Can a surviving sequence drive the required internal states?
   Allowing arbitrary signs can exclude a response, but cannot prove it
   reachable.
3. **Retention and integration.** Does an earlier distinction survive a
   common future? Can that distinction interact with a current stimulus?
4. **Expression and utility.** Which action actually wins? Does it improve
   outcomes on an identical future? Account for conditioning on survival.
5. **Affordability and evolvability.** Compare net benefit including costs.
   Distinguish discoverability in an engineered search from ordinary
   mutation of an evolved controller.
6. **Establishment and inheritance.** Follow controlled introductions
   under competition and naive descendants under common conditions.
   [Transmission during a mutation freeze](INHERITANCE.md) addresses only
   part of this question.

### Assess the strength of the evidence

Discovery identifies candidates and shortcuts. Characterization estimates
effects and locates mechanisms under specified interventions. Confirmation
requires a frozen claim, route-specific admissibility, effective controls,
adequate opportunity, an independently powered sample and fresh data.
Independent replication needs another disjoint sample and schedule.
One origin can contribute many individuals, repeats, treatments and
recorded decisions. None of those increases the independent origin count.
Keep all assigned origins, including extinct populations and technical gaps.
Use absolute ticks. An inherited mechanism and retention by an individual
are separate estimands.

The [power planner and assessor](EVIDENCE.md) implement the conservative
bounded fallback. Reviewers must check the input attestations and any
additional repeated-look error budget. The instrument does not approve
a study merely because its files agree. Samples used to design the
instrument are development evidence forever. The 28 names in the registry
provide places to put measurements. A name without its assay provides no
evidence.

## What to build next

| Direction | Question that could change the next engineering decision |
|---|---|
| D1 | Does varying a physiological deficit independently of cue reliability change the benefit of updating? |
| D2 | Can a physically admissible controller solve T1 and matched-return T2 with real exposure? Require both autonomous and controlled comparisons. |
| D3 | With equal costs and opportunities, can a controller use different cue histories under identical energy histories? Test input access and action margins separately before adding rows. |
| D4 | In a separately authorized ecology, measure offered, encountered, sampled and survived feedback. Pair a demonstrated mechanism and its precursor against sham introductions. |
| D5 | Can a naive descendant reacquire a useful distinction after turnover and a disturbance? |
| D6 | Does ordinary mutation produce useful new responses more often in late lineages than in matched ancestors? Freeze mutation budgets and independently sample lineages. |
| D8 | Validate the feed on an authorized living campaign. Investigate spatial, social and environmental traces outside this first controller-specific sample. |

T3 should require multiple independent associations. T4 should vary the
relevant context. T5 should include omitted, delayed and unpredictable
changes under held-out timing laws. T6 should withhold task structures.
Do not demand an instantaneous reversal from an additive controller
whose output order forbids it. Keep impossible probes as integrity checks.
Study first-encounter problem solving and collective mechanisms in parallel.

The [GPU track](GPU.md) needs sufficient individual evidence before native
cognitive comparisons. Preserve the separation of discovery, realistic use,
formal Qualification and scientific confirmation. No Qualification is
claimed here.
