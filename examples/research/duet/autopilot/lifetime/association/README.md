# Swapping the two outcomes changed a few choices

**No archived controller answered all eight questions correctly at either
gap.** The best score was 4/8 for repeated levels and 5/8 for ordered cues.
Twelve individuals from seven origins scored 5/8 on ordered cues at least
once. Two individuals from distinct origins did it at both gaps. Both
[planned predictions](PLAN.md) held. Swapping the consequences changed
a winner for each cue set, and neither set produced a strict two-gap response.

This [Roadmap D2](../../../../../../ROADMAP.md#start-here) check reused the
[archived roster](../rosters/README.md) at tick 57,596. Of 512 assignments,
384 were lost before sampling. The original level group contributed 70
populated origins, 186 losses and 18,620 eligible controllers. The original
order group contributed 58 populated origins, 198 losses and 15,595 eligible
controllers. No populated origin lacked an eligible controller. We tested
**both** cue sets on **all 34,215** individuals. The lost origins have
unknown ability.

## What changed when the high outcome moved?

Each individual received both cues, in either order. The first outcome
was high or low independently of that order. After six or seven neutral
readings we queried each cue on its own copy. Gather was correct for
the high cue and rest for the low cue. A strict response required eight
correct answers with unique winners at one gap. The primary claim required
the same individual to do this at both gaps.

For each cue order and question, compare high-low with low-high.
A **change** means a different winning action. A **correct pair** requires
both answers to be right. The arrows show the direction of correct
changes as the first outcome moves from high to low. Counts are individuals
with at least one such comparison, with distinct origins in parentheses.

| Cues | Gap | Change | Correct pair | Gather → rest | Rest → gather |
| --- | ---: | ---: | ---: | ---: | ---: |
| Level | 6 | 6 (5) | 5 (4) | 4 (3) | 1 (1) |
| Level | 7 | 9 (8) | 8 (7) | 1 (1) | 7 (6) |
| Order | 6 | 31 (13) | 11 (8) | 11 (8) | 0 (0) |
| Order | 7 | 26 (12) | 11 (9) | 1 (1) | 10 (8) |

Across either gap, 9 individuals in 8 origins changed a winner for level
cues and 35 in 16 origins did so for ordered cues. All changed comparisons
had unique winners on both sides. **No individual changed correctly in
both directions within a gap** for either cue set. For ordered cues, each gap had
11 correct pairs spread across 11 individuals. Five individuals made a
correct switch at both gaps. Even the 5/8 scorers got only one of the four
paired comparisons fully right at a time.

## Scores out of eight

Cells show individuals. Scores 6, 7 and 8 all had zero counts. The last
column counts individuals with a unique maximum on all eight questions,
regardless of correctness. Ties use the lowest action index.

| Cues | Gap | 0 | 1 | 2 | 3 | 4 | 5 | All unique |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Level | 6 | 862 | 0 | 13 | 0 | 33,340 | 0 | 34,011 |
| Level | 7 | 830 | 0 | 17 | 0 | 33,368 | 0 | 34,003 |
| Order | 6 | 810 | 1 | 126 | 14 | 33,257 | 7 | 34,003 |
| Order | 7 | 799 | 0 | 124 | 13 | 33,272 | 7 | 34,001 |

All five correct answers of each 5/8 case were unique wins. The
[aggregate receipt](results.json) also gives the histogram counting only
unique correct answers, question and comparison totals, and the numbers
of individuals and origins meeting each condition. The two-gap rows
combine outcomes within an individual before counting origins.

## Controls and scope

The [software control](protocol.py) that stored outcomes by cue scored
8/8 throughout. Enumerating all seven-action rules for fixed cue preference,
cue order alone, outcome order alone and a query-independent response gave
a maximum of four for each. The same ceiling held when either order alone
was combined with the query. A score of five exceeds these particular
controls. It does not establish that the controller learned an association.

We kept the factual starting state, both strands, gain 96, fixed ordinary
scores and all seven actions. Every sham copy reproduced the unaltered
answer. Clearing private state immediately before each question eliminated
all changes and capped scores at four. Both reset gaps agreed exactly
and are reported once per cue set. The [dense reader](../reversal/native.py)
and [packet reader](../reversal_review/observer.py) agreed on post-gap states
and on final states, all scores and winners for 1,094,880 ordinary and
1,094,880 reset queries. These are two Python implementations.

The outcomes were imposed irrespective of action. The detached assay
cannot show that a living individual encounters these inputs, assigns
meaning to a natural cue or benefits from the response. Individuals share
origins. The cue sets and gaps reuse the same snapshots and supply no
independent replication. The software control establishes that the
questions can be answered by an observer with indexed memory. Whether
the archived architecture can express a complete answer remains open.

## Reproduce

From repository root, run the small tests and then the full read-only
replay with Python 3.10 or later.

```sh
python3 -BS -m unittest examples.research.duet.autopilot.lifetime.association.test_association
python3 -BS -m examples.research.duet.autopilot.lifetime.association.run
```

The [replay](run.py) checks assignment and census identity, snapshot page
hashes, archived frame references, roster order, private state, bounds
and factual actions. It compares the regenerated aggregate with the stored
bytes. To write a separate receipt, append `--record FILE` with a fresh
path. Only aggregates and digests leave the replay.
