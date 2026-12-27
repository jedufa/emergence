# Can a mutation make room for a longer useful delay?

The [earlier ceiling comparison](../ceiling/RESULTS.md) found little
use of readings older than six in alternating foraging. Under a supplied
[seven-tick cue](../seven/PLAN.md), a previous [replication](../relay/RESULTS.md)
found 1/64 surviving with blank additions and 5/64 with predecessor links.
Those rows started with one blank unit. The per-locus point rule also
offered wider chromosomes more mutation opportunities. We have seen both
sets. No results of this new comparison have been inspected.

## Four histories per origin

Take 48 new seeds 4140000019 + 27361 × i, i from 0 to 47. Keep every seed
and failure. No stopping on results or replacement draws. Repeat technical
failures only on the identical inputs. Keep the 256 prepared foragers,
initial energy 30, eligibility 60, visible clock, free storage, ordinary
native evolution, ordered growth units and motor gain 96 of the earlier
seven-tick task. **Start both additional strands empty.** Use 57,600
ticks at conditional spoilage risk 336/1024 followed by 14,400 at
768/1024. The extra circuit receives only the artificial site sign after
each tick, at the pre-action site. Only a negative sign seven ticks ago
at the same site permits spoilage. Movement can make that sign irrelevant.
No learner, branch selection, checkpoint restart or supplied response to
the sign. Every newborn's working memory is empty.

Use the same whole-strand inheritance and mutation addresses keyed by
birth tick, child ID and parental side in every arm. Before resizing,
draw at most one point edit per transmitted strand with probability
288/1024, the expected number of proposals under the old per-locus rule
at width three. Choose an address uniformly on that strand and move
by ±1, clipped to ±3. On an empty strand this proposal is lost. Count
proposals, applicable proposals and actual changes, including changes
subsequently deleted. The budget of proposals per transmission does
not increase with width. Width still affects the distribution across
addresses and different histories can have different numbers of births.

Attempt growth or shrinkage at 24/1024 each, mutually exclusive with
each other, independently of point edits. Reflect by staying at zero or
the cap. New positions are initially zero. Study only these variants.

| Arm | Cap | On accepted growth, after point editing |
| --- | ---: | --- |
| blank | 12 | Leave every new address zero. |
| link | 12 | Choose the highest indexed pre-existing unit on the transmitted strand with unequal motor coefficients. If any, add a +1 link from it to the new unit. |
| move | 12 | Same link. Also shift the chosen unit's entire seven-action coefficient vector to the new unit, clearing its old output. |
| six | 6 | Same as move but block growth at six. |

The operation is blind to the sign, age, action identity, payoffs and
history. It supplies a way to delay an existing output by a tick. The
other strand and later mutations can interfere with the delay. A
nonconstant motor row need not actually affect the winning action.
The link comparison controls for giving the growth event a connection.
The original [relay rule](../relay/PLAN.md) instead used the preceding
index unconditionally. These controls are new. No inference about
unassisted discovery follows from a linked or moved row.

## Scoring and criteria

Keep the whole population and all state intact through the switch.
For each cap-12 arm also run private challenge copies with the following
scoring changes only. Keep the last six signs and repeat the sixth for
older values. Alternatively, start from zero before those six. In three
other copies replace only age six, seven or eight by the same independently
keyed fair sign at the decision. It can match the factual sign. Working
state keeps its genuine inputs in every branch. Mutation continues.

In the last three mild windows of 2,400 ticks, pool signed responses
within a world over sampled eligible decisions (tick 7 modulo 19). This
is the fraction gathering only under a positive seventh sign minus the
fraction gathering only under a negative one, scoring missing cases zero.
Require that changing sign seven never changes a choice at cap six.
Report width, fraction of agents of structural depth at least seven,
silent widths and empty-source losses at 57,600. Missing fractions are
zero. Report survival through all 14,400 hard ticks, actual hard duration,
and the physical count of edits, links and transfers. Duration differences
are descriptive. Sensitivity alone cannot establish value.

Use exact two-sided paired sign tests excluding ties and a Bonferroni
factor ten. Require positive direction and adjusted p below 0.05.

1. Intact move survival versus blank, link and six (three tests).
2. Move versus blank at depth ≥7 fraction and signed response (two).
3. Intact move versus its six-repeated, six-zeroed and age-seven
   replacements on survival (three).
4. Move with age six replaced and age eight replaced, each versus
   age seven replaced on survival (two).

Require the first three tests together for a demonstrated survival
advantage over all alternative designs. Require tests 6–8 for dependence
on access beyond six and the last two for evidence of selective timing.
Even then the ages differ in eligibility and reach. Report every
comparison. Other comparisons are descriptive.

If any move trajectory survives, select the first by seed and replay
alone. Otherwise take index 0. Require all 28 intact windows matched.
For this selected case measure each lag from 1 to 12 on the pre-shock
population. Use the same agents with at least twelve signs, hold the
other eleven and the native decision context fixed and flip one sign.
Report all single-lag choice changes. This is a selected illustration,
not a new replicate or evidence of within-lifetime learning.
