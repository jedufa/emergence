# A duplicate can keep every score and still be one edit from a new distinction

**Move part of each output weight from the original unit to its
duplicate.** At creation the two read exactly the same inputs.
Together they produce exactly the same score on all seven actions.
One later change can make one unit respond to a different history
without taking the original unit out of service.

This is a candidate growth operation tested on archived Emergence
controllers. It is not enabled in the population simulator.

## A concrete example

One [archived controller](share_1_16_31.json) from origin 3950087342
at 57,600 had two units. They held −A and B, where A is today's balance
and B the previous one. The first unit contributed weights +2 and −2
to two actions and zero to the other five. Give it a twin. Each now
has +1 and −1 instead. No action score has moved.

Now add **one incoming connection** from the second unit to the twin.
It receives the second unit's value one tick later. It now computes
C−A, where C is the third reading. The original still holds −A.
Take two histories, newest first, beginning (1,1,1) and (1,1,16).
The two old signs are (−,+) on both. The new sign is zero on the
first and positive on the second. The score difference between the
two affected actions now separates the histories. The native policy
and the competing actions still determine what an agent actually does.

## Why the transfer is exact

For each motor, write the old sum as s = x + y. Let t be s/2 rounded
toward zero. Replace x on the growing strand by x−t and place t on
the new row. The partner keeps y. The value x−t lies between x and
−y, so it remains in the allowed range. For identical signs the
combined contribution is exactly s times that sign, before the
common gain. The new unit is terminal. It copies the sensory and
incoming signed coefficients, and starts empty just like the original
in a newborn. Equality follows at every step including clipping.
We checked all 49 allele pairs across 2,047 possible hidden values.

This guarantee concerns memory scores at fixed history. A wider agent
can still incur additional costs. Later pairing can change a template
without changing the stored twin. The test assumes the partner has
no row at the new location. It measures no parental choice or
population survival.

## What one edit could expose

The [design](SHARE_PLAN.md) fixes a new row and chooses one signed
unit step uniformly across its active input positions and seven motor
positions. Zero weights are eligible too. A hit requires two histories
with identical old memory signs but a different **contrast between
actions** after the edit. The percentages below weight each of 209
origins equally, over all 82,645 eligible individuals.

| Balance grid | Blank | Silent twin | Random signs, no transfer | Shared weights | Shared, newest two fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,16,31 | 0% | 0% | 0.614% | 1.972% | 1.399% |
| 20,21,22 | 0% | 0% | 0.326% | 1.200% | 0.665% |
| 100,500,900 | 0% | 0% | 0.615% | 1.974% | 1.400% |

A silent exact copy cannot pass in one step. Editing inputs alone
leaves it silent. Editing outputs alone gives another vote to an
existing sign. A random sign assignment can already differ before
its output is switched on. It can therefore pass with a motor edit.
Shared weights give another route, an input edit on a row with an
existing motor contrast. This comparison gives the transfer additional
writes at growth. It matches one growth event and one later edit.

On the first grid sharing beat random signs in 200 of 209 origins
and lost in nine. Every origin had some hits. Requiring an original
motor contrast to remain reduced the mean from 1.97232% to 1.97192%.
The transfer itself sometimes removed the original's action contrast
through rounding, at an average rate of 0.00310% of templates. It
gave the new unit a contrast on 36.43% of templates. Most copies
still could not help with just one later edit.

In the 10 later survivors, 3,507 eligible controllers gave **18.20%**
with sharing versus 5.48% with random signs on the first grid.
These are selected descendants. The comparison cannot show that
weight sharing caused survival. Those agents evolved before this
proposal existed. The assay uses finite inputs and controlled edits,
not the probability that a random birth will produce a beneficial change.

## Evidence

| Grid | Results | Per origin | Direct checks and examples |
| --- | --- | --- | --- |
| 1,16,31 | [Means](share_1_16_31_summary.csv) | [Rates](share_1_16_31.csv) | [Examples](share_1_16_31.json) |
| 20,21,22 | [Means](share_20_21_22_summary.csv) | [Rates](share_20_21_22.csv) | [Examples](share_20_21_22.json) |
| 100,500,900 | [Means](share_100_500_900_summary.csv) | [Rates](share_100_500_900.csv) | [Examples](share_100_500_900.json) |

Run `node examples/research/duet/experience/duplication/access/share.mjs`.
The [implementation](share.mjs) verifies input hashes and outputs.
It uses bounded integer arithmetic and checks 35,400 directly stepped
histories per grid against the optimized recurrence. Saturation counts
are internal calculation counts including cached work. They are not
estimates of real agents' saturation. The JavaScript computations
ran on public Git data. The filesystem replay later passed under Node.js 24.24.0.
