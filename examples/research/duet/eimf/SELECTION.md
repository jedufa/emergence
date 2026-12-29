# Route C on the constructed grid

Run `python3 -BS -m examples.research.duet.eimf selection` at the repository
root. [The calculation](selection.py) uses the same 343 genotypes, artificial
input histories, six scored choices and landscape checksum as
[the accessibility calculation](accessibility.py). It asks how a single
sequence of proposed edits reaches its **first** 6/6 readout.

## What makes a neutral edit necessary?

Start with sense, self-link and motor all zero. The initial score is 5/6.
All six available one-step proposals preserve that score. Every successful
genotype has all three loci nonzero, so a path that never loses points
must accept neutral edits at two different loci before the final gain.
Any two can come first. The calculator enumerates all 216 three-draw
sequences and checks each successful path scores 5 → 5 → 5 → 6.
The shortest solutions are (1, −1, 1) and (−1, −1, −1) in that order of
loci. Both work in all six editing orders. Thus 12/216 sequences succeed
by the third attempt when ties are accepted or all moves are accepted.
Neutrality here concerns the number of correct choices. An edit can change
an internal value or an individual choice while leaving that count unchanged.

## What the probabilities mean

Each attempt samples one of the six combinations of locus and direction
uniformly and independently. The [archived point operator](../autopilot/lifetime/access/oracle.py)
applies the signed unit step to site 0, 9 or 7 on the first strand,
clamped to [−3, 3]. Clamping and rejection both consume an attempt.
All other coefficients stay fixed. A score of 6 stops the search.

| Rule | Accept candidate when | Consequence from zero |
|---|---|---|
| `strict` | Score increases | All proposals are rejected forever |
| `ties` | Score stays equal or increases | The walk can explore tied states |
| `unselected` | Always | A path may also lose score |

For budget k, `sequences` counts all 6ᵏ possible draw sequences.
`first_hit_sequences` counts those solving exactly on attempt k.
`solved_sequences` counts all solving by k, with unused suffixes included
after an earlier success. Exact integer counts are decimal strings.
The displayed probability divides the cumulative count by 6ᵏ. The reducer
checks that cumulative and unfinished counts sum to 6ᵏ at every reported
budget. These are exhaustive counts with no sampling error.

All transitions among reachable unfinished states are reversible on this
grid, which the reducer checks. If any solution is reachable, the probability
of reaching **some** solution tends to one as the attempt budget increases.
The first successful genotype can vary. With Q counting moves among unfinished states,
the mean remaining attempts t solve `(6I − Q)t = 6` in each row. The solver
uses rational arithmetic and substitutes the answer into every equation.
`expected_exact` gives the resulting value at zero. A null mean means
success is unreachable.

This diagnostic fixes the proposal law and makes six-choice accuracy the
sole selection criterion in an isolated calculation. It measures neither
native mutation probabilities nor establishment, inheritance or ecological
fitness. Nothing feeds back to a live population.
