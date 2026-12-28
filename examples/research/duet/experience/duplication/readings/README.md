# Can the circuit discover a comparison from two balances?

**Twelve populations survived with a start and end balance. Three
survived with two copies of the end balance.** That contrast fell
short of the six-test threshold. In every one of the twelve surviving
populations, replacing the start balance by the end balance for scoring
caused extinction. The [subset replays](routes/README.md) separate
the routes each population used.

The same 192 keys also supplied the [outcome comparison](../outcomes/README.md).
This is a matched extension. We used the physical copy rule from empty
memory with the same six-row limit, fees and two-phase food. The input
was unpriced. Both receptor coefficients could evolve in both arms.
The [protocol](PROTOCOL.md) distinguishes development from challenge
interventions.

## Same information, different available calculations

Call starting energy S and ending energy E. Each agent receives the
two measurements together only after completing its own turn. Except
on the first turn, S equals its previous E. For a newborn the initial
balance belongs to the new agent. No parental history is transferred.

Knowing E and S determines E and the net change Δ = E − S, and vice
versa. A row is limited to signed coefficients −1, 0 and +1. It can
compute uE + vS, or equivalently (u + v)E − vΔ. This exposes different
one-step operations under each encoding. For example, an opposing pair
can contribute Δ to a row, but requires two active coefficients.
With a supplied Δ, a single nonzero coefficient can do that. Conversely
a row receiving the same signs on E and S can form 2E − Δ, beyond
one row's direct coefficients on E and Δ. Neither input representation
supplies a response. These identities apply to sensory contributions
before incoming hidden terms, clipping and motor votes.

## Matched outcomes

| Inputs available in development | Alive at 2,400 | At 57,600 | At 72,000 |
| --- | ---: | ---: | ---: |
| E | 50 | 40 | 1 |
| E and E | 50 | 43 | 3 |
| E and S | 50 | 44 | 12 |
| E and Δ | 51 | 41 | 28 |

The paired input gained 12 and lost three against the duplicate
(adjusted p = 0.211), gained 12 and lost one against energy alone
(p = 0.0205) and gained five and lost 21 against the supplied change
(p = 0.0150). The latter two contrasts pass the planned six-test
adjustment. Neither passes a wider [32-test sensitivity check](../paired.csv).
The evidence for a particular encoding is sensitive to the test family.

## What changed when private scoring was interrupted?

All 44 entrants in the paired arm retained their own real updates
and continued reproducing with mutation off. The substitutions replayed
the agent's history for scoring only, according to the active signs of
each individual including descendants. The starting and ending
balances of the agent were never edited.

| Where S was replaced with E for scoring | Surviving populations | Intact wins / losses | Adjusted p |
| --- | ---: | ---: | ---: |
| Nowhere | 12 | — | — |
| Everywhere | 0 | 12 / 0 | 0.00293 |
| Opposite nonzero signs only | 6 | 6 / 0 | 0.188 |
| All other rows | 5 | 7 / 0 | 0.0938 |

Replacing all start observations changed 364,629 of 8,536,312
sampled late developmental choices. Replacing only opposing inputs
changed 250,683. The interventions overlap and the observations share
ancestry. Neither count is a count of independent founders. Duplicate
input branches matched on all counts and both endpoint digests.

## Reproduction

The [384 assignments](data/panel.csv) account for **6,062,824**
development and challenge ticks, excluding repeats. Both builds
reproduced the historical controls and two energy-only anchors.
Ten selected histories repeated under the alternate build. The
disposable driver also compared all four masks against a direct
evaluation from both physical strands on sampled decisions.
See the [summary](data/summary.csv) and [tests](data/tests.csv).

Run from this directory. The first command checks the retained data.

```bash
python3 -BS analyze.py
python3 -BS run.py /tmp/duet-pairs --jobs 4
python3 -BS run.py /tmp/duet-pairs --jobs 4 --mode alt
python3 -BS analyze.py --data /tmp/duet-pairs --record
cmp data/panel.csv /tmp/duet-pairs/panel.csv
```
