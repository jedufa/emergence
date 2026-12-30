# How much of a new eight-row rule did the original carrier use?

[Design](OPPORTUNITIES_PLAN.md) · [Original study](README.md) ·
[Turn replay](opportunity.py) · [Shortest possible distinction](witness.py)

The complete paired scan matched all **4,608** historical census rows,
**1,723** archived gains and **485** terminal carriers. It covers 418,878,544
births across both eight-row arms of 512 paired origins. Just **11 origins**
produced the 1,723 entries. The concentration is an important limitation.

## What reached an action?

We independently recomputed 191,692 decisions, checking the recorded row,
energy, action, gain or cost, timing, births and reason for removal. A copy
carrying the immediate parent's table starts as a newborn in the same body.
While actions agree it receives identical feedback. At the first disagreement
we record both immediate costs and stop following the copy. The actual
history continues to be checked.

- In 578 lives a row index diverged after identical actions and before any
  different choice. A changed row number alone does not establish a
  functional difference.
- In **376** lives from 10 origins a choice differed. Of those, 356 first
  diverged internally. In 262 the edited action immediately gained more
  energy or lost less. In 114 it did worse. These are unclamped energy
  changes at one turn. One change avoided immediate energy death.
- Five entrants were displaced at birth. In 1,337 lives there was no
  differing choice through displacement, in three none through energy
  death and in two none through the final observation.
- Fourteen continuous families survived to cutoff. Only three of their
  original entrants made a different observed choice. A relative may use
  a distinction that the original carrier never had occasion to use.

## Could any valid experience reveal it?

The broad classifier accepts hypothetical sign and payoff strings. The
world allows a paying sign to change at a break of one to five blanks.
In the unreliable arm a one-turn shock may reverse the first signed
payment after that break. There is no shock at birth.

We minimized time to the first different action twice. One search tracks
shared energy, division costs and both controller rows from birth. It
allows either initial sign and all legal future regime changes, with no
eviction. A second search drops mortality, represents gaps differently,
and must agree on the minimum or the absence of a witness. Zero in the
payoff position of a witness means a blank. It never gives a positive meal.
These are searches over allowed input sequences, with no estimate of their
frequency under historical seeds.

Of the gains, **20** could never change a choice in this offer process,
**86** had fewer turns than required, including the five erased at birth,
and **1,617** had enough turns by length. Only 376 of the latter encountered
a distinguishing sequence. All 20 impossible cases came from the unreliable
arm of origin 9300204. For example, serial 292560 can be distinguished
by a hypothetical harmful B followed immediately by a harmful A, then
a blank and a paying A. The first two would require the paying sign to
flip without a break. Exhausting the state pairs rules out every legal
replacement for this example. The mutation can still matter to descendants
that acquire further changes.

## Origin dependence

In the discovery panel, clean feedback produced 881 gains in five origins,
143 different choices and six retained families. Unreliable feedback
produced ten gains in one other origin, eight different choices and no
retained family. In the repeat panel, clean feedback produced no gains.
Unreliable feedback produced 832 gains in five origins, 225 different
choices and eight retained families. Pooling individual gains as if they
were independent would conceal how different the panels are. These data
cannot establish that unreliable food favored the rule.

## Reproduce

Run `python3 -BS -m examples.research.duet.eimf retrospect opportunities --jobs 2 --events`.
Add `--pool 9300204` for the worked case. The full reader validates both
sorted historical CSV inventories using the hashes in [opportunity.py](opportunity.py).
Their rows are regenerated from the original driver and observer. Original
CSV files are unnecessary. A single-pool replay verifies its nine census
records and includes no full-archive claim. The seven previously examined
entrants also matched on their first row and first action divergence times.
