# A rule that kept coming back and disappeared every time

[Full historical scan](CENSUS.md) · [Executable checks](lost_rule.py) ·
[Tests](test_lost_rule.py)

## What it did

Start by preferring B. Gather only the preferred food. A harmful meal
switches the preference. A pause while preferring B switches it to A.
A pause while preferring A does something unusual. **Pass up the next
offer, then prefer the opposite of whichever sign was just passed up.**
Whether that offer would have paid is hidden from the controller.

We selected this rule *after* examining both panels. Among the 640,261
graphs missing from all founders and final censuses that changed a new
carrier's choice relative to its parent copy in at least two origins,
this graph ranked first by the number of such origins. It appeared in
381 pools and changed a gaining child's choice in 355. Across 2,845 gains,
2,141 children made a different choice on their actual offers. The graph
had 7,643 carriers including descendants. Related births are dependent.

Two gain families still had kin at the end, but no carrier of this rule
remained. This does not tell us whether the behavior was useful. The
rule's tendency to reappear could reflect how readily edits produce it.

## A minimal formula

Let the controller state be B, A or S, where S means skip once. Start in B.
The offer is a sign A or B, or a pause. A gather succeeds or hurts.
The action is one exactly when the state equals the offered sign. The
state update, conditional on survival, is

- On a pause, B becomes A and A becomes S.
- In S, the next offer must be a sign. Skip it and set the state to the
  opposite sign.
- On a harmful gather, switch A and B.
- In all other cases, keep the current state.

These three rows suffice. The legal D2 word `17597086105612` realizes them
in order B, A, S. Its fourth row is unreachable. The product search compares
it with historical word `361714333728719372` over **all** permitted offer
histories. Both free and block searches close with no differing action.

Two rows cannot suffice. From birth, after `A.`, and after `b.`, both
signs are possible next. These prefixes produce immediate gather responses
on (A, B) of (0, 1), (1, 0), and (0, 0) respectively. No two of those
responses can share one deterministic row. This establishes the minimum
for this controller interface. The five free and seven block graph labels
also encode **which offers are legal next**. They are not additional rows.

## A specific failure and its reverse

The first example by pool ID was child 3352 of parent 3178, born in
pool 6000012 at tick 1,349. Its bit-29 edit changed the transition
on a pause while preferring A. In the parent that pause switched the
preference to B. In the child it led to S. The parent's word
`361714333191848460` exactly matches the two-row rule `4363190284`, which
switches on every pause or harmful meal.

Consider the diagnostic sequence `b.B`. The two rules eat harmful B, switch
to A, then encounter a pause. The parent would gather the paying B that
follows. The child would skip it, losing seven units relative to the parent
on that decision. On `b.b` the same refusal avoids a harmful meal, gaining
nine relative units instead. The last offer distinguishes the rules as
early as possible. On `b.A` the child also misses a paying meal that
`tracker:3` would take. These are possible inputs, separate from the
natural history of serial 3352. The check finds a difference from every
tested starting guess of both tracker and taster in both grammars.

## How close was it to the two-row rule?

The first gains in 381 pools used 380 different words. For each, the
reader tries all legal single-bit edits and checks equality to the
two-row switch rule by product search. For words with no one-edit route
it seeks a legal two-step witness. Each final candidate is checked again
by product search and graph minimization for both food grammars.

Of the 381 words counted by origin, 323 admit a one-edit route. The other
58 require two edits. Only 245 realize the simpler behavior by changing
bit 29 specifically. These are **minimum edit distances to a behavior**.
Equivalent candidates can implement it in more than two physical rows.
The paths need not have occurred or survived in the original histories.

## Reproduce

From the checkout root, the proof requires only Python. It does not launch
new simulations.

```sh
python3 -BS -m examples.research.duet.eimf retrospect lost
python3 -BS -m unittest examples.research.duet.eimf.retrospect.d2.test_lost_rule
```

For the historical index and edit paths, first create the [complete
checkpoints](CENSUS.md#reproduce). The index reader checks the full graph
in every origin, verifies each first word by product search and checks
the digest of all selected rows in ascending pool order. The returned
`changed` count concerns all gains in a pool.

```python
from examples.research.duet.eimf.retrospect.d2 import lost_rule
first = lost_rule.index("/path/to/checkpoints")
paths = lost_rule.accessibility([row["word"] for row in first], details=True)
```
