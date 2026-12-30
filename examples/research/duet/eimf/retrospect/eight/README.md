# Recovering eight-row rules after unreliable meals

Run one paired origin from the repository root with Python 3.10+ and a C++17
compiler named `c++`. Compilation is temporary. The original population warms
up with four rows. Both eight-row copies inherit its living state. One copy
gets normal feedback and in the other, the first signed offer after a break
has a one-in-eight chance of an inverted payoff.

```sh
python3 -BS -m examples.research.duet.eimf retrospect eight --pool 9300249
python3 -BS -m examples.research.duet.eimf retrospect eight --pool 9200160
python3 -BS -m unittest examples.research.duet.eimf.retrospect.eight.test_eight
```

The Python API `eight.build(pool, include_gains=True)` includes all gain
records in each arm. A gain is an entry into a rule family through a
parent-to-child edit. A different initial guess within that family preserves
continuity. A return after an interruption starts a new family. Loss of
continuous membership permits surviving kin with other rules. A zero-turn
loss means the child was displaced in its birth tick. An entrant with end
zero is still under observation at tick 262,144.

The 68 reference machines pair 17 masks with four initial beliefs. A mask
indicates when a first meal after a pause can be ignored in updating the
prediction. Mask 8 protects the switching B prediction. Mask 24 also keeps
a pause pending across a particular refusal. The classifier checks every
signed start and arbitrary subsequent offers and blanks. This language
exceeds the range of the physical generator. Exact agreement describes what
the table can express. The count of exposed entrants asks a separate question.
Did the original carrier personally lose on B immediately after a pause when
either result would have left it ready to gather another B?

The [completed panel](OPPORTUNITIES.md) replays every paired origin
and compares each first entrant to a newborn copy of its immediate parent.
Run the separate `retrospect opportunities` command for this expansion.

## Two selected historical checks

- In 9300249 the unreliable arm had 164 gains. Five uninterrupted families
  still held 89 cells. The clean arm had no matching gains. In the unreliable
  arm, serial 498768 changed bit 74 from mask 24 to 8, lived 36 turns and had
  no children. Later serial 531888 changed the same site from 8 to 24.
  Five continuous carriers remained in that second family, including the
  terminal draw. These are separate events with different genetic backgrounds.
- In 9200160 the clean arm had 353 gains. All 132 mask 8 and 74 mask 24
  entries lost continuous representation. One mask 8 carrier, serial 186573,
  was displaced at birth on tick 85,721. Two mask 0 families held 82 cells
  at cutoff. The unreliable arm had no matching gains.

The two origins were selected retrospectively. Neither gains nor carriers are
independent trials. These comparisons cannot establish which exposure favored
a rule. The observer never modifies the world or draws a random number.

## Provenance and checks

The archive revision is `34562a0f7726755dfb9095ac793bf986a984073c`. Within
`examples/research/duet/autopilot/lifetime/d2/colonies/shifts/exceptions`,
`generate.py` supplied [the original driver](fixtures/original0.cpp).
The replication driver prepends `#define SPLIT` and uses `-DEARLY`.
`resistance/classify.py` supplied [the rule definitions](fixtures/rules.json).
The historical retrospective [observer](scan.hpp) is preserved unchanged.
[The replay code](native.py) verifies the source digests, adds the observer to
a temporary copy and compares three warm-up and six branch records against
[one digest per pool](fixtures/census.sha256). The index covers 9200000–9200255
and 9300000–9300255. Each digest covers nine consecutive complete lines in
the original ledger, in order with line endings. The source ledger chunks
were grouped by 64 pools in `ledger` and `repeat/ledger`, respectively.

All 4,608 archived lines, replication panel first then discovery panel,
have combined SHA-256
`2804c486936f4155d918f400e15691d9f5b2718bf748fb7a464b0830083ece42`.
This is an inventory check. Each command replays only the requested pool.
The [selected case](fixtures/9300249.txt) also requires literal byte equality.
A Python product search rechecks gain words, parent words, complete terminal
histograms and the sampled word. It cannot certify every rejected birth.
A missing compiler, digest failure or parity failure gives UNKNOWN.
