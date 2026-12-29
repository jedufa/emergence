# Recovering four-row action rules from births

A final census misses a rule that appeared and disappeared between samples.
This CPU reader records every placement in the archived D2 slow-change,
four-row arm. It groups controllers by every action they could take from birth.
A new family begins on a direct parent edge into a different rule. The search
includes children displaced later in the same tick, before their first turn.

From the repository root, use Python 3.10+ and a C++17 compiler named `c++`
for replay. Formula and comparison commands need only Python.

```sh
python3 -BS -m examples.research.duet.eimf.retrospect.d2 discover
python3 -BS -m examples.research.duet.eimf.retrospect.d2 discover --rule tracker --condition birth
python3 -BS -m examples.research.duet.eimf.retrospect.d2 formula 810280583905968908
python3 -BS -m examples.research.duet.eimf.retrospect.d2 compare 801273384651227916 810280583905968908
python3 -BS -m examples.research.duet.eimf.retrospect.d2 compare 810280583905968908 tracker:1
python3 -BS -m unittest examples.research.duet.eimf.retrospect.d2.test_d2
```

With no rule filter, discovery counts each distinct action graph. Inspect
a ranked row with `formula REPRESENTATIVE`, then use `discover --rule REPRESENTATIVE`
to find all entries into that graph across different words. Use `--limit` to
control how many rule rows and example births appear. It leaves totals intact.
Rules rank by gains, then individuals, then canonical bytes. Examples follow
birth proposal order. A bare `tracker` or `taster` pools the named rule's
starting guesses into one family. A suffix such as `tracker:1` selects one.
Use `--domain block` to reproduce the original broad taster criterion.

For the complete panels see the [census and checkpoint guide](CENSUS.md),
[expression analysis](EXPRESSION.md), [three-state lost rule](LOST_RULE.md)
and [placement experiments](../timing/README.md).

## Formula and interpretation

A 60-bit word stores four rows. For state s, offered sign c (−1 for A,
0 for blank, +1 for B), and word g, the action index is j = 3s + 1 + c.
Gather if bit j of g is one. On a surviving update, read the two-bit state
beginning at bit 12 + 4j + 2p, where p is one only for a profitable meal.
A refusal reveals no outcome. Every newborn starts in row zero.

Uppercase means the food would pay. Lowercase means it would hurt. A dot
denotes one blank. Both languages start on food and forbid consecutive
blanks. In `free` each signed offer may independently pay or hurt. In
`block` the paying sign stays fixed until a blank. Both languages ignore
death and finite lifetimes. Free agreement is the stronger requirement.

The returned formula is a recurrence. From state zero, each allowed symbol
maps to a pair [gather, next state]. The graph includes the food grammar,
so its size differs from the number of brain rows. Partition refinement
merges states with equal outputs and equivalent successors. Breadth-first
ordering in `AabB.` order fixes their labels. Discovery compares the actual
graphs and uses a domain-specific digest only for a portable identifier.
A separate product search returns a shortest distinguishing word, a closed
relation of matching states, or UNKNOWN at the specified budget.

A tracker remembers a preferred sign and whether it expects reversal.
Eating harmful food toggles both beliefs. A blank toggles the preferred sign
only when reversal is expected. A taster tries either sign after a blank and
keeps the successful sign or switches after a loss. These are behavioral
descriptions. Two controllers can implement the same rule differently.

## Worked case and limits

In pool 7000984, 210,006 births yielded 48,848 accepted edits. Including
founders, 39,585 different words reduced to 9,469 free-domain action rules.
Of 27,087 changes of action rule, 197 children were displaced on their birth
tick. In 15,188 cases the child made a different choice from a cold copy
of its parent on the child's own offers. That comparison stops at the first
difference. It cannot identify what the subsequent world would have done.

The tracker appeared on 62 parent edges. None of the 62 uninterrupted
families remained at tick 65,536. Two still had kin. The first child, serial
151943, differed at bit 53 and lost slot 12 at tick 50,427 without acting.
The shortest possible separating sequence is `b.b.A.A`. On the second
blank the parent goes from row 3 to 1 and the child stays in row 3.
Only on the last A would the child gather and the parent refuse. This
sequence is a diagnostic possibility. The actual newborn had zero turns.
The pool was chosen after inspection. Birth counts within it are dependent.

- `retained` requires an unbroken family of rule carriers at cutoff. Any
  qualifying inherited word counts. `kin_only` allows nonmatching descendants
  or a later regain after interruption. `gone` means no kin. `lost` combines
  the latter two. Kin and family totals include the focal individual if alive.
- `birth` selects same-tick removals and overlaps the fate categories.
  Founder counts are separate. A null end marks right censoring.
- `first_read` marks the first consultation of the altered field. A lethal
  turn has no transition lookup. `first_difference` marks the first actual
  choice difference from the parent-copy comparison. Either can remain null.

## Census evidence for all 1,536 pools

Use `discover --pool ID` with any discovery pool (6000000–6000511) or
confirmation pool (7000000–7001023). A single call replays one independent
origin. The reader checks the [simulator](fixtures/sim.cpp), observer and
[per-pool digest index](fixtures/census.sha256). It requires all three census
records at cuts 4,096, 16,384 and 65,536, including for pools that went
extinct early. Pool 7000984 also retains the [exact rows](fixtures/7000984.txt).
Every pool has an index entry. This establishes reference coverage. Each
reconstruction still needs its own successful parity check.

To compare raw bytes for another pool, supply `--shifts ROOT` pointing to
the original shifts directory. The reader verifies its simulator and
the digest of all three selected records before comparing the replay
byte for byte. It never falls back to the index if requested raw data is
missing. `raw_rows_checked` distinguishes a direct comparison from a
digest-only comparison. Missing, unsupported or inconsistent evidence yields
UNKNOWN. The census includes counts and complete genome histograms. Even
perfect agreement cannot independently certify each reconstructed birth.

For a batch, import `compiled`, `pins` and `replay` from the local
[replay module](replay.py). Use `with compiled() as binary:` around the
loop and call `replay(pool, binary=binary)` for each selected ID from
`pins()`. Consume each genealogy before the next pool. This shares one
temporary executable across separate processes with independent histories.

### Index provenance

The archive revision is `34562a0f7726755dfb9095ac793bf986a984073c`.
Under `examples/research/duet/autopilot/lifetime/d2/colonies/shifts`,
concatenate each panel's ledger files in sorted filename order with
original line endings. Both digests matched their panel's `results.json`.

- `ledger/` contains 64 files with SHA-256
  `1d60ff413c4ea25a471da1703c1fcfbb6eb596b8a1d04561f9b19efbe453d7cc`.
- `confirmation/ledger/` contains 128 files with SHA-256
  `39079feac67eee02fd079a0c40f29afe0b93869a23fbd469399e41ade4a337e3`.

For each pool in ascending order, take its ledger file named for the pool
rounded down to a multiple of eight. Keep only the three lines beginning
with the pool ID followed by ` 1 1 ` in original order, including line
endings. The fields select slow change and duplicated four-row founders.
Hash the joined bytes with SHA-256. Write each lowercase digest followed by
two spaces, `POOL.txt` and a line feed. The 1,536-line index covers 4,608
records. Its SHA-256 is
`b6eb5c0227183d95075ae71797cbe41ced401ee91b07fb11a20198b55e01cbcf`.
