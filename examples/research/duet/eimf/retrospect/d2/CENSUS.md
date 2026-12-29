# Which four-row rules did the final census miss?

[The four-row reader](README.md) · [Native scan](census.hpp) ·
[Checkpointing](census.py) · [Reduction](reduction.py) · [Audit](census_audit.py)

The scan covers **all 1,536 D2 slow-change origins with duplicated founders**.
It includes 512 discovery assignments and 1,024 confirmation assignments,
including early extinctions. The original controller has four rows, with
initial transitions into only two of them. The archive's separate
unrestricted-founder experiment is outside this scope.

## Results

The replays cover 293,164,772 births and 68,396,061 accepted edits. Of
37,334,496 parent edges that changed the action rule, 245,945 entrants
were displaced on their birth tick. Another 21,354,634 entrants made at
least one choice differing from the parent-copy comparison. Only 82,874
gains had an uninterrupted family at cutoff. A retained child can also
have acted differently. Gains within a population are dependent.

The same graph can arise in many origins. Counting it once per origin where
it was absent from the founders gives 11,216,244 pairs. In 71,197 pairs
the first entrant was displaced before its first turn. **In 310 of those
pairs the very same rule appeared again and was present at cutoff**,
111 in discovery and 199 in confirmation. This count cannot tell us
whether the original child would have left a surviving family.

Pooling graphs across all origins gives **6,246,980 distinct rules**.
Only 35,747 appear at any final census. Of the 1,128,124 rules gained in
multiple origins, 1,101,567 are absent at every final census. A stricter
group of 400,971 rules had no matching founders, changed at least one
gaining child's choice relative to its parental copy in **each** panel,
and were absent at all endpoints. This compares choices, without assuming
that the changes were useful. The [leading recurrent loss](LOST_RULE.md)
illustrates the distinction.

The tracker appeared at some point in 436 origins, remained or returned
by cutoff in 361 and appeared in 116 final random draws. Discovery supplied
147, 125 and 35 respectively. Confirmation supplied 289, 236 and 81.
Seven origins lost their first tracker immediately. Six of these later
had a carrier of that exact graph at cutoff. The original panel names
describe the archived experiments. Both panels were inspected for this
retrospective question.

## One rule appeared, was displaced, and came back

This example was selected **after** examining the histories. In 6000154,
the first tracker, serial 80529, took slot 99 at tick 25,817. The very next
placement, serial 80530, overwrote that slot on the same tick. The child
never acted. Its exact action rule later arose through other edits.

The inherited rule can be expressed with two bits. Start by preferring B
and expecting a switch after each pause. Gather only the preferred sign.
After a harmful meal, flip both the preference and the switch expectation.
On a pause, flip the preference only when expecting a switch. There is no
food to gather on a pause. Otherwise keep both bits. This is `tracker:3`
in [the comparison reader](machine.py). Its first appearance changed bit 56.
The first later entry that left an uninterrupted family at cutoff changed
bit 48 in a different parental word.

That later child, serial 135407, was born at tick 40,437. Its first four
actual offers were `b.aB`. Compare it with its parent's word started in
row zero, on the same offers. Both first gathered harmful B, waited through
a pause, then gathered harmful A. At the third offer both read the low
transition field beginning at bit 48, since the current row was 3 and the
cue was A. The child went to row 0 and the parent copy to row 1. Both
entered the fourth turn with 43 energy. The child gathered paying B and
gained six. The copy would have skipped it and lost one.

This explains a **seven-unit difference on one decision**. It does not
explain why the later family prospered. Serial 135407 was itself displaced
at tick 40,530. Its uninterrupted family furnished 109 of the 132 carriers
at tick 65,536. Four of 217 entries into this graph left uninterrupted
families. The final uniform draw missed the graph. The original child had
no descendants, so the later appearances cannot be a continuation of its
line. Whether the original child would have succeeded under another
placement requires a separate intervention.

## What the scan counts

Each birth starts in controller row zero. The [free grammar](README.md#formula-and-interpretation)
allows either meal outcome on each signed offer and forbids an initial
blank or adjacent blanks. It includes histories that the physical ecology
cannot supply. A rule is the minimal graph of all actions from birth under
this grammar. The native reader groups by the **complete canonical graph
bytes**. It enumerates rules before comparing them with any named strategy.
The tracker readout combines the four possible initial guesses for
presence, and requires the same exact graph for a return after displacement.

- A gain is an edge from a parent into a different rule. Several gains can
  be related and need not be beneficial. Founders are separate. A retained
  gain has a carrier at cutoff along an unbroken path of that same rule.
  Kin can survive after the rule changes. A later regain starts a new path.
- `birth` counts gains displaced on their birth tick. `first_read` counts
  gain children that consulted the edited field. `different_action` counts
  gain children that chose differently from a fresh copy of the parental
  word on the child's own offers. The comparison ends at the first difference.
- `novel_rules` counts distinct rule and origin pairs without a matching
  founder in that origin. `novel_first_zero` selects those whose first
  proposal was displaced before acting. `novel_first_zero_at_cutoff`
  requires the graph to be present again at the end. Proposal order breaks
  same-tick ties. A second entry can even occur on the same tick.
- `ranked` orders graphs by origins with gains, total gains, then canonical
  bytes. `recurrent_lost` restricts to graphs absent among all founders and
  at every final census that changed the gaining child's actual choice in
  at least two origins. It orders by origins with a different action, then
  such actions, then graph bytes. Examples of reentry follow pool and first
  proposal order. The display limit affects no counts.

## Reproduce

From the checkout root, use Python 3.10+ and a C++17 compiler named `c++`.
The full scan is CPU-only. Its temporary files need a filesystem with hard
links. Omit `--work` to discard them on exit. For restart, supply a dedicated
private directory outside the checkout. Use a new directory for an independent
replay.

```sh
python3 -BS -m examples.research.duet.eimf retrospect census --jobs 3 --work /path/to/checkpoints --limit 20 > census.json
python3 -BS -m examples.research.duet.eimf retrospect census --start 6000154 --count 1 --work /path/to/checkpoints
python3 -BS -m examples.research.duet.eimf retrospect reentry
python3 -BS -m unittest examples.research.duet.eimf.retrospect.d2.test_census
```

The optional interval must lie within one panel. By default both panels run
in full. `--jobs` accepts 1 through 8 and `--limit` accepts 0 through 100.
Each compressed checkpoint binds the pool and exact native source plan. The
reader compares all three historical census lines against the pinned index,
including final genome histograms. It merges the sorted graph streams in
pool order within each graph and rescans the original formula for displayed
representatives. The cache is a local restart aid. Its checksums authenticate
neither its author nor a remote source. Missing or damaged evidence never
becomes a zero result.

The optional cross-check runs the existing Python graph and family reader
on selected origins and compares every canonical key, representative,
membership, gain, retention and terminal count. The direct archive check
requires the [original shifts directory](README.md#index-provenance) and
compares the actual census bytes. Run both against the completed checkpoints.

```python
from examples.research.duet.eimf.retrospect.d2 import census_audit
print(census_audit.crosscheck("/path/to/checkpoints"))
print(census_audit.archive("/path/to/checkpoints", "/path/to/shifts"))
```

The full replay matched all 4,608 selected historical rows byte for byte.
On 15 deliberately varied origins, the Python check agreed across all
103,885 graph records from 2,611,673 births. This check uses the same
historical simulator and life observer but a separate graph minimizer
and family reader. `census_audit.origins(work)` recovers the ordered list
bound by `origins_sha256`. The independent parent-edge comparison can match
`edge_sha256` using ordered rows of pool, births, edits, gains, first reads,
first action differences, same-tick displacements and retained gains.

Successful census parity cannot independently certify each reconstructed
birth. Recurrence, loss, reentry and a changed action alone establish
neither general learning nor the value of a lost controller.
