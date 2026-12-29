# Can an intact-pair intervention change a newborn at the same width?

Yes, on these historical births taken one at a time. In the single
selected survivor, **4,507 births** would have given a different standard
motor response under either intact parental controller, even at matching
width. A further 9,505 would differ for exactly one parent. This tests
the [planned birth operation](../PROSPECTIVE.md). No living branch was
run.

| Archived populations | Births | Equal width | Neither replacement differs | One differs | Both differ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full survivor | 43,746 | 31,364 | 17,352 | 9,505 | 4,507 |
| Fifteen later losses | 5,092 | 2,499 | 1,744 | 418 | 337 |
| Loss before the switch | 0 | 0 | 0 | 0 | 0 |

The final three columns partition width-eligible births by response change
relative to the ordinarily donated pair. Each of the 15 later losses
included at least five births where both alternatives differed. The
[world table](worlds.csv) gives the same split by sequence pair and
motor response. The standard [four-reading panel](../../transmission/README.md)
compares 96 relative motor scores. A change may leave actual decisions
unchanged.

## What was checked

The [native operation](operation.hpp) acts only on a newborn's controller,
strand markers and expression. It can reinstall its own pair for a sham
or the chosen parent's complete pair at equal expressed width. It never
copies the parent's acquired hidden values or temporary duplication flag.
The [fixture](check.cpp) reconstructs each original birth in order,
tries both parent choices under all three arms on separate copies and
keeps only the ordinary donation for the subsequent history. It verifies
unchanged widths, strand contents, marks, silent counters, fresh hidden
state and scores. The synthetic timing and width controls exercise the
first and last active ticks, both adjacent inactive ticks, an empty child,
unequal parental widths, equivalent pairs and a known change.

The two compiled recurrence builds and a [scalar reconstruction](run.py)
agree on the entire stream of 48,838 five-bit records. Bit zero denotes
eligibility. Bits one and two report a changed unordered sequence pair
for parents A and B. Bits three and four give the corresponding response
differences. Ineligible births have code zero. The [receipt](results.json)
pins the operation, native fixtures, transformed source sets, input and
output streams and per-world table.

The archive lacks exact birth ticks, markers and silent counters. Each
birth was tested as if it occurred in the active window. Marks and
silent counters were synthetic test values. Recorded sequences and
donation paths were factual. The results describe isolated replacements
across the entire freeze. They cannot establish how many births would
be edited in the planned window, nor benefits, costs or parity on a
living branch.

## Verification

Run the following from the repository root. The first command requires
a C++20 compiler and builds only in temporary directories. Omitting
`--native` checks the scalar recount against the saved receipt and retains
the existing build metadata.

```sh
python3 -BS -m examples.research.duet.autopilot.lifetime.pairing.pilot.run --native
python3 -BS -m unittest examples.research.duet.autopilot.lifetime.pairing.pilot.test_operation
```
