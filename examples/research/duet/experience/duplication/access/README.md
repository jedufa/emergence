# Silent copies made new responses easier to reach

We enumerated small edits on every eligible controller from the
[earlier 1,024-start study](../../origin_link/independent/README.md).
A spare row with copied input wiring offered more opportunities than
an equally wide blank row in **209 of 209 populations**. Randomizing
the signs of the copied connections gave similar or higher rates.
This result points to the importance of which connections are present.
It leaves the value of preserving their exact signs unresolved.

## What was counted

Of 106,958 agents at step 57,600, 19,645 had no row to copy and 4,668
were at the width limit. That left **82,645 eligible controllers** from
209 populations, with 3,785 distinct input and link arrangements after
ignoring motor weights and reducing inputs and links to signs.
The 815 populations that died earlier have no controllers to assay.

The [plan](PLAN.md) was committed before enumerating the edits.
Each new row starts without outgoing influence. Add one signed unit
change to one incoming coefficient and let a single motor read the
result. A new response must vary across the 729 diagnostic sequences
and have a sign pattern different from every old row, even allowing a
sign reversal. Means give each population equal weight and average
over all eligible agents, templates and signed edits within it.

| Measure | Blank | Copy | Same positions, random signs |
| --- | ---: | ---: | ---: |
| Incoming edits giving a new response | 2.876% | 8.530% | 8.728% |
| Distinct new responses per starting row, averaged | 0.143 | 0.638 | 0.635 |
| New responses sensitive to the third reading or older | 2.876% | 4.639% | 4.738% |
| New responses by enabling output alone | 0% | 0% | 1.078% |

For the first measure, copy beat random signs in 46 populations,
lost in 118 and tied in 45. For the older-reading measure, copy
beat blank in 202, lost in none and tied in seven. The ten later
survivors had much higher rates in all arms. Their selection and the
known historical outcomes preclude using this comparison as a new
survival prediction.

Enabling one output of a perfect duplicate can increase an existing
vote but cannot create a new unit response. The extra edit can break
the symmetry while preserving the original row. For example, a row
reading the newest balance can be copied, then given one inhibitory
input from the original unit. With positive balances, the new unit
can now distinguish a rise from a fall or no change. A blank row
needs both input coefficients to perform this particular calculation.
The assay never selects which response would be useful.

A new sign pattern can still be a combination of existing patterns.
The input sequences are synthetic, positive and deliberately bounded
to avoid clipping. The census gives expressed sums. It does not expose
parental strands, which might supply a motor on the other copy. We
study the case where the new row lacks a partner output. We do not
measure how often these edits occur, change a chosen action, save
energy or prevent extinction.

## Audit

* [Source hashes](inputs.json), [counts](counts.json),
  [per-origin rates](origins.csv) and [full comparisons](comparisons.csv).
* [Implementation](assay.mjs) parses the archived active graphs and
  checks the population, width, cap and zero-width counts. It checks
  8,748 explicit six-step sequences against direct coefficient evaluation
  on a systematic subset. All copies are checked for equal coefficients.
* Run `node examples/research/duet/experience/duplication/access/assay.mjs`
  from the repository root with Node.js 20 or newer. It reads the
  repository files, checks digests and requires byte-identical results.
  No packages or network needed.

The computation and verification functions were run in a JavaScript
runtime on the public Git files. The Node filesystem wrapper could
not be run during the CPU host outage.
