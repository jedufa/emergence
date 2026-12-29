# Lifetime Investigator for food feedback

From the repository root, use a fresh directory outside the checkout.

```sh
WORK="$(mktemp -d)"
python3 -BS -m tools.eiel assist investigate lifetime --history --stock 8 --out "$WORK/history"
python3 -BS -m tools.eiel assist investigate lifetime --controls --out "$WORK/controls"
nice -n 19 python3 -BS -m tools.eiel assist investigate lifetime --demo --jobs 1 --out "$WORK/live"
python3 -BS examples/research/duet/autopilot/lab.py investigate lifetime --audit "$WORK/live"
```

Only `--demo` builds the CPU probe, using g++ and a private copy of the W32
sources. The default uses the first sampled historical UID in file order.
`--case SEED` selects a registered origin before outcomes, including losses.
No campaign, birth selection, population endpoint, model or network is involved.

Read `review/Review.md` or open `review/Investigator.html` offline. The
existing desk accepts `review/book.json`. Its proposal cannot schedule work.
`evidence.json` binds source inputs and the native transcript when applicable.
`verdict.json` contains per-copy ledgers. The offline audit reconstructs
both the verdict and the review files from the same checkout. Use
`--expect SHA256` with the original receipt_sha256 for independent pinning.
Checksums alone do not authenticate the producer.

## Interpretation

The archive recounts a separate stock experiment. A completion can include
a fatal last action. A complete copy that never gathered had no gathering
feedback. Other copies require their own exposure checks.

The constructed histories test conditional expression only. The living test
samples at tick 57596 and enters at 57600. Two dependent polarities reverse
the middle payoff twice. Low remains harmful and high beneficial. Scrambled
copies share the same balanced middle payoffs across polarities. The sham
repeats the copy operations. Phase-boundary resets test carry-over only.
Each 16-choice window keeps its scheduled denominator after deaths.
Exposure requires a surviving middle harvest and a later live middle offer.
The screen requires six of eight correct middle choices and three of four
at each anchor. Scores use the switched target across arms. A separate
counter records agreement with each arm's own payoffs.

At the end of each window, detached low and high choices start from the
same state as the middle probe. A four-choice continuation compares net
energy under common offers. Current physiology can still differ between
branches. The reader reports those mismatches, missing probes and ties.
Support also requires matched, anchored opposite responses, gains over
scrambled and fixed policies and the damage and survival checks in
`scoring.py`. The external timing rule is a window calibration only.
A single schedule cannot demonstrate evolved learning. General profitability
remains an alternative to an association with scent.

The default development case gave three exposed change windows out of four.
Both supplied policies died on the final scheduled decision and missed
their last probes. The fixed inherited readout at gain 96 also has a
32-point scent contrast width, insufficient to switch the middle at
identical current inputs while retaining the anchors. This exclusion is
specific to that policy and surviving positive-energy updates.
