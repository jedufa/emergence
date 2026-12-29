# Reconstructing paired effects in archived W32 observations

The [investigator](investigate.py) follows both hidden differences in the
late [observation](OBSERVATION.md) back through the controller. In both
cases the sign readout removes the difference before scores compete.
An independent question is whether the entire private controller affects
any choice. A third case illustrates why these questions must stay separate.

## Reproduce the review

From the repository root, evaluate the archived evidence in memory.

```python
from examples.research.duet.eimf import investigate

report = investigate.build()
print(investigate.markdown(report))
for wave in report["waves"]:
    for case in wave["cases"]:
        if case.get("exposed"):
            print(case["origin"], case["uid"], case["difference_gaps"])
```

The reader requires the pinned plan, both ordered observation waves and
the underlying archived captures. It records SHA-256 digests of the source,
sealed report and mixed draw for each wave. There is no input from a live
world, no native build and no change to any organism or selection rule.

## Selection

| Absolute tick | Assigned | Ordinary | Rare | Hidden only | Lost | Captures | Exposed |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,382 | 256 | 8 | 1 | 0 | 19 | 9 | 2 |
| 57,596 | 256 | 6 | 1 | 2 | 2 | 9 | 3 |

Each wave uses exactly its `investigator.blind_draw`. All available
captures undergo the same comparisons before the program joins the review
reasons. The draw mixes every flagged case with deterministic background
samples of ordinary cases and first observed losses. All 21 selected losses
remain in the output with no replacement. Origins can recur across ticks.
The investigators already knew the archival findings. This is a retrospective
reconstruction with ranking withheld from the calculation. It supplies
neither an independent replication nor an estimate of prevalence.

## Comparisons

For each sampled UID, use both inherited strands, the archived prefix and
the last seven energy readings. Replace the oldest reading in one copy
with the adjacent reading. Exposure requires distinct readings and a
nonempty controller. Keep equal histories and empty controllers as controls.

Record which of the seven history steps produce distinct hidden states.
After the seventh reading apply the same seed-specific bounded artificial
inputs to both copies while holding the seven base scores fixed. Compare
at gaps 0, 1, 6, 18, 19, 20, 32 and 64 private updates. These gaps are
separate from the world clock. The following fields give the exact set
of measured gaps with differences. No continuity between gaps is assumed.

| Field in `difference_gaps` | Comparison |
|---|---|
| `hidden`, `sign`, `score`, `action` | Two histories under the archived controller, through to the first maximum of seven scores |
| `disabled_hidden` | Same prefix with self-links disabled during history and future updates |
| `reset_hidden` | Both states cleared just after the seven readings |
| `magnitude_score`, `magnitude_action` | Two histories under one fixed magnitude-sensitive readout |
| `factual_reset_score`, `factual_reset_action` | Recorded history versus the same history with the post-history reset |
| `factual_silence_score`, `factual_silence_action` | Recorded history versus suppressing all private output at scoring time |

The [persistence oracle](../autopilot/lifetime/persistence.py) checks
the original hidden vectors and choices at gap zero. A second
[controller implementation](../autopilot/lifetime/reversal/native.py)
round-trips both post-history states through canonical JSON as a sham.
Both must agree with the oracle at every recorded gap. All three regimes
must reproduce its score adjustments and choices. The investigator also
requires exact agreement with the observation at gap 64. Each `endpoint`
retains the two states, score vectors, winning indices and margins to the
runner-up, plus the reset and silent comparisons. Pair order is recorded
then altered. Winner indices start at zero.

## Where the difference disappears

- At tick 2,382 both exposed cases have identical states after the very
  first reading. There is no retained difference to transmit.
- At tick 57,596 origin 1729149181, UID 171564, has a difference only after
  the first reading. The next update removes it. At gap 64, silencing all
  private output changes winner 0 to 5. The controller influences choice
  even though the choice is insensitive to the oldest reading.
- The other two exposed late cases retain a hidden difference at all eight
  sampled gaps. Both lose it under disabled self-links or shared reset.
  Their signs match throughout the sampled gaps under the original
  readout. At gap 64 the native winner margins are 42 for origin
  1728834538, UID 160214, and 266 for origin 1729823416, UID 162423.

The existing [magnitude probe](../autopilot/lifetime/readout/README.md)
scales each state by gain divided by 1,023 and truncates toward zero.
At gap 64 it separates the scores for origin 1728834538. Both arms switch
to winner 5 together. For origin 1729823416 the state difference quantizes
away at this gap. Neither result shows a choice conditioned on the older
reading. Physical reachability, ecological benefit and learning remain
unassessed.
