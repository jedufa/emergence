# The only survivor fell below both forecast thresholds

[Plan frozen before observation](https://github.com/jedufa/emergence/commit/fe4deb21f3e79c0635111985fdc76fcf850968c8)
· [64 assigned founders](seeds.txt) · [Output digests](SHA256SUMS)

On the pinned W32 CPU model, 15 of 64 populations were alive at 2,400
ticks and 13 at 4,800. Those same 13 reached the challenge at 57,600.
Only **one of 64** survived intact to 72,000. None survived when scoring
used the second most recent balance in place of the third. There were
no reversals. The survey counted 827,417 world ticks and 380,303,452
agent decisions, excluding verification and conditional follow-ups.

Both forecasts classified all 13 entrants as losses. Each correctly
identified 12 losses, missed the survivor and raised no false alarms.
The survivor, **3695670965**, ranked highest on both measures but had
165 of 512 carriers, six short of the cutoff. Its signed behavioral
response was 8,373 over 37,212 probes, below the required 9,303.
Of the 165 carriers, 164 had a curvature response, six an older
difference and four a two-step difference. These groups overlap.
One miss gives no basis for retuning either threshold.

## What the pilot investigated

The surviving population finished with 464 agents intact. Sustained
replacement changed 5,303 score vectors and the population died after
715 challenge ticks. A changed vector need not change the winning action.

The [timing controller](../temporal/PLAN.md) selected only that origin.
It ran nine probes including three controls. An independent implementation
of sustained replacement matched the original restriction. The search
moved downward from 512 to 256, 128 and 64 ticks. It flagged extinction
after restoration for review.

| Interval with altered scoring, challenge ticks | Reading replaced | Alive at restoration | Alive at end | Extinction tick after challenge began |
| --- | --- | ---: | ---: | ---: |
| 0–63 | Third | 388 | 356 | — |
| 0–127 | Third | 226 | 0 | 1,099 |
| 0–255 | Third | 119 | 0 | 1,039 |
| 0–511 | Third | 9 | 0 | 715 |
| 3,600–4,111 | Third | 6 | 0 | 4,483 |
| 0–511 | Fourth | 104 | 479 | — |

The fourth-reading intervention used the third balance and affected a
different set of votes. The contrast is informative but exposure differs.
No durations between 64 and 128 were tested. The 256-tick failure contrasts
with seven recoveries in the [earlier calibration cohort](../recovery/PLAN.md).

## Locked recovery forecasts

The [fitted A rule](../release/A/rules.json) predicts recovery with at
least 26 agents holding 60 or more units of energy at restoration.
The recovery controller ran six control branches across three fields
and ten follow-ups. It froze forecasts before dispatching its five
durations of 256, 320, 384, 448 and 512 ticks per eligible field. The
timing study had already tested two of those durations on the original
field. Every recovery attempt ended in extinction.

| Field | Final intact | Final with sustained loss | Agents at or above 60 by duration | Forecast errors |
| --- | ---: | ---: | --- | ---: |
| Original | 464 | 0 | 72, 48, 23, 9, 6 | 2/5 |
| 2870000039 | 434 | 0 | 80, 58, 26, 16, 9 | 3/5 |
| 2870104800 | 0 | 0 | Ineligible | — |

At 256 ticks on the original field, 72 agents had enough energy but no
adjacent pair of opposite mating types both met that threshold. The
eligible alternate field had one such pair and still failed. These counts
motivate inspecting which agents can actually mate and transmit useful
controllers. They do not identify the cause of the loss. All timings and
fields share **one selected population**.

## Reproduction and limits

Run from the [autopilot directory](../README.md) using a fresh output
root. Tested on little-endian Linux, Python 3.12.16 and GCC 14.2.0.
All 28 staged files matched their pins. Nine reliability tests passed.
Survey and both journal audits passed. The survey uses the historical
two-phase energy model. It does not evaluate new delay mutations.

```sh
set -eu
OUT="$(mktemp -d)"
S="$OUT/samples/cpu64"
python3 -B prepare.py
python3 -BS -m unittest discover -s reliability
python3 -B -m prospect.survey "$S" --first 96200 --n 64 --jobs 2
python3 -B -m prospect.survey "$S" --first 96200 --n 64 --jobs 2 --audit
python3 -BS checks/recheck.py "$S"
python3 -B -m temporal.study "$S" "$OUT/timing/cpu64" --jobs 2
python3 -B -m temporal.study "$S" "$OUT/timing/cpu64" --jobs 2 --audit
python3 -B -m recovery.run "$S" "$OUT/release/cpu64" --locked release/A/rules.json --jobs 2
python3 -B -m recovery.run "$S" "$OUT/release/cpu64" --locked release/A/rules.json --jobs 2 --audit
python3 -B view/build.py --root "$OUT" --out "$OUT/review.html"
(cd "$OUT" && sha256sum -c -) < checks/SHA256SUMS
```

[Independent check](recheck.py) recomputed both flags and compared
the chosen case to the staged historical vote driver compiled at
`-O2`. Both builds share the pinned simulation kernel. The replay matched
the prefix and entry hashes, the measurements in 24 development windows
and all eight branch windows. The [Python census](../../experience/origin_link/forecast.py)
reconstructed the hidden states of all 512 living agents and checked
the structural classification in both directions. The replay's standard
output had SHA-256
`6fc3677b3a06820af82e989f7732a5a21e5dc013b8a67f3afc77f701ca2b2dbe`.
Raw campaigns and journals stay outside the source tree.
