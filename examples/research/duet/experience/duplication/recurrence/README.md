# A one-row controller can use a seventh reading

One newly active self-connection was enough to let an older observation
change a choice while all six later observations stayed fixed. Across
256 founder histories this happened in 63, including all 62 that
reached the challenge. **Only one of the 256 populations survived
the challenge.** This is evidence for an ability, with little evidence
for its adaptive value in this particular two-phase habitat.

We activated the diagonal of the existing matrix through ordinary
mutations. Each row could read its own previous value with a coefficient
of −1, 0 or +1. The six-row limit, energy observations, physical point
mutation addresses, width-based charge schedule and sign-based output
were unchanged. The sensor experiments were separate.
The [protocol](PROTOCOL.md) describes the exact private interventions.

## One actual decision

In the [first recorded case](data/witnesses.csv), agent 14789 of
origin 2936007318 had one row. At decision 5,803 the 26-tick-old
agent gathered. The row received energy and subtracted its own old
value. Its prehistory state was 23. The seven readings in time order
were 21, 27, 27, 25, 25, 23, 23. This produces the following exact
private replay.

| Older reading | States after the seven updates | Rest score | Gather score | Winner |
| ---: | --- | ---: | ---: | --- |
| 21, actual | −2, 29, −2, 27, −2, 25, −2 | −45 | 123 | Gather |
| 27, replaced | 4, 23, 4, 21, 4, 19, 4 | 147 | 123 | Rest |

The other five actions were also scored. The changed first reading
can affect the final sign without six separate delay units. This
counterfactual does not need to be reachable under the entire
ecology. An alternating recurrence can also encode age or amplify
arbitrary fluctuations. It need not preserve an accurate record of
past energy. Holding age and the prefix fixed isolates the effect
of this value.

## Opportunity, decisions and survival

* At the switch, 13,521 of 31,744 occupants had at least one active
  loop. Positive and negative connections both evolved.
* Of 93,490,771 sampled developmental choices, 21,114,726 had at least
  seven readings and a distinct sixth and seventh reading. In
  13,976,397 of those there was no active loop. The altered reading
  never changed a hidden value in those controls.
* Replacing the seventh reading by the sixth changed 2,021,950
  hidden vectors, 121,835 score vectors, and 44,699 winners.
  Of these, 38,795 switched between gathering and resting. There
  were 5,513 changed choices in the last 7,200 developmental ticks.
  These repeated observations are not independent samples.
* Sixty-two populations reached the switch. Origin 2937091394
  was the only survivor with intact memory (487 agents), with the
  seventh reading replaced (512), resetting six steps back (494),
  and omitting all loops in the readout reconstruction (512).
  It died when the third reading alone was replaced by the second.
  The paired no-loop developmental control had two survivors.

[All five planned comparisons](data/tests.csv) use 256 assigned keys,
including early failures. No survival advantage met the specified
threshold. A very small number of surviving origins makes both
helpful and harmful effects difficult to quantify. This result cannot
settle the value of long memory in a less predictable environment.

## Checks

The [main records](data/panel.csv) account for 4,074,479 ticks including
the private branches, excluding repeats. The Python verifier decodes
the two physical strands in every witness, replays both histories with
integer clipping and computes seven adjustments and winning actions
from captured native scores. Earlier states used for reconstruction
were private observer data, never extra controller inputs. The
[stress fixture](stress.json) checked independently replayed complete
lifetimes and 141,120 synthetic replays per build. A scalar test fixture
initially used −128 in place of the engine's lower clamp of −127.
It was corrected before the verification runs. The panel was unaffected.

In the two historical control CSVs only, the seventh columns carry the
original mark-removal endpoint. Main and alternate panel records use
the stated seventh-reading intervention. The controls compare all
five historical hashes. The alternate panel covers the predetermined
indices and first two living switches. See also the
[separate no-loop records](data/copy.csv).

From this directory, the first command verifies the stored results.

```bash
python3 -BS analyze.py
python3 -BS stress.py
python3 -BS run.py /tmp/duet-loops --jobs 3
python3 -BS run.py /tmp/duet-loops --mode alt --jobs 3
python3 -BS analyze.py --data /tmp/duet-loops --record
cmp data/panel.csv /tmp/duet-loops/panel.csv
cmp data/witnesses.csv /tmp/duet-loops/witnesses.csv
```
