# An inherited controller used an old reading at the moment of reproduction

28–29 December 2026 · [Roadmap](../../../../../../ROADMAP.md#start-here) ·
[Prior session](../SESSION.md) · [GPU work ledger](session.json)

## What happened in the recorded population

A simulated individual rested and had a child at choice 305. In a
copy we changed a single internal reading at update nine, from 84
to the previous value of 78. Its body and every subsequent input
through the decision stayed the same. **After 295 intervening updates
with identical actions, the copy chose to gather and missed the birth.**
The other two pairs still reproduced. Repeating the intervention with
a one-unit difference failed to reproduce this effect.

The [single-decision audit](../../../autopilot/lifetime/retention/parentage/witness/README.md)
located the information in the fourth memory row while the fifth
looked identical in both versions for 207 updates. Later, the fifth
row changed the score for resting by 192 and switched the winner.
An independent reconstruction checked 4,880 sensory features, 2,135
ordinary scores and the one-tick settlement. The alternative history
ends on that tick.

## How the behavior was assembled

[Searching 217,114 recorded controllers](../../../autopilot/lifetime/retention/parentage/assembly/README.md)
found seven that matched both the action sequence and the terminal
response on these inputs. Neither intact parent passed. No challenge
entry controller passed. Two children of the focal individual that
were born before the decision inherited a matching combination. The
child born at that particular decision did not.

[Tracing five historical changes](../../../autopilot/lifetime/retention/parentage/assembly/ROLES.md)
separated keeping the information from using it. Of 512 controllers
at challenge entry, 234 retained a difference on these inputs, but
only seven made the particular terminal switch, and none matched
the whole earlier path. We restored five changed coefficients in
all 32 combinations in the final pair. All retained information,
four made the switch and one also followed the actual path. Two
late changes to gather weights each mattered by choice 21. The
test after an earlier incompatible choice is conditional on forcing
the recorded inputs. The tested changes are specific to this pair.

## Why this is not yet a fitness or learning result

* The [single-reading census](../../../autopilot/lifetime/retention/parentage/README.md)
  in the selected surviving archive found 1,097 distinct strict
  decision changes after at least six shared updates. Fourteen
  decisions made the individual a parent only on the factual path
  and ten only on the altered copy. The corresponding counts were
  two and one across 16 other archives. At 83 or more updates, the
  focal counts were five each. An earlier [parent payment](../../../autopilot/lifetime/retention/parentage/contrast/README.md)
  affected parenthood in the opposite direction after 371 updates.
* [Rebuilding from only six readings](../../../autopilot/lifetime/retention/consequence/README.md)
  gave nine factual-only and 23 copy-only parent decisions at first
  differences. Four factual births overlapped the other test. Neither
  test estimates the lifetime effect of replacing a policy.
* Four of the fourteen actual children became ancestors of every one
  of 487 endpoint individuals. Neither parent's physical donation
  survived through those particular births. [One donation](../../../autopilot/lifetime/retention/parentage/propagation/README.md)
  still reached ten subsequent generations. Sequence copies could
  persist elsewhere.
* A [separate isolated donor](../../../autopilot/lifetime/threshold/discrimination/README.md)
  matched one timing rule on 90 of 90 completed histories and its
  reversal on zero. The favorable timing test came after studying
  that donor. The scent reversal probe remained negative. See also
  the [recorded-history transfer checks](../../../autopilot/lifetime/retention/activation/HISTORIES.md).

## What the remote GPU established separately

The ERG comparison uses a different memory architecture. It measures
population survival across fixed origins. It cannot verify the
individual recurrent mechanism above.

* Among 141 ordinary wins by copy against fresh wiring, 86–119
  remained consistent across withdrawal of all marked placements,
  withdrawal on row three only and row exchange at births. Conversely
  47–84 favored fresh throughout. The [signed difference](blocks/README.md)
  was 2–72 including pilots, 0–70 without them. The 62–90 majority
  out of 100 ordinary copy wins in the last 6,144 is a stronger
  conclusion there than a universal lead.
* [Development versus challenge](blocks/DEVELOPMENT.md) is unresolved.
  Either extreme of overlap among entrants is compatible for the
  consistent winners given the reported survival and entry counts.
* The intact reading bought [more population time](TIME.md) across
  all three growth rules and all three disjoint blocks. Under fresh
  signs in the first 792, the 151 populations dying on both branches
  gained at least 12,535 net ticks. That stronger result did not
  extend to all growth rules or to the full schedule.

## Execution and verification

All new population assignments ran through ERG, serially with fresh
admission and owner priority. Historical CPU work replayed existing
records, checked matching builds and evaluated individual decisions.
There were no new CPU population assignments. These were five full
panels and sixteen prefix panels. They reuse the same 8,192 origins.

| Schedule | Panels | Assignments | Active batch seconds | Reported elapsed seconds |
|---|---:|---:|---:|---:|
| 8,192 | 5 | 253,952 | 4,730.7 | 5,055 |
| 2,048 | 9 | 88,064 | 1,797.3 | 2,279 |
| 792 | 7 | 32,472 | 601.7 | 951 |
| All | 21 | 374,488 | 7,129.7 | 8,285 |

The 2,931 committed batches represent 5,199,660,664 logical and
2,578,008,483 physical world ticks. Batch time is a gateway counter.
It is not a hardware utilization reading. No matched CPU timing for
this workload was collected. The first job paused after 12,928 rows
and completed under the same identity. The [interruption](interrupt.json)
is retained separately. The deployed source revision changed,
with matching engine and analysis digests. All 21 complete reports
have zero failed attempts. The [older held job](../data/exception.json)
remained held at 22,400 of 49,152 rows on the last check. It was
neither retried nor counted. The alternate equations recovered
durations but cannot identify its five intersections.

The original thirteen equations are checked against [their initial
results](duration.json), then against the [expanded evidence](expanded.json).
Three intervals sharpened with the final copy panels. No arm total
changed. The original signed comparison, schedule refinements, pilot
check and development argument each have independent checks.

From the repository root, no GPU or private inputs are needed to
check the published summaries and every integer certificate.

```sh
d=examples/research/duet/experience/erg_memory/lineage
python3 -BS "$d/session.py" --audit
python3 -BS -m unittest "$d/test_session.py" "$d/test_timing.py" "$d/test_compare.py" "$d/blocks/test_blocks.py" "$d/blocks/test_findings.py"
```

For the independent recurrent reconstruction use the linked witness
and ancestral protocols in fresh scratch outside the checkout.
Public reports contain aggregate outcomes and digests. Private
world captures, native receipts and service credentials stay outside
the repository.
