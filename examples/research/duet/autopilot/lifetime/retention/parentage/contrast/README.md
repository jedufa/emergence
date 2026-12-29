# An earlier parent payment changed a later birth opportunity

[Roadmap](../../../../../../../../ROADMAP.md#start-here) ·
[Prior parentage test](../PLAN.md) · [Contrast design](PLAN.md) ·
[Amount check](AMOUNT.md) · [Aggregate findings](results.json)

An earlier payment left a private memory that mattered after **371
further updates**. When the actor's circuit missed the payment once,
the actor later rested and became a parent on a one-tick copy. With
the actual reading it gathered. The body paid the original cost on
both paths.

In a second actor, two opportunities with the same partner went in
opposite directions just four decisions apart. On one occasion the
factual response missed a birth. On the other it enabled a birth.
Different earlier gains explained the two effects. The first
alternative ended at its own changed decision.

This is evidence that past readings can influence immediate
parenthood. The two actors were selected for unusually long delays
in a single historical population. These observations cannot establish
a benefit over a lifetime, a learned strategy or selection for this
response.

## Where the memory was stored

We reconstructed the inherited circuits and followed an isolated
one-unit change through the recurrence. The difference alternated
in sign instead of fading. We checked the resulting prediction
against every applicable private update up to the first changed
choice. We also swapped every subset of private rows in both
directions at every common decision in the seven long cases.

- In the three payment cases, the sixth row had twice the unit input
  amplitude from the fourth common update onward. From update three,
  row 4 alone could transfer the final decision until the last
  update. At the endpoint row 6 was sufficient. The two rows played
  different roles in storage and action.
- In the four gain cases, the fifth row had three times the unit input
  amplitude from the fourth common update onward. Row 5 alone could
  transfer the decision from the third common update to the endpoint. The sign of its
  response depended on whether the delay was even or odd.
- In all seven cases, exchanging only the gather score switched
  the strict winner in both directions. No other single score did
  so. The longest run of identical full motor scores immediately
  before a switch lasted 296 decisions.

Among 79,712 reciprocal subset checks, 32 changed an earlier
action and stopped. The 39,744 successful transfers reproduced
all seven final scores. These checks reuse histories and overlapping
states.

## The earlier change had to be large enough

The follow-up design fixed three thresholds after examining the
full substitutions. The circuit had to miss at least 14 units of
a 15-unit parent payment. For the gain cases, the corresponding
thresholds were five of five units when the factual action missed
a birth, and three of five when it enabled one. The predictions
held in all seven selected cases.

No intermediate amount first switched the selected decision in
the other 99 matching long comparisons. One of five shorter
comparisons did switch it. Of 14 one-unit changes around the
actual readings, four changed a decision earlier and none first
changed the selected decision.

## Coverage and limits

Both builds reproduced the original historical frames, parentage
and strand transmissions. We checked 689 factual decisions and
all eligible stale substitutions before the three selected
events. The physical score component came from subtracting native
private votes from the observed totals. The observer did not
independently reconstruct the physical sensors.

| First outcome | Stale comparisons | Amount checks |
| --- | --- | --- |
| Earlier change | 185 | 413 |
| Unchanged through the selected decision | 26 | 193 |
| Exact state agreement, including unchanged controls | 0 | 111 |
| First change at the selected decision | 9 | 19 |
| Total | 220 | 736 |

These comparisons reuse readings for the two nearby targets.
The seven delayed effects concern three decisions in two actors.
No first changed winner was tied. Seven of the nine stale effects
had at least six common updates. At each event we resolved the
factual and alternative choice on separate one-tick copies, checking
the other actors' actions and scores, both parent slots, energy
settlement and survival. The unrelated parent pairs were unchanged.
One factual event enabled parenthood and two alternative events
did. Multiple probes for a birth count as one event.

## Reproduce the checks

From the repository root run

```sh
python3 -BS -m examples.research.duet.autopilot.lifetime.retention.parentage.contrast.run
python3 -BS -m unittest examples.research.duet.autopilot.lifetime.retention.parentage.contrast.test_contrast
```

These commands check the public aggregate schema, denominators,
historical selection, synthetic response, reciprocal transfer and
temporary-directory cleanup. Neither needs a previously generated
private file.

For independent historical reproduction run

```sh
python3 -BS -m examples.research.duet.autopilot.lifetime.retention.parentage.contrast.run --replay
```

This uses two disposable native builds. Each runs in a private
temporary directory outside the checkout. The command recomputes
the aggregate comparisons, checks the source digests and the
whole-observation digest and removes the temporary records on exit.
Only pooled counts and whole-run hashes are retained in the public
result.
