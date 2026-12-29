# A cell learned when to try the middle food again

29 December 2026 · [Protocol](PLAN.md) · [Results](results.json) · [Two-state benchmark](bound/README.md) · [New schedules](jitter/README.md)

An evolved controller used an unexpectedly specific strategy. **After
a harmful middle meal, skip the next three middle offers and try the
fourth.** Offers at either extreme leave the count unchanged. With
four middle offers per packet, this policy loses one trial when a
packet is harmful. On good packets it gets all four.

In 256 populations with a fresh fair value at each boundary, 53 had
at least one such resident at the end. A single uniform draw found
the strategy in 28. With more persistent values, the corresponding
counts were two and one. Earlier work established how to update after
a pause. Here the same class of controller evolved again from random
founders, and the middle observation was edible. No hand-designed
strategy or challenge outcome entered reproduction.

## Test of lifetime adjustment

The first EIMF challenge, T1, keeps low scents harmful and high scents
good. Only the middle value changes. In T2 one exceptional high or
low offer per packet carries indirect information about that value.
Payment always follows actual quality. EIMF scores the extremes
against their usual targets, even on an exception. Testing used
opposite starting conditions with the same cue order, two unsignalled
reversals, fresh private states and no births or mutations. Death
removes credit for later opportunities. See the [criteria](PLAN.md).

| Evolved under | States | Value change probability | T1 passes | T2 passes | Both without edits |
|---|---:|---:|---:|---:|---:|
| T1 | 2 | 1/4 | 218 | 63 | 61 |
| T1 | 4 | 1/4 | 213 | 52 | 51 |
| T1 | 4 | 1/2 | 237 | 86 | 84 |
| T2 | 2 | 1/4 | 6 | 244 | 3 |
| T2 | 4 | 1/4 | 8 | 237 | 6 |
| T2 | 4 | 1/2 | 20 | 237 | 17 |

Each row has 256 assigned and occupied pools. The tests use one
uniform sample per pool. Passing both means the same inherited
table worked on separate newborn copies. T1 and T2 share cues and
many mechanics. This does not show one individual carried knowledge
across unrelated tasks.

Both prespecified predictions of at least one match passed. Both
predictions of more frequent matches with four states failed. On
the persistent T1 comparison four states won 29 pools and lost 34,
with 193 ties, p = 0.615. T2 had 12 wins, 19 losses, 225 ties,
p = 0.281. A larger state space can improve the best result even
when a typical colony does not benefit.

## Beyond the initial pass threshold

The [complete two-state scan](bound/README.md) checks all 28,224
legal tables after ignoring rises on rests. On T1 the best weaker
changed phase scored 72.75% on middle offers, and the best net
energy was 13,350 across 128 lives. The four-state counting rule
scored **87.5% in both phases**, preserved all 4,608 extreme decisions
and gained **17,856** net energy. The [new tapes](jitter/README.md)
disentangle the role of counting. A simple four-state rival ties it.
A clock exploiting known phase lengths can do better. The exact
[packet calculation](limit/README.md) is deliberately restricted to
the selection environment.

T2 has another solution. A harmful positive meal implies the middle
currently pays. Sample the middle thereafter until a bad middle meal
turns the behavior off. This one-bit policy is the top two-state
energy strategy. The [supplementary graph test](RELATED.md) found
the same policy up to its starting guess in 225, 159 and 149 T2
endpoint draws, in the three T2 rows above. T2's higher pass rate can
therefore reflect an informative exception. Increasing memory capacity
was unnecessary for this strategy.

## What was actually run

The six new cellular selection arms ran on CPU for 65,536 ticks.
The two builds independently interpreted packet labels and computed
payments. Both reproduced the complete 4,608 census lines, all
genotypes, events and random ranks. The study is a detached adaptation
of EIMF 1.1 schedules for these table controllers. It keeps colony
energy rules, abundant offers and no terrain. It does not claim
native Investigator certification, an Autopilot discovery, or ERG
support for this new controller.

The public D4 snapshot and the verified local Investigator merge
were separate histories at the time of this run. The verified tree
fae3aa78c7ced37c7a437c4b9475a363f0e73edf at commit
9f1c2711742229f93c726a6d7e9d77484132df2e provided the unmodified
EIMF schedule generator. [Extraction](extract.py) checks the source
files. The [original offers](offers.txt) contain numeric task, repeat,
initial polarity, elapsed tick, phase, cue divided by 16, target
action divided by five, real quality and unrelated quality. The cue
and private state are the only decision inputs. Energy rises are
observed after acting. In each unrelated pair the same false offers
are used for both real polarities. The assessment uses stored offers
and can be reproduced without importing the other history.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.middle
d=examples/research/duet/autopilot/lifetime/d2/colonies/shifts/middle
python3 -BS -m "$m.generate" original --jobs 3
python3 -BS -m "$m.generate" second --jobs 3 --early
diff -qr original second
diff -qr original "$d/ledger"
python3 -BS -m "$m.measure" original | cmp - "$d/results.json"
```

With a separate verified checkout one can regenerate offers using
the extract module and its examples/research/duet directory as the
positional argument. The [audit](bound/audit.py) also reconstructs
the original schedules independently.
