# T1 and T2 on detached controllers

[Results](CHARACTERIZATION.md) · [Threshold bounds](THRESHOLD.md) ·
[Recorded decisions](REALIZED.md) · [Development design](DESIGN.md)

The lab asks whether an archived decision rule can change a middle
choice after the hidden payoff changes, while preserving the useful
choices at both extremes. It also checks how much informative experience
each copy actually receives. These choices run on private copies. The
lab never advances a physical world.

## Reproduce an observation

From the repository root, inspect a supplied schedule, every proposed
and executed choice for one entrant, or a full panel.

```sh
python3 -BS -m examples.research.duet.eimf schedule 1783272768 --task T2
python3 -BS -m examples.research.duet.eimf lab --origin 1783272768 --task T2 --details --json
python3 -BS -m examples.research.duet.eimf lab --task T1 --stock abundant --mode autonomous --repeats 8
python3 -BS -m examples.research.duet.eimf attribute --task T1 --stock abundant
python3 -BS -m examples.research.duet.eimf characterize
```

`lab` defaults to T1, stock 32, autonomous and one repeat. `attribute`
defaults to T2, stock 32, autonomous and eight repeats. Both accept
`--origin`. `characterize` crosses both tasks, two stocks and all four
exposure conditions on 126 historical entrants with eight paired
schedules apiece. Fewer repeats skip the six-of-eight count.
`--json` retains individual paired contrasts or decision details.
The full reduction takes several minutes on a single CPU core.

## What changes?

Each entrant starts at tick 57,600 with its archived private state,
policy, energy and recorded stock context. One origin supplies one
entrant. The original 512 assignments also include 384 early extinctions
and two entry losses. The lab conditions on entry. Denominators describe
assessable entrants and repeated copies, never 1,008 independent origins.

Opposite initial mappings ABA and BAB share the same cue order and two
change points. The first two durations are distinct members of 16, 24,
32 and 40 ticks. The final phase lasts 16 ticks. Every eight ticks the
scheduler shuffles an exact packet by hash of task, origin, repeat, tick
of entry, packet index, cue and ordinal. Mapping and future payoff
information never enter the archived controller. The eight-tick grid
is predictable, so the timing-aware policy is an important shortcut.

| Task and mapping | Beneficial low | Beneficial middle | Beneficial high | Beneficial total |
|---|---:|---:|---:|---:|
| T1 A | 0/2 | 4/4 | 2/2 | 6/8 |
| T1 B | 0/2 | 0/4 | 2/2 | 2/8 |
| T2 A | 0/3 | 2/2 | 2/3 | 4/8 |
| T2 B | 1/3 | 0/2 | 3/3 | 4/8 |

The accuracy target is rest on low, gather on high and gather on
middle in A only. T1 leaks regime through general profitability. T2
matches aggregate offered intake for an always-gather sampler by
altering the frequency of good anchors. It does **not** balance
realized intake, opportunity, net energy or mortality for a selective
sampler. A harmful high anchor also identifies A. The target measures
classification against a rule, without claiming that every prescribed
choice maximizes net energy. A stronger association test would have
to neutralize anchor and timing shortcuts. These concerns prevent a
cue-specific learning claim.

## What the simulation copy retains

The scorer reconstructs all seven native scores on the archived first
decision. Hold the other features, including age and parity, at entry.
Use the prepayment energy bin and the current scent. The lowest index
wins a tie. A gather receives signed uptake. The synthetic ledger bills
the entry fee, one unit for any active action and the individual's move
charge on movement. There is no spatial movement, terrain surcharge,
resource depletion, aging, health change or reproduction.

| Mode | Who samples middle? | Visible energy | Private input after choice |
|---|---|---|---|
| `autonomous` | Controller | Ledger | Resulting energy when positive |
| `controlled` | Imposed gather | Ledger | Resulting energy when positive |
| `replay_choice` | Controller | Fixed at entry | 64 plus actual signed intake |
| `replay_forced` | Imposed gather | Fixed at entry | 64 plus actual signed intake |

Replay keeps an accounting ledger without exhausting the subject.
It changes the feedback code and energy visibility together. The
contrast cannot estimate a pure price effect. Score proposed actions
before forcing. Bill executed actions. Exhaustion stops subsequent
choices and updates. A final live choice counts, later scheduled choices
earn zero. A missing technical record invalidates the calculation.

## Counterfactual arms and rivals

* **Informative, stable and unrelated** use the changing rule, the entry
  rule throughout, and one independent polarity draw per packet respectively.
  The unrelated draw is shared across opposite targets. Its feedback cannot
  tell those targets apart.
* **Omit and delay** cancel the second change or postpone it eight ticks.
  The history until the original second change is identical. The nominal
  scoring windows stay fixed. Report both the arm's own target and the
  informative reference target.
* **Sham** copies private state unchanged. **Reset** clears only private
  state at both change points, immediately before the decision. Its second
  comparison includes the effects of the first reset. **Reset_second**
  isolates the second intervention after a matched prefix.
* Fixed rivals rest, gather, or apply a fixed threshold. Other rivals use
  energy, packet parity, or a harmful high anchor. The supplied sampler
  skips two middle offers after a loss. The packet sampler uses the known
  packet grid to retry after an adverse voluntary sample. Forced feedback
  during the wait cannot reschedule its next voluntary sample. The last
  middle policy remembers whether the most recent executed middle gather
  lost energy. It never retries by itself. These strategies are supplied
  controls with varying access to information.

An earlier development version let an imposed gather reset the packet
sampler's voluntary waiting clock. That policy failed every forced T2
pair, including replay. Counting only its own attempts when updating the
clock yields 997 of 1,008 pairs under forced T2 and 1,008 under forced
replay, at each stock. Neither policy is an evolved witness. This change
affects the supplied control alone.

## Why look at the first shared probe?

Each change starts a 16-tick window. In each of four windows across both
polarities, a screening hit requires 75% of scheduled middle choices and
75% of anchor choices separately, plus a surviving middle harvest and a
later live middle choice in that window. Repeated screening requires six
of eight schedule pairs. Accuracy alone provides no capability verdict.

At the end of each window fork a disposable four-offer branch with middle,
low, high, middle and the same informative payoff rule in all arms. End
all forced sampling. Only the first answer precedes further feedback.
Even if another change is due at the fork, the branch retains the just
tested target. The continuation ledger shares the same future offers.
The entry-to-probe ledger includes differences in historical payoff.

`attribute` counts additional correct first answers after informative
experience. Separate one-sided availability from differences when both
can act. For different live winners, recompute both actions with private
states exchanged, then with energy bins exchanged. In this scorer the two
hybrid decisions suffice because all other inputs match. Attribute a
split to a channel if exchanging that channel exchanges both winners.
Keep other splits as conditional. Within each origin the output includes
the first example of each type per contrast and window.

For example, T1 autonomous abundant stock after the second change gives
173 extra correct first choices against unrelated feedback, in 2,016
scheduled comparisons. One-sided availability contributes +175 and
energy-bin splits contribute −2. The private channel contributes zero
net advantage. In the first window the same contrast was −352. A positive
raw count at the second change would be a poor reason to infer learning.
