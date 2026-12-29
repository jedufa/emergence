# When the extra correct choices occurred

29 December 2026 · [Plan](PLAN.md) · [Earlier bounds](../EXPOSURE.md) ·
[Living study](../../living/METHODS.md) · [Roadmap D2](../../../../../../../ROADMAP.md#d2-learning-within-one-lifetime)

At stock 32, keeping private state gave **25 more correct choices on
the 5,036 decisions reached by both copies**. The first window gained
17 and the second gained eight. Unequal exposure accounts for the
remaining 22 of the [47 additional correct choices](../README.md).
The earlier counts alone had allowed a tie in the second window.

Nine origins improved on shared decisions, three declined and 500 tied.
The ties include 384 populations lost by sampling and two individuals
lost by entry. Among the 126 entrants, 114 tied. Removing the strongest
origin left a gain of 15 across both windows. The two positive-window
and omission predictions passed. The movement prediction fell short.

## Where the score changed

| Stock 32 | Shared positions | Correct intact | Correct reset | Shared difference | Intact-only hits | Reset-only hits | Scheduled difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| First window | 2,866 | 1,290 | 1,273 | +17 | 13 | 0 | +30 |
| Second window | 2,170 | 1,027 | 1,019 | +8 | 13 | 4 | +17 |
| Both | 5,036 | 2,317 | 2,292 | +25 | 26 | 4 | +47 |

The two copies chose the same action 4,808 times. Of the 228 disagreements
in the windows, 36 were the first different action in that pair's history.
Twenty-four of the 36 happened exactly when the rows were cleared.
The other 192 disagreements followed an earlier split. One further pair
first differed between the windows, when only the reset copy was right.

| Shared disagreements within both windows | Intact correct | Reset correct | Both wrong | Difference |
|---|---:|---:|---:|---:|
| First disagreement | 16 | 14 | 6 | +2 |
| Later disagreement | 92 | 69 | 31 | +23 |
| All | 108 | 83 | 37 | +25 |

The body and all 16 ordinary inputs agreed through the first different
choice. After that, even the same food cue may arrive at a different
location, with different energy or health. The later gain cannot be
attributed solely to the direct effect of a private value on an action.
This isolated comparison does not establish a learned association or
a reproductive advantage.

The intact copies moved 296 times on shared positions and the reset
copies 319 times. The gross reduction of 23 moves overstates how many
correct answers movement explains. Twenty-two moves became correct
actions and ten correct actions became moves, a net gain of 12. That
is 48% of the shared gain, below the predicted majority. Changes between
rest and gather accounted for 11 more correct choices (84 gains, 73
losses). Changes involving attack contributed two gains and no losses.
These are descriptions of paired outcomes.

## Does the sign persist?

| Stock 32 subset | First shared | Second shared | Combined shared | Scheduled | Shared after largest gain omitted |
|---|---:|---:|---:|---:|---:|
| Negative starting polarity | +13 | +5 | +18 | +21 | +8 |
| Positive starting polarity | +4 | +3 | +7 | +26 | +4 |
| Level archive | +15 | +7 | +22 | +24 | +12 |
| Order archive | +2 | +1 | +3 | +23 | −1 |

The order archive contributed just three of the 25 shared gains. The
rest of its scheduled difference came from positions reached by only
one copy. Removing the strongest origin in this archive changes its sign.

| Stock | First shared | Second shared | Combined shared | Unequal exposure | Scheduled |
|---|---:|---:|---:|---:|---:|
| 32 | +17 | +8 | +25 | +22 | +47 |
| Abundant | +4 | +4 | +8 | +3 | +11 |
| 8 | +10 | −4 | +6 | −4 | +2 |
| 16 | +12 | +5 | +17 | −12 | +5 |
| 64 | +1 | −5 | −4 | +15 | +11 |

In the second window at 64, the intact arm scored five fewer correct
answers on shared decisions. Fourteen intact-only hits and two reset-only
hits turned this into a scheduled gain of seven. At 16 the second window
went the other way. A shared gain of five became a scheduled loss of six
after 11 reset-only hits. A fixed score that counts missing decisions as
misses can change sign when both arms must reach the same decisions.

## How to read the comparison

Each scheduled decision belongs to exactly one interval. The two
16-decision windows begin at the two cue changes. The initial interval
ends at the first change. The gap, sometimes empty, runs from the end
of the first window to the second change. The schedule ends with the
second window. A fatal decision is included. Only the two windows
enter the combined score. At 32 the initial interval had 6,043
shared decisions with identical choices. The gap had 1,604 shared
decisions with an intact deficit of five, plus 18 intact-only hits
and zero reset-only hits.

For a good offer only gathering is correct. For a harmful offer only
resting is correct. The direction throughout is intact minus reset.
At a shared position, a move in the reset copy and a correct choice
in the intact copy count as a movement gain. The reverse counts as a
loss. Replacing a move with a different incorrect action earns nothing.
The same accounting applies to attack and the wrong rest or gather.
A correct choice reached only by one arm contributes to its scheduled
score outside the shared comparison.

[Events](events.csv) count each ordered pair of actions and its signed
contribution by food quality, interval, starting polarity, archive and
stock. Rest is 0, moves are 1–4, gather is 5, attack is 6 and −1
indicates no decision. The prefix contains identical actions before
the first disagreement. The first disagreement is marked `boundary`
if it coincides with a reset and `first` otherwise. The `later`
category includes repetitions of the same action after that split.
The `switch_only` and `reset_only` tails are disjoint.

[Totals](totals.csv) pool the starting polarities within each origin
before scoring origin wins, losses and ties. The two polarity and
two archive comparisons retain their own denominators. [Effect
frequencies](effects.csv) count origins by the signed change in correct
decisions on shared positions. The omission columns remove one origin
with the largest or smallest effect. [Checks](results.json) record
the predictions and file digests.

## Reproduction

The first command checks the aggregate tables against the published
census, branch counts, first disagreements and earlier bounds. The
tests include all 98 possible pairs of actions and food qualities.

```sh
m=examples.research.duet.autopilot.lifetime.benefit.paired
python3 -BS -m "$m.run"
python3 -BS -m unittest "$m.test_paired"
```

Checking order itself requires the [full living replays](../../living/METHODS.md#reproduction)
in an external directory. Use both complete builds with all 128
samples each. The command below reads existing records and starts
no worlds.

```sh
python3 -BS -m "$m.run" --work "$PRIVATE_DIR"
```
