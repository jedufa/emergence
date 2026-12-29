# Where the archived cue test failed

29 December 2026 · [Plan](PLAN.md) · [Earlier findings](../../association/README.md) ·
[Roster](../../rosters/README.md) · [Roadmap D2](../../../../../../../ROADMAP.md#d2-learning-within-one-lifetime)

**Every one of 34,215 controllers gave the same hidden signs to at
least two questions that needed opposite answers.** This happened
with both cue sets at both gaps. Changing the motor weights alone
cannot give a perfect response on these fixed states. Any deterministic
rule seeing just those signs and the same ordinary scores would have
to give the same answer to the conflicting questions.

The magnitudes sometimes carried distinctions the signs lost. With
ordered cues, 287 individuals at gap six and 281 at gap seven had
different final hidden values for every opposed pair of questions.
Each group came from 51 origins. All of them first failed the strict
task when their values became signs. The repeated cues yielded only
one and two such individuals respectively.

## When did the full task become impossible?

The rows below count individuals still meeting all necessary
distinctions. A state can pass a check without selecting the right
action. Opposed questions have different required answers.

| Distinctions still present | Level, gap 6 | Level, gap 7 | Order, gap 6 | Order, gap 7 |
|---|---:|---:|---:|---:|
| Nonzero sensor coefficient | 11,371 | 11,371 | 11,371 | 11,371 |
| Both cue orders after reading 6 | 7,337 | 7,337 | 7,537 | 7,537 |
| Both cue and outcome orders after reading 7 | 1,192 | 1,192 | 1,521 | 1,521 |
| Opposite mappings after the gap | 2 | 2 | 304 | 299 |
| After first query reading, same query | 2 | 2 | 298 | 292 |
| All opposed questions after both query readings | 1 | 2 | 287 | 281 |
| All opposed questions after converting values to signs | 0 | 0 | 0 | 0 |

For 22,844 controllers there was no expressed sensor coefficient.
Among controllers still eligible at reading six, the next reading
erased at least one required cue-order distinction alone for 6,125
on level cues and 5,990 on ordered cues. Losing only an outcome-order
distinction at that step was rare, two and three respectively.
Another 18 and 23 lost distinctions on both axes. Once the first
opposed collision occurs, later stages cannot restore a perfect score
on identical remaining inputs. The table therefore cannot establish
that action margins or competing actions would have been adequate.

## Does changing the outcome affect even one answer?

This weaker check holds cue order and question fixed and swaps the two
outcomes. Each row gives the number of individuals retaining at least
one such contrast, with distinct originating populations in parentheses.

| Evidence | Level, gap 6 | Level, gap 7 | Order, gap 6 | Order, gap 7 |
|---|---:|---:|---:|---:|
| Different state after the second outcome | 7,615 (128) | 7,615 (128) | 7,628 (128) | 7,628 (128) |
| Different state after the gap | 362 (61) | 356 (60) | 413 (62) | 405 (62) |
| Different state after the query | 355 (61) | 346 (60) | 400 (61) | 388 (58) |
| Different signs | 41 (19) | 44 (21) | 104 (35) | 103 (35) |
| Different private scores relative to rest | 36 (16) | 40 (19) | 94 (32) | 94 (32) |
| Different unique winners | 6 (5) | 9 (8) | 31 (13) | 26 (12) |
| Two unique correct answers in a comparison | 5 (4) | 8 (7) | 11 (8) | 11 (9) |
| Correct switches in both directions within one gap | 0 | 0 | 0 | 0 |

The prediction that a majority of final outcome contrasts would reach
the relative scores failed in all four conditions. Only 10–24% did.
The prediction that most score changes would leave the winner unchanged
passed in all four. So did the prediction of at least one controller
per condition preserving every required distinction in raw values but
lacking a separating gather threshold on its motor votes.

On each cue set five individuals made a strict correct change at both
gaps. None did so in the same direction at both. A different correct
answer when the gap gains one neutral reading cannot substitute for
both directions within the same gap.

## Whose choices were counted?

The [original assignment](../../association/PLAN.md) contained 512 founding
populations. Of these, 384 were already extinct when the snapshots were
taken. Their ability is unknown. All 128 populated origins contributed
all eligible individuals, 18,620 in the original level list and 15,595
in the order list. Each of the 34,215 individuals faced both cue sets
and both gaps. Relatives share histories. Origin counts report whether
at least one individual qualified. The same origin may appear in several
failure categories.

Each history presents A then B or B then A. Each cue supplies two
readings. A high consequence of 84 follows one cue and a low one of
12 follows the other, in either order. The observer imposes these
numbers independently of any action. Reading 48 separates the two
presentations. After six or seven additional 48s, two private copies
each receive one of the cues as a question. Gathering is correct for
the high cue and resting for the low one. The repeated cues are
(24, 24) and (72, 72). The ordered cues are (24, 72) and (72, 24).

## Interpreting the categories

The [stage table](stages.csv) reports individual and origin counts.

* `reach` asks whether at least one of the four fixed-cue-order and
  fixed-question comparisons survives each successive check. The
  direction is measured when the outcome order changes from high-low
  to low-high. The two directions need to occur within a gap before
  that gap counts. The rows for either gap and both gaps combine
  results within each individual before counting origins.
* `failure` assigns each individual to the first of those checks
  that failed. A first failure at `winner` means the relative scores
  changed without changing which of seven actions won.
* `full` instead asks when a perfect strict response becomes impossible
  on the fixed tapes. During training, equal private states rule out
  different required responses when the remaining readings coincide.
  After both question readings all 16 comparisons of a gather target
  against a rest target are relevant. The initial cue and initial
  consequence alone cannot exclude success. Their complements recur
  later in the history.
* `visible` gives the number of the two controlled comparisons with
  unequal states, from zero to two. The first number in a stage name
  gives the reading index, or `gap` denotes the last neutral update.
  The final number counts contrasts retained. The two comparisons
  after the very first cue necessarily duplicate one another.

For a strict gather win, its score minus rest must exceed zero, while
a strict rest win requires the difference to be negative. The ordinary
contribution stays fixed across all eight questions. Consequently the
smallest private difference on gather targets must exceed the largest
private difference on rest targets. If these overlap, no constant
ordinary offset works. If they separate, the next checks apply the
factual offset and then compare the required winner against the other
five actions. A tie is reported when the weakest margin is exactly zero.
An outright loss takes precedence if another margin is negative.

The choices use the detached scalar input channel, imposed consequences,
fixed ordinary scores and the existing gain of 96. This comparison
cannot establish that a living individual encounters those histories,
acquires a cue meaning or earns a benefit. The first failed check
locates one limitation on this task. Other limitations may coexist.

## Reproduction

The first command verifies the public tables and [receipt](results.json).
The full replay uses only archived snapshots, checks both readers at
every scalar update and reproduces all original query, sham and reset
checks. No birth or population step is executed.

```sh
m=examples.research.duet.autopilot.lifetime.d2.path
python3 -BS -m "$m.run"
python3 -BS -m unittest "$m.test_path"
python3 -BS -m "$m.run" --replay
```
