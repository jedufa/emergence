# What an opposite-assignment comparison fixes

Use only the [new 100 schedules per family](PAIRED_PLAN.md). Each row
uses identical cases for the two comparisons. Both require the original
screen. The one-sided column uses the informative history alone for
the margins. The paired column compares both opposing mappings.

| Family | Reference | One-sided | Paired | Paired margin against shuffled feedback alone |
| --- | --- | ---: | ---: | ---: |
| Level | One-shot | 10 | 82 | 83 |
| Level | Rule inference | 30 | 92 | 92 |
| Order | One-shot | 23 | 80 | 80 |
| Order | Rule inference | 55 | 94 | 94 |

All 12 strategies completed 100/100 per family. All ten negative or
adversarial controls had 0/100 flags per family. Looking only at the two
accuracy windows in the initial mapping could have flagged the clock
that anticipates switches in 13 level and 14 order cases. The fitted
scalar clock also meets both accuracy targets in one level case.
The full screen rejects these shortcuts.

Pairing fixes accidental static alignment by construction. A deterministic
policy with the same observations and actions can score at most 16/32 on
opposite targets. That includes shared random feedback. Both comparisons
become redundant for a screen pass with at least 24/32. A feedback-dependent
rival can take different actions. Win-stay/lose-shift costs one level
one-shot case. The **separately shuffled** histories cost 17 or 20 one-shot
cases and 8 or 6 inference cases. A finite permutation of earned feedback
can support chance alignment. Positive net held for every known learner.

**Do not use the single-pair margin test as a calibrated decision.** The
one-shot detection rate still misses the 90% requirement. Retain all
original failures. The next question is how much repeated assessment
would cost and whether it stabilizes this noisy comparison.
[Receipts and individual Wilson intervals](data/paired-held-out.json)
replayed byte identically in a separate process.
