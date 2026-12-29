# Can the same controller class learn when the middle scent pays?

29 December 2026 · [Earlier controller](../PLAN.md) · [Study objective](../../../../../../../../../ROADMAP.md#d2-learning-within-one-lifetime)

EIMF 1.1 uses three scents. Here the middle one is food, which an
animal must sometimes gather, unlike the interruption in the earlier
study. Every exact rule tracker from that study always rests on zero.
It can score at most half on the middle in balanced opposite worlds.
This is a new selection experiment, with the same genomes, payment
rule, mutation, crowding and memory capacity. Never introduce a
reference table or give selection a score from the test.

## Evolution

Use 256 new independent origins 10000000 through 10000255. Each has
256 random duplicated two-state founders. Evolve each under six
conditions. Use two environments and three combinations of persistence
and memory access in each. Retain the uniform draw, census and all
losses at 4,096, 16,384 and 65,536 ticks. Use fresh private signs at
birth, no access to tick or private payoff labels, and ordinary
reproduction with no inherited personal state. Each individual
experiences packets of eight shuffled offers. Just before every new
packet after the first, the sign determining middle value switches
with probability 1/4 (persistent) or 1/2 (unpredictable). In the
persistent case compare four available states with the high bit
masked after each transition. Use full access for the fair case.

1. T1 ecology has two negative, four middle and two positive offers
   per packet. Negative never pays, positive always pays. All middle
   offers in a packet share the current hidden value.
2. T2 has three negative, two middle and three positive offers. In
   a paying packet one random positive is harmful. In a harmful
   packet one random negative pays. The other extremes keep their
   usual value. Score extreme actions against the EIMF target, while
   actual energy follows the real exception. The two measures differ.

## Test on unseen EIMF schedules

Generate offers with the verified EIMF 1.1 protocol at 9f1c271,
origin 10500000, repeats 0 through 63 for each task, both initial
polarities and the original default entry tick. No test history is
used for selection. These tasks have two unsignalled reversals at
varying times. Replay each final uniform draw in both tasks. Use
the colony payments, start at 64 energy and state zero, stop at
death with all later credit lost. Charge lethal actions. No stock
limit, reproduction or mutation. This is a threshold-controller
adaptation of EIMF schedules, separate from a native W32 lab run.

An informative trial uses actual rises. In an uninformative copy
give the controller a rise only on gathers good in the unrelated
schedule, still paying physical energy on the real schedule. In a
second copy erase memory before each choice. Compare to all fixed
threshold rows. Require on both changed phases at least ten
percentage points more correct scheduled middle choices than any
of these controls. Also require at least 90% accuracy overall on
scheduled extremes and a strict total energy win over these same
controls. Test all available draws. Count absences among the
256 assignments as failures. Separately test against an exhaustive
two-state rival class. Adaptive competitors may explain the result.

Predict at least one qualifying evolved draw under persistent
conditions in each matched task. Predict more such draws in the
four-state arm than the masked arm within each persistent task,
requiring an exact two-sided paired sign probability below 0.025
in each comparison. Test for qualified draws on **both** tasks
without any table changes in between and compare to fair-packet
evolution. No forecast of a win over the best two-state rule. A
failure leaves room for more specialized mechanisms. No inference
of independent tasks from common sensory coding and nested tests.
