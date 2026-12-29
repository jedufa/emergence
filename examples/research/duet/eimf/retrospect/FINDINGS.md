# A useful rule can disappear. A common rule can be harmful.

**Emergence • EIMF Retrospect • CPU studies of 29 December 2026**

If we found a promising mutation in a lineage that later died out, could
we tell whether it was just unlucky? We can now retrieve the first arrival,
reconstruct what it actually did, and give the very same newborn different
opportunities. The answer depends on the rule.

## A useful tracker

A four-row controller can keep track of which food is worth taking and
whether to expect a switch across a pause. A bad meal changes both beliefs.
When the pause comes, the controller reverses its preference only if it
expects a switch. The rules evolved in ordinary D2 populations. We never
rewarded a match to this description.

In [two historical panels](timing/README.md), 191 of 213 first tracker
families were gone by the cutoff. We gave each of those lost families
32 fresh futures, preserving the original placement. For 130 the naturally
edited decision table left family more often at 512 ticks than the parent's
table did in the same newborn body. For 32 it did worse and for 29 the
counts tied. Each estimate has only 32 continuations. We cannot label
each family individually as a proven missed opportunity.

We then fixed a [new experiment](timing/FRESH_PLAN.md) and generated
**2,048 new populations**. In the 245 eligible donor and recipient pairs,
we compared the same newborn at two stages of its paired
recipient's development. Its inherited edit increased family presence
after 4,096 ticks from **27.7% to 36.3%**. The increase was 8.60 percentage
points, with an approximate 95% interval of 7.53 to 9.66 points. [Full
accounting and limitations](timing/FRESH.md) include all 1,024 assignments.
The edit did better in 200 of the 245 pairs. The parent copy did better in
21, with 24 ties. Each direction is an observed difference over 32 trials.

Did the family need further mutations for the advantage to appear? In a
[follow-up on the same pairs](timing/LINEAGE.md) we kept the introduced
family's table fixed and let competitors mutate as usual. The advantage
persisted at **9.07 points**. The 0.47-point difference from ordinary
inheritance is too uncertain to say the effect changed overall.

Getting an early place helped both versions of the newborn. The extra
benefit of the tracker was similar early and late. A family surviving
after introduction is a different question from the probability of evolving
the tracker and then retaining it without intervention.

## A rediscovered three-state rule

We also let the [census](d2/CENSUS.md) discover behavior without specifying
a target. Across 293,164,772 births the program found **6,246,980 distinct
action rules** under a broad set of input sequences. Only 35,747 appeared
in any final population. Two raw decision tables counted as the same
rule if all permitted sequences produced the same actions from birth.

One [three-state rule](d2/LOST_RULE.md) arose in 381 populations and
changed decisions in 355, yet disappeared from every final census. It sometimes
passed up a meal after a pause and used that observation to choose the next
food. Among frequently rediscovered lost rules it ranked first by the
number of populations where a carrier's decision actually changed.

New futures alone rarely rescued it. At 4,096 ticks after the original
placement, the edited table left kin in five of 12,192 trials. The parent
copy did in 188. None of the five retained the rule continuously.
Introducing it into a younger version of the same population let the
rule persist in 67 of 7,680 trials across 21 origins. It still performed
worse on average than the parent table. [The alternatives](timing/VANISHED.md)
show why recurrence, persistence and usefulness must be measured separately.

## The same rule appeared twice

In **6000154** the first arrival of one tracker rule was overwritten
before it could act. At tick 40,437, 14,620 ticks later, the same rule
appeared through a different genetic change. On its fourth turn the new
entrant took a good meal that its parent copy would have skipped. Its
line eventually supplied 109 carriers. The [four-turn trace](d2/CENSUS.md)
reconstructs that choice. It cannot attribute all the later survival to
one meal.

Did the second entrant succeed because it arrived at a better time?
In the [controlled replay](timing/TRANSPLANT.md), putting each version
in the same slot with its original body left family in 295 of 1,024 fresh
futures in the earlier crowd and 152 in the later crowd. The early entrant
had an opportunity problem. In the actual history it never got to keep
its place. The later setting was harder once both got a place.

Both genomes make exactly the same choices from birth. They also produce
equivalent offspring after every corresponding legal single-bit change.
Yet in a selected [descendant trace](timing/README.md), two mutations
made a previously unused difference matter. Swapping only bit 34 between
the original genomes exchanged the two descendant family counts, 10 and
22. This result gives a practical rule for future research. Keep the
formula for recognizing behavior and the original genome for studying
what could evolve next.

## What the formulas explain

On the separate W32 recurrent controllers, a delayed test found 824
individuals whose choices could depend on history among 34,215 examined.
A single next-offer comparison would have found 543. The earlier simplest
formula covered 609 of the 824. We now have a [minimum proof](w32/MINIMUM.md)
for every one. Under the specified offer sequences and choice of memory
rows or recurrent input sums, **674 require one quantity, 137 require two
and 13 require three**. There is no remaining width interval in this set.

For individual 168477, let c and e be the values of rows 2 and 4 and x
the current scent. The previous payment p is recoverable from c.

$$p = 48 - 36\,\mathrm{sign}(c)$$

Choose action 5 exactly when $x>p$ and $e>0$. Otherwise choose action 0.
At the specified offer boundaries the full six rows are
$(-p,c+p,c,p,e,p)$. On a start with $c=0$ the initial value is $p=48$.
After the choice the new payment $r$ is 84 for matching the target and
12 otherwise. Write $C$ for clipping to the integers from −1,023 to 1,023.

$$u=c+p-x,\quad v=C(u-C(u-e))$$

$$c'=x-r,\qquad e'=C(p-r-v)$$

The [executable calculation](w32/payment.py) checks that update against the
original six rows on 18,200 transitions among 2,275 reachable states.
Among 27,264 fixed-target comparisons after a binary
payment, changing the scent never changed the current winner. In 388
comparisons it could change a later winner. The earliest distinction
required 14 more offers. A one-step intervention would miss them all.

The result is exact for this individual's specified
post-gap starts and offer alphabet. It gives no universal formula for
intelligence. Encoding many integers in one large number would answer a
different mathematical question.

## Where a choice can fail

Among the four-row births, 1,614,743 changes of rule required a sequence
the environment could never supply. A further 236,240 were displaced
before acting and 1,119,727 had too few observed turns for the shortest
potential distinction. The [independent direct search](d2/EXPRESSION.md)
matches the origin-level counts from the graph census.

The [eight-row study](eight/OPPORTUNITIES.md) compared a fixed set of 68
reference rules across 512 paired origins and 418,878,544 births. Of 1,723
gains, 376 changed a choice in the original entrant's life. Only 11 origins
supplied the gains. The 1,723 observations cannot stand in for that many
independent evolutionary histories.

## What to do next

The next experiment should separate the ability to obtain informative
feedback from the ability to use it. Give matched copies a controlled
feedback opportunity, then compare them with copies that must obtain it
themselves. Hold placement and competition fixed at the start. Preserve
the full parent and child tables, consecutive decisions, random streams
and continuous family membership. Test the same mechanism on independent
origins before considering changes to brain size.

The [batch reader](BATCH.md) reproduces these studies from checked-in CPU
sources. The calculations cover specific artificial environments. They
do not establish general intelligence, self-awareness, lifetime learning,
GPU parity for this reader or formal qualification.
