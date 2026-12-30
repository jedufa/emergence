# Why did the frequently rediscovered rule disappear?

[Selection and design](LOST_PLAN.md) · [Exact three-state formula](../d2/LOST_RULE.md) ·
[Intervention](vanished.cpp) · [Paired analysis](vanished.py)

The [unrestricted search over action rules](../d2/CENSUS.md) found a rule
that can be described in three states. It normally prefers one of two foods.
After a particular pause it skips an offer and uses its identity to set the
next preference. It changed a real decision in 355 populations. No carriers remained
in any population at the final census at tick 65,536. Here "cutoff" always
means that final census. Comparing the archived genome histograms with the
same action graph found 35 carriers across 19 populations at tick 4,096
and 11 carriers across nine at tick 16,384. For example, serial 46965
in 6000237 was alive at the second snapshot.

This was the first entry in
the ranked list of recurring, behaviorally active rules absent in founders
and at all final censuses. Selecting a striking historical failure makes every
comparison here exploratory.

## Could a different future have saved it?

We replayed all 1,536 four-row populations and matched the three archived
censuses in each. A direct search for this rule independently recovered
all 381 first gains from the minimized graph census. Their population IDs,
tables, birth serials and ticks matched. The first entrants were 380 distinct
genetic encodings. We used one first gain per origin, whether or not its
own decisions changed. None of these 381 first arrivals was erased during
placement. Later gains of the same rule did include immediate losses.

Starting at the actual birth, we preserved the placement queue and changed
only the continuation streams, matched across the child's table, the
parent's table and a silent edit. Each origin contributed 32 comparisons.

- At 512 ticks the edited line still had family in 820 of 12,192 trials.
  The parent copy did in 1,581. In 692 edited trials the same rule was
  still carried along an uninterrupted path.
- At 4,096 ticks, edited kin remained in **5 trials**, compared with **188**
  for the parent. None of those five retained a continuous line with the
  original rule. This is a difference of −1.50 percentage points in family
  presence. Many redraws of the future still gave this edit poor prospects.
- Counting only relatives would have missed that the rule itself had
  disappeared. A zero in this finite trial set leaves rarer possibilities open.

## Could a different arrival time have saved it?

For 240 origins the first gain came after tick 4,096 and the population was
alive at both tick 4,096 and tick 65,536. We placed the same newborn into
its own developing population at each of those two times. Both trials use
the same physical slot and 32 matched futures. The time comparison also
changes who occupies the slot, the surrounding competition and ancestry.

At 4,096 ticks after introducing the entrant into the younger background,
**67 of 7,680 trials** still carried the rule continuously. They came from
**21 of the 240 origins**. In the older backgrounds none did. This establishes
a route to persistence over a specified horizon in a different setting.
It does not establish that the rule outperformed its parent there.

In fact the edited table left any family in 591 young trials, against 908
for the parent. The older setting yielded zero against seven. Consider the
first positive young example in pool order, selected after looking at the
results. Serial 28759 of pool 6000161 was originally born at tick 13,799.
After the earlier introduction the rule persisted on tapes 12, 16 and 20.
Yet both edited and parent tables retained family on 13 of 32 tapes.
This is why the instrument keeps persistence, kin and incremental benefit
separate. A rule can persist under other circumstances and still be worse
on average than the behavior it replaced.

## Reproduce

From the repository root, with `work` set to an existing external directory,
use the two commands below. The first returns the formula and a lower bound
on its rows. The second reconstructs history and then makes detached forks.

```sh
python3 -BS -m examples.research.duet.eimf retrospect lost
python3 -BS -m examples.research.duet.eimf retrospect vanished --jobs 2 --details > "$work/vanished.json"
```

Each detailed gain record has 32 rows for the original placement. For a
matched timing case, the next 32 are young and the last 32 mature. Each
row stores the edited, parent and silent arms in that order. Each arm has
counts of kin, uninterrupted rule carriers and entrant survival at 512
and 4,096 ticks. The same receipt includes the [mutation accessibility
audit](../d2/LOST_RULE.md) as a separate diagnostic.
