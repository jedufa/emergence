# Keeping a trace, using it and reaching the decision

[Roadmap D5](../../../../../../../../ROADMAP.md#start-here) ·
[Original birth](../witness/README.md) · [Assembly](README.md) ·
[Origin plan](ORIGIN.md) and [results](origin.json) ·
[Five-site plan](CHANNEL.md) and [results](channel.json)

A recorded digital individual had a child at choice 305. With one
earlier private reading repeated it would have gathered instead.
The striking part of its history is how many **other** controllers
could preserve the information without using it in the same way.

## Same readings, different controllers

All controllers started with empty private states. We replayed the
same input history twice, changing only the reading at update nine.
At choice 305 we tested for any remaining state difference, any
different winner, and the particular strict switch from rest to gather.
The last column also requires every preceding winner to agree with
the recorded actions on both histories.

| Intact controllers from the archive | Tested | Stored a difference | Changed winner | Rest to gather | Also followed the path |
|---|---:|---:|---:|---:|---:|
| Living at challenge entry | 512 | 234 | 9 | 7 | 0 |
| Along both donation paths, including the focal child | 393 | 57 | 11 | 11 | 1 |
| The child's two parents | 2 | 1 | 0 | 0 | 0 |

These sets overlap. There were 484 distinct pairs at entry, with
223 distinct pairs retaining the reading and seven producing the
directed response. On the paths, the first intact controller to
retain a difference was born at tick 12,808. The first to produce
the directed response was born at 56,547, **between** the two late
gather mutations at 56,104 and 56,847. The prediction of a response
before both mutations failed. The prediction of an entry response
passed. The six-row strand of the focal child alone produced the
terminal response. Neither strand alone followed the path.

## What changed on each inherited strand?

We next paired each successive ancestral version with the **final**
other strand. These pairings are conditional tests. They can use a
partner that did not yet exist. Rows are numbered from one. The
addresses below start at zero. Values are expressed in the final
pair before and after the single substitution at that address.

| Strand in final child | Tick of change | Address | Expressed effect | What began continuously with the final partner |
|---|---:|---:|---|---|
| Six rows | 52,841 | 51 | Row four reads itself, 0 to −1 | Retention until choice 305 |
| Six rows | 56,457 | 67 | Row five reads row four, 0 to −1 | Directed response at 305 |
| Six rows | 56,847 | 29 | Row three gather weight, −4 to −3 | Complete action path and response |
| Four rows | 51,191 | 2 | Row one rest weight, 3 to 2 | Directed response at 305 |
| Four rows | 56,104 | 17 | Row two gather weight, 2 to 3 | Complete action path and response |

With the final six-row partner, retention was present from the
four-row path's founder. The directed response was lost and regained
twice. The last gain is shown. On both paths retention preceded the
uninterrupted response, which preceded the uninterrupted full path.
All five changed values persisted along their respective donations.
The two gather substitutions also remained continuous in every
marked entry copy and the earlier hit reported in the assembly study.

## What the five changes do in the final pair

We tested all 32 combinations of the old and new values at these
five addresses, holding everything else fixed.

* **All 32** retained some difference at the last decision.
* **Four** changed winner, all from rest to gather. They required
  the new values at 51, 67 and 2. Either value worked at 17 and 29.
* **One** also matched all earlier actions. It used the five new
  values. At choice 21 each gather reversal adds 96 to the score.
  The two effects add exactly. Either alone crosses the threshold.
  With both reversed the path already diverges at choice 19.

The prediction that restoring 51 and 67 together would erase all
information failed. Row five still differed, but its contribution to
every score was identical. With both changes present, rows four and
five differed and row five alone changed the vote for rest by 192.

We traced why a formerly necessary link had become dispensable for
retention. With 51 restored, retention first reappeared at tick
53,637 when the developing strand grew from four rows to five.
Adding just the new suffix to the preceding version sufficed. Changing
only the shared site at 28 failed. Row five then kept a difference
without changing a final vote. This conditional retention was never
lost over the remaining versions. Later changes made the retained
difference matter for behavior in this case.

The individual had already been selected for a rare, long delay.
After any earlier action differs, continuing the same readings is an
artificial test. These results identify a way that inherited changes
can combine to influence a birth. They cannot establish why those
changes spread, or whether the child or its descendants did better.

## Reproduce

After creating the private working directory and running the
[ancestral reconstruction](README.md#reproduction-and-limits),
use the same directory from the repository root.

```sh
m=examples.research.duet.autopilot.lifetime.retention.parentage.assembly
python3 -BS -m "$m.origin" --work "$work"
python3 -BS -m "$m.channel" --work "$work"
python3 -BS -m unittest "$m.test_origin" "$m.test_channel"
```

The sparse and dense recurrences and scores must agree at each choice.
Every intact joint result is checked against the historical census.
