# Counting food offers survived reordering and lost ground at a shifted boundary

29 December 2026 · [Plan and clarification](PLAN.md) · [Results](results.json) · [New EIMF schedules](offers.txt) · [Earlier panel](../README.md)

A chromosome from the first experiment, 888216714664446246, behaves
as a short counter. In state 0 it gathers the middle and high scents.
A harmful middle meal leads through states 3, 1, 2 and back to 0
on the next three middle offers. It ignores low offers and eats high
offers, which do not advance this count in T1. It samples the fourth
middle offer again. Inherited logic determines how to respond. The
private state depends on the meals actually encountered.

A graph check accepts only exact matches from a ready-to-sample start,
with no tolerance for mistakes on untested sequences. The first
four-state selection under persistent T1 values had 63 exact residents
in two pools. One of the 256 uniform draws matched. With fair changes
there were 5,700 exact residents in 53 pools and 28 matching draws.
These are 29 draws in two parallel conditions with 256 shared starting
IDs. They represent one behavioral solution. None of the 81 earlier
pause specialists can implement it. Those tables always rest on
the middle observation.

## Change the order, then change which offers cross a boundary

The new base tests use 64 new EIMF tapes, each with opposite initial
values. In the mixed control, a pair of packets has either two then
six or six then two middle offers, with time, counts, value changes
and total energy opportunities matched within phases. Finally, one
middle opportunity crosses each phase boundary, trading places with
a high offer. The last two tests are derived interventions.

| Schedule | Counter middle accuracy in changed phases | Counter total net | Best two-state weaker phase | Best two-state total net |
|---|---:|---:|---:|---:|
| New original | 87.5%, 87.5% | 17,050 | 73.63% | 13,027 |
| Rearranged | 87.5%, 87.5% | 17,050 | 76.17% | 14,010 |
| Boundary shifted | 83.50%, 83.33% | 16,026 | 84.44% | 15,601 |

Changing the ordering left the counter unchanged. Shifting the
boundaries cost 1,024 energy and introduced 128 additional mistakes
across the two changed phases. Its energy still exceeded the two-state ceiling,
but the weaker-phase accuracy advantage disappeared. On the first
two tests the same 29 draws exceeded the corresponding two-state
weaker-phase benchmark by ten percentage points and also exceeded
its separate net maximum. No draw did both on the shifted test.

For clarity, the last two phases originally had 1,600 and 1,024 middle
offers, with 1,400 and 896 correct. After the shift the denominators
were 1,600 and 1,152, with 1,336 and 960 correct. The total **number**
correct was unchanged at 2,296. There were 128 additional misses.
The prediction of a lower absolute number correct failed. The
accuracy drop and higher error count survive. Whole-life correct
middle choices fell by 128 with the same number of opportunities.

## Reproduce

From the repository root run python3 -BS -m
examples.research.duet.autopilot.lifetime.d2.colonies.shifts.middle.jitter.study
and compare the report with [results](results.json). The optional
extract argument uses the parent of the verified EIMF package with
a new output path specified by the offers argument. The generator
uses origin 10500001. No controller was reselected on these tapes.
