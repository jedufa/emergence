# Did the four-state advantage come from counting middle offers?

29 December 2026 · [First threshold test](../PLAN.md) · [Two-state benchmark](../bound/PLAN.md)

The best T1 scores found after evolution were 87.5% middle accuracy
in each phase, all extreme choices correct and +17,856 energy, above
the two-state ceiling. One such genotype, 888216714664446246, has an
interpretable rule. Gather positives and skip negatives. Sample the
middle. After a harmful middle harvest, ignore the next three middle
offers and retry. Positive and negative offers do not advance the count.
That makes exactly one mistake per packet of four harmful middle offers.
No explicit boundary signal or time input is needed.

## New evidence before inspecting a second set of tapes

Keep the first sample and the discovery score separate. Identify
every final T1 resident whose behavior matches the simple counter
on all T1 histories under every sequence of middle payoffs, allowing
only a ready-to-sample start. Check by graph exploration. No score
selection. Keep all terminal draws from every original condition
and the rare exact four-state pause trackers as a separate transfer
control. An exact pause tracker never harvests the middle, so this
mechanism cannot itself solve T1. Do not equate compatible table
format with transfer of the earlier learned task.

Obtain new EIMF schedules at origin 10500001, repeats 0–63 for T1,
both polarities. From each sequence of two eight-offer packets in a
phase make a second exposure. Instead of four and four middle offers,
place two in one packet and six in the other, order decided by a fair
coin before any action. Divide remaining opportunities equally between
low and high in each packet. Independently shuffle the resulting cues
in each packet, using seed 10500002 shared within opposite starting
polarities. Keep the two packets in the same regime. Match all signed
totals and time within a phase. This **negative control** leaves each
phase's middle count divisible by four. In a third exposure, move
one middle opportunity per changed boundary between phases, trading
places with a high or low scent, so that the first phase loses one,
the last gains one and the middle phase keeps its total. Use a high
scent for both swaps and the last middle in each preceding phase.
Keep total lifetime opportunities and phase durations fixed. The payoff
follows the regime at the new location. Mark both new tests as
derived modifications, outside the EIMF standard schedules.

Predict equality of every exact counter's energy and accuracy on
the first two exposures. Predict lower energy and fewer correct
middle choices after the boundary shift, including when both changes
are scored together. Compare to the exhaustive two-state ceilings
on each new exposure. A smaller edge over two states or a loss to
the adaptive counting rule limits what can be claimed. Report any
exceptions. These are new histories for fixed genomes, not independent
evolutionary origins.

## Implementation clarification before scoring

An EIMF phase can contain an odd number of packets. Pair consecutive
packets **within** a phase and leave its last unpaired packet at four
middle offers. Shuffle its cues with the same generator. The first
attempt to construct the schedules rejected an inconsistent lifetime
length and stopped before scoring. The phase check now requires
the exact original lengths. The shifted condition starts from
the mixed ordering, preserving its overall counts.
