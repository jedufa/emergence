# The first change in action

[Plan](PLAN.md) · [Counts by origin](results.json) · [W32 survival](../README.md)

For most founders the remembered state changed a decision before the
individual received any signed food outcome. The prediction held in all
64 origins of each panel, with no ties. The comparison asks when reading
a different state would first change the winning action at the same
instant. It does not show that learning occurred or caused extinction.

| 1155 panel | Earlier zeros only | Earlier signed outcome | No difference | Before any signed outcome among those differing |
|---|---:|---:|---:|---:|
| D4, field 17090929 | 13,243 | 2,892 | 249 | 82.1% |
| D4, field 18090929 | 13,260 | 2,846 | 278 | 82.3% |
| D4 off, field 17090929 | 13,237 | 2,892 | 255 | 82.1% |

Across 49,152 founder assignments, 39,740 (80.85% of all assignments)
first differed after zero feedback only. No first action differed because
the initial state is already zero. Of 8,630 with previous signed feedback,
7,223 had received positive outcomes only, 1,176 negative only and 231
both signs. Just 862 first differed after two or more signed outcomes.
The remaining 782 founders died without any difference. All original
occupants died by the horizon even in populations sustained by descendants.

This is a measure of **first use**, not a claim that feedback never
mattered. Of the 49,152 founder assignments, 30,372 eventually received
signed outcomes. Among 1,494,204 actual decisions, 986,233 would differ
under a row-zero readout. A controller can respond to cues or a lack of
reward even before any signed harvest. Prevalent early effects alone
cannot tell us if the state helps.

The two first-field panels share the same starting origins. Individuals
also share worlds. These pooled counts describe the assigned cases.
For comparison, active and uninformative each retained six populations
in the second field. From the public terminal rows none of those six
origins overlapped. There was also no overlap for the first field with
D4 on (2 versus 1) or off (2 versus 4). Coincidence is quite possible
with so few survivors. This additional pairing was exploratory.

## What changed

The [public controller](../../../../../../../../../shared/controller.hpp)
computes a second winning action from exactly the same observation and
native policy with the readout row set to zero. This alternate never
enters the world. The physical choice, environment and next state follow
the actual path. The row-zero comparison can change a choice on a blank.
A blank hides the patch marker for a tick. Harvest and signed feedback
are still possible. Of the 13 signed harvests among masked UID 1 histories
in the short public replay, all 13 happened on blanks.

We tracked each starting occupant through its last action, including
fatal actions. If a slot changed hands on that tick the observation still
belongs to the old UID. No descendant entered the founder count. For each
first difference the event's signed consequence is excluded from prior
evidence. Earlier zeros can include refusal or attempted harvest without
stock. Earlier signed harvests include positive and spoiled food. A
founder with no difference remains in the denominator even if it dies.

## How the public replay was linked to ERG

The short CPU projection and three full CUDA projections provide checks
on a separate local public CPU build. We checked all assigned worlds in
order using the digest of the terminal state digests, the scientific
request, births, deaths, mutations, physical and logical ticks, extinction,
survival by arm and discordant pairs against masked. The observer separately
replayed the full active arms with each founder decision checked against
the inherited transition table. Every local midpoint restart and terminal
state had to match the corresponding ordinary local CPU replay.

Public and installed source digests differ. The public checkpoint includes
its source binding. The installed checkpoint and EIMF assessment digests
are outside this equivalence test. For instance, the public short replay's
assessment hash differed. The history counts here come solely from the
public implementation. Terminal agreement cannot establish intermediate
trajectory identity, general parity, or qualification.

## Reproduce

From the repository root with Python and a little-endian Linux CPU, run

```sh
study=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.confidence.timing.native
python3 -BS -m unittest "$study.founders.test_founders"
python3 -BS -m "$study.founders.observe" --gcc14
```

The observation command first replays all four ordinary panels. The
short comparison alone is `python3 -BS -m "$study.public_replay" --gcc14`.
Add `--all-four` to that command for all four ordinary controls without
observation. These are isolated CPU diagnostics using the public shared
runner and one worker. The recorded build used GCC 14.2. Omitting
`--gcc14` uses the project's configured compiler. The public input digest
is pinned and drift stops verification. Nothing is submitted to ERG.
