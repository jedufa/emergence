# One inherited circuit, one changed choice

This is a selected illustration from the [growth experiment](../growth/PLAN.md).
The first two alternating/grow worlds in archive order died. The third, seed
2118258660, ended with 473 agents alive at tick 72,000. We selected the latest
audited choice in the last hard window by an agent still alive at the end,
breaking ties by lowest UID. We required a full width of recorded history, a
matched positive harvest two ticks earlier, a switch away from gathering under
the opposite input and a positive factual harvest now. This deliberately
selects a success. The window had 15,230 matched probes, of which 11,951
favored gathering after a gain. Probes share agents, families and sites.

## Replay from a clean checkout

Use Python 3.10+ and g++ with C++20. No external data or GPU is needed.
Choose a new output directory.

```sh
d=examples/research/duet/experience/lineage
python3 -B "$d/replay.py" /tmp/w32-lineage
python3 -B "$d/test_lineage.py"
```

[trace.cpp](trace.cpp) uses the frozen growth code and its observation hooks.
It reconstructs the upcoming shadow decision on a private row after waste
exchange and site updates. It verifies the realized intake on the same UID.
The normal study checks shadow actions against actual actions. Only the
24 source and four intact hard windows run. All 28 counter rows matched the
original archive at commit `79735ed4f9df50d4570d135b936c52557fc84024`.
[replay.py](replay.py) checks their SHA-256, both physical paths and the
[witness](witness.json). Pass `--archive /path/to/fresh.csv` for direct
comparison and `--growth /path/to/growth` to use a separate frozen checkout.

## Following the actual chromosomes

The first world-wide extension was UID 270 at tick 12, from parent 131.
Both copies of the illustrated agent trace back to **founder 255, copy 1**.
On their shared path UID 7774 added a blank second unit at tick 3,154.
UID 8910 added the third at 3,667. Its first nonzero input allele arrived
at 4,319 in UID 10113. Those events alone do not establish a working circuit.

| Copy in UID 212892 | Parent and donor copy | Transmissions | Additions | Deletions | Point edits | Final width |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 211682, copy 0 | 487 | 14 | 10 | 273 | 5 |
| 1 | 212821, copy 1 | 493 | 13 | 11 | 238 | 3 |

The paths share 415 transmissions through UID 177397, copy 1, at tick
60,936. Counts include that prefix on both rows. These are two physical
memory chromosomes. They omit the wider mating pedigree, native genome
ancestry and environments that made their transmission possible.

`paths.csv` records each birth and all its retained loci. `transmissions.csv`
adds verified size changes and actual point edits as `address:before>after`,
including edits discarded by deletion. Step 0 denotes the founder. The
child's copy 0 comes from event parent A, copy 1 from B. A and B have no
fixed sex. `negative` records each UID's expressed mating trait sign bit.
`donor` is the chosen homolog of `parent` and `other` is the co-parent.
The [Python oracle](../crosscheck/test_diploid_oracle.py) supplies independent
counter draws and semantic locus labels for checking each transmission.

## Why UID 212892 gathered

Born at 71,620, this agent had 377 completed readings at tick 71,998 on
site 322. Its last five balances were **156, 161, 161, 166, 166**. A gain of
6 less one maintenance unit took 161 to 166. To represent losing 6 instead,
replace only the middle 161 by 173. The latest two inputs, native features,
action key and chromosome pair stay fixed. This is a one-decision
perturbation. It need not describe a feasible alternative lifetime.

For input x and previous state h, the first three new values are
−x, −x − h₀ and x + h₀ + h₁. No clipping occurred. Unit 2 therefore
computes the second difference, **166 − 2 × 166 + 161 = −5**, or **+7**
after replacement. Only this unit changes sign. Its idle and gather
weights are 6 and −5. The sign change times gain 96 adds 1,152 to idle
and subtracts 960 from gather.

| Action | Native | Actual adjustment | Actual total | Changed adjustment | Changed total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Idle | 518 | −672 | −154 | 480 | **998** |
| Gather | −586 | 576 | **−10** | −384 | −970 |

Both are unique winners across all seven actions. The real gather earned
6 gross and ended at 171. `decision.json` contains the evidence and
`explanation.json` gives the five-unit circuit, both reconstructed state
sequences and all totals. The choice demonstrates an effect of an older
balance here. It cannot establish that every unit, particular ancestor
or resize was necessary for survival.
