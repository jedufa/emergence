# A single birth changed which populations survived

On the historical challenge, the population with the original mutation reached tick 72,000 with **420 living agents**. Preventing the edit in just one newborn led to extinction at tick **59,042**. Across 32 additional paired site-risk maps, the original population survived 11 and the edited population survived none.

This is a [retrospective intervention](PLAN.md) on one selected [native-row trajectory](../bias/RESULTS.md). The [genealogy](../roots/README.md) had already identified a particular comparison in a surviving descendant. The repeats vary only the future hazard field. They cannot establish how common such events are among independent evolutionary origins.

## What we changed

The same W32 native seed 3310814471 and constant-feature multiplier 1 applied throughout. The added memory began with zero loci. At completed tick 49,926, child 155667 inherited its second chromosome from the first chromosome of parent 155643. On that copy, address 63 changed from 0 to −1, linking unit 1 into unit 4. The other chromosome lacked that address. Units, addresses and physical copies are indexed from zero in the files.

The [birth observer](edge.cpp) checked the parent, selected copy, mutation draw and resulting allele. In one branch it restored just that zero and re-expressed the newborn before its first decision. All subsequent mutation, inheritance and selection remained free. A sham branch restored zero, immediately put back −1 and re-expressed the same newborn. Both the unmodified and sham runs matched every field of the 32 archived rows, including the restricted-history control. The prevention branch agreed through all 20 complete windows before the mutation window.

The [first-divergence check](divergence.cpp) reconstructed the next decisions on private copies of the updated site state. At tick **49,934**, agent 155667 at site 881 with 66 energy chose rest with the mutation and gather without it. The native world first differed on that same tick. At 49,942 the prevention branch had one extra birth and one extra death. Population counts first diverged at 52,216, with 512 intact and 509 after prevention. Both were full by 57,600. Single-tick observation through 52,800 matched the uninterrupted runs on both native rows, circuit alleles, hidden states and recent inputs.

## Other negative alleles were already present

The preceding tick's population already contained 11 agents with a negative expressed edge at that address. Without the selected mutation, the next retained 0 to −1 edit there appeared at tick 50,504. Fifty-two such edits occurred by 57,600 elsewhere in that branch. The tag on the selected physical locus had disappeared by 50,400. No later retained 0 to −1 edit occurred on that marked lineage.

| At tick 57,600 | Original | Prevented |
| --- | ---: | ---: |
| Living individuals | 512 | 512 |
| Individuals expressing a negative edge | 214 | 6 |
| Physical copies currently equal to −1, all ancestry | 179 | 8 |
| Copies descended from the marked address | 306 | 0 |
| Of those, negative through every transmission | 296 | 0 |
| Paired probes in the final 2,400 ticks | 10,810 | 10,895 |
| Gather only after a gain / only after a loss | 2,396 / 17 | 593 / 195 |

In the intact historical population at 72,000, 793 of 840 chromosome slots retained the marked physical address through descent, across 416 agents. **792 of those copies remained negative at every transmission.** None retained exactly −1 throughout. A −1 to −2 change preserves sign while changing value. At the endpoint 151 marked copies held −1, and 415 individuals expressed a negative edge after combining both copies. These counts distinguish physical ancestry, allele value, continuous sign and diploid expression.

## Conditional survival on fresh maps

At tick 57,600 each branch entered a harder climate at risk 384/1,024. The original population, age structure, reserves, site fields and working state continued separately from each branch. Only the site-risk seed varied among repeats. Means use all 32 fresh maps per branch, including extinctions.

| Outcome during the next 14,400 ticks | Original | Prevented |
| --- | ---: | ---: |
| Surviving maps | 11 | 0 |
| Mean final population | 170.2 | 0 |
| Median ticks lived, capped at 14,400 | 3,933.5 | 1,331.5 |
| Mean breeding children across four windows | 5,700.0 | 335.4 |
| Mean breeding children in the last window | 1,783.7 | 0 |
| Mean total net harvest | 1,334,903 | 89,294 |

The original branch lived longer on 29 maps and less long on three. It produced more breeding children on 30 maps and fewer on two. A breeder is born and becomes a parent in the same 3,600-tick window. Net harvest subtracts spoiled intake from good intake and excludes other costs. Both totals depend on survival time. On the historical site map, retaining only the latest reading at scoring led to extinction after 899 challenge ticks in the intact branch and 647 after prevention.

The historical outcome depended on this particular edit under the exact replay. The edit was insufficient for many new hazard futures, and the same link arose elsewhere. The intervention also changed later births, random draws associated with new identities, site use and selection. Its total effect cannot isolate how much came from the newborn's own action and how much came from transmission to descendants.

## Reproduce or verify

Use Linux with a C++20 g++ and Python 3.10 or later. The [study runner](study.py) uses the standard library. Run from the repository root with a new directory. No GPU is required.

```bash
P=examples/research/duet/experience/edge63
OUT="$HOME/w32-edge63"
python3 -B "$P/study.py" "$OUT" --jobs 2
python3 -B "$P/study.py" "$OUT" --read | cmp - "$OUT/summary.csv"
python3 -B "$P/describe.py" "$OUT"
g++ -std=c++20 -O3 -fno-strict-aliasing -DDUET_UNITS=2 "$P/divergence.cpp" -o "$OUT/divergence"
"$OUT/divergence" > "$OUT/divergence.csv"
python3 -B -m pytest -q "$P/test_edge63.py"
```

The runner checks a fixed SHA-256 digest of the 32 canonical historical rows. With an archived file, append `--bias /path/to/bias.csv` for direct comparison. The panel prepends counters to the historical schema. `original` is the mutation result before intervention and `retained` is the value left in the newborn. Interpret those fields only after `seen` becomes one. The standard point count includes the edit generated before its cancellation. `later` counts newly retained 0 to −1 edits after the target birth. `tag_later` restricts those to the marked ancestry. `tagged` counts descendant physical loci until structural deletion, `unchanged` requires no change in exact value, `continuous` requires unbroken negative sign and `expressed` counts tagged copies in a negative diploid context.

All three tests passed. Repeating the runner reproduced all 352 records and 70 summaries byte for byte.

| Output | SHA-256 |
| --- | --- |
| `panel.csv` | `b937150c9b09f4a154cba82864d47bf5dff08476c3a97d01a32805804580bea7` |
| `summary.csv` | `ede2d35a92ab36138c519a63731d85f9818047f870c811c6ce5c920078bb1151` |
