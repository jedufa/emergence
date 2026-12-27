# Why did some late transfers fail?

All 500 fresh ordinary recipients drawn from living sources reached capacity at tick 200. By tick 600 **none** was at capacity. Only 301 remained alive at tick 1,800. The transfer bottleneck was surviving the decline after the initial boom. An early birth count would have missed it.

Two interventions helped. Removing one extra unit of existing waste every fourth tick raised survival from 78 to 108 out of 128 matched starts. Choosing founders whose network scores strictly separated good from bad signs improved survival compared with choosing only founders who failed that criterion. The advantage over a randomly selected pool of equal genotype richness was uncertain.

## What was held out?

The [original study](../RESULTS.md) yielded 125 living late donors from 128 origins. Only 75 of the original 128 recipients survived. We used those results, the original action probes and the living chromosome census to choose predictors. Every follow-up reused those donors. The new tests evaluate fresh recipient worlds and founder draws. They cannot establish performance on independently evolved donors.

We fixed the [crossed design](PLAN.md) before the new runs, then fixed the [selection intervention](SELECTION.md) after seeing the crossed results and before running that intervention. Both plans were recorded locally. We matched all initial and final population counters in all 128 original late transfers directly from the chromosome census. We used 2 CPU workers. Each reported family interval resamples **origins**, retaining all outcomes of each origin together. Several cells, ticks and individual genomes from one donor are dependent.

## Host sensitivity and the crash

Each donor supplied two new founder draws crossed with two new host seeds. A host change retained the network genotype assigned to each founder ID. A draw change retained the host. Among the 125 living donors, changing host flipped the survival outcome in 34.0% of comparisons. Reassigning donor chromosomes to founders flipped it in 30.8%. The difference of 3.2 percentage points had a family interval of −4.0 to +11.2. These data cannot tell which source of randomness mattered more. Host randomness includes placement, signs, ecology, mutation and demographic events.

| Original host at 1,800 | 0 of 4 new cells lived | 1 | 2 | 3 | 4 | New survival |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Failed, living donor | 14 | 9 | 11 | 9 | 7 | 43.0% |
| Survived | 2 | 11 | 10 | 24 | 28 | 71.7% |

Of 50 original failures with living donors, 36 succeeded at least once on fresh draws and worlds. Neither a single success nor a single failure reliably characterizes the donor.

| Tick | Ordinary cells alive / 500 | Mean population including zeros | Occupied sites without food | Strict fraction of living agents |
| --- | ---: | ---: | ---: | ---: |
| 0 | 500 | 256.0 | 0.0% | 65.0% |
| 200 | 500 | 512.0 | 38.0% | 66.4% |
| 600 | 492 | 126.8 | 49.9% | 91.4% |
| 1,200 | 310 | 217.5 | 49.5% | 98.7% |
| 1,800 | 301 | 216.1 | 47.7% | 99.3% |

The last two columns pool occupied sites or living agents. They reflect selection both within and between populations. Most extinctions occurred between ticks 600 and 1,200. Changes in composition alone cannot explain causality.

On the first fresh host and first founder draw, all 128 origins including three blank transfers contributed to these paired comparisons. Both treatments started from the same state as ordinary cleanup. The denominator for the trajectory above is different because that table concerns the four cells of the 125 living donors.

| Treatment | Alive / 128 | Gained / lost vs ordinary | Mean breeding children | Survival change, family interval |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 78 | — | 4,062 | Reference |
| Extra removal every fourth tick | 108 | 34 / 4 | 6,610 | +23.4 pp [+12.5, +35.2] |
| Native mutation off | 83 | 20 / 15 | 4,233 | +3.9 pp [−7.8, +15.6] |

At tick 200, among those first cells with living donors, the extra removal arm averaged 67.9 waste per occupied site versus 87.8 under ordinary rules. Empty food sites fell from 38.0% to 29.1%. By tick 600 the mean number alive was 403 versus 134. Changing recovery softened the crash. The intervention also changes the native waste feature, so this test alone cannot separate resource recovery from sensing.

## Which donor features predicted survival?

Strict separation means that the inherited circuit's gather-minus-rest adjustment distinguishes the favorable sign two ticks ago across **all** initial unit states and newer signs. It does not guarantee that gathering wins the full action competition. AUC gives credit for ranking a successful recipient's donor above a failed recipient's donor, with half credit for ties. We compare different donors, averaging across recipient cells. A value of 0.5 corresponds to chance.

| Predictor, higher ranked first | Original host AUC | Fresh AUC |
| --- | ---: | ---: |
| Strict fraction among living donors' agents | .710 | .793 |
| Combined strict and net harvest ranks | .729 | .754 |
| Two-tick action response minus strongest absolute adjacent response | .669 | .744 |
| Two-tick action response | .655 | .740 |
| Donor challenge harvest minus loss | .694 | .659 |
| Donor challenge breeding children | .423 | .426 |

The planned combined score reached .754 [.681, .823] and **underperformed** strict fraction alone by .038 [difference −.075, −.003]. The strict fraction's fresh AUC was .826 and .744 in the two sign conventions. From lowest to highest fifth of strict fraction, 21, 48, 66, 75 and 91 of 100 new cells survived. Simple exploratory summaries were weak. Mean absolute cross-connection strength scored .512, self-connection strength .470 and allele heterozygosity .530. A connection can be necessary without its magnitude being predictive.

## Selecting founder genotypes

On a third fresh host per donor, 70 of 128 ordinary census draws survived. Three extinct donors and three donors lacking a strictly correct circuit had no within-origin comparison. On the other 122 origins we matched the number of unique unordered diploid genotypes available in each pool and matched their founder sampling multiplicities. Genotypes retained all linked circuit properties. This tests the selection rule as a whole.

| Pool | Alive / 122 | Mean breeding children |
| --- | ---: | ---: |
| All founders strictly correct | 76 | 4,291 |
| All founders outside the strict class | 20 | 1,942 |
| Matched richness, unrestricted | 62 | 3,596 |
| Original frequency-weighted census | 70 | 4,005 |

* Strict versus other improved survival by 45.9 pp [+32.8, +58.2], with 62 gains, 54 ties and 6 losses. Breeding children increased by 2,349 [1,780, 2,901], with 103 gains and 19 losses.
* Strict versus unrestricted matched richness improved observed survival by 11.5 pp [−3.3, +26.2], with 35 gains, 66 ties and 21 losses. The interval includes zero. We cannot recommend filtering every donor down to the strictly correct class.
* Network mutation was disabled, yet 119 of 122 populations started outside the strict class contained strictly correct circuits at tick 200. Pairing inherited chromosomes can reconstitute the phenotype. Conversely, 46 of 122 strict-only starts died. In origin 450218927 the other-only arm had 50 strict agents at tick 200 and zero at ticks 600, 1,200 and 1,800. It ended with 456 living agents and 6,942 breeding children. Intermediate observations cannot rule out transient reappearance.

The most useful next comparison would match founders on strict fraction and vary how often their offspring retain that property under chromosome segregation. Test this on new donors with both ordinary and improved waste recovery. Score establishment after the population decline, together with actual harvesting and reproduction.

## Reproduction

From the repository root, use g++ with C++20 and Python with NumPy. The recorded run used g++ 14.2.0, Python 3.14.11 and NumPy 2.3.5. Supply the original panel directory and wiring CSV generated by [the delay workflow](../README.md). Pick a new output directory. The scripts use at most two concurrent simulation processes.

```bash
PANEL=/path/to/locked-panel
WIRING=/path/to/wiring.csv
OUT="$HOME/w32-portability"
P=examples/research/delay/portability
python3 "$P/experiment.py" "$PANEL" "$WIRING" "$OUT"
python3 "$P/analysis.py" "$PANEL" "$WIRING" "$OUT"
python3 "$P/selection.py" "$PANEL" "$WIRING" "$OUT/selection.csv"
python3 "$P/selection.py" "$PANEL" "$WIRING" "$OUT/selection.csv" --score-only
python3 -m pytest -q "$P/test_portability.py"
```

The two outputs hold 896 and 494 recipient trajectories, each recorded at five observations. They contain 4,480 and 2,470 data rows respectively. The selection output also identifies the ordered pool by its SHA-256 digest. The following SHA-256 values permit comparison against the original data files.

| File | SHA-256 |
| --- | --- |
| panel.csv | `1e12a6c504b4d73eb01e8bcb468fa480d9e6dc207a9bd22d1e1ac3ce9b1dc12b` |
| wiring.csv | `ac4d080bc8e321067f56d3529c4de5f546c3e903d98a4252113fb0c4072f954e` |
| recipients.csv | `e1f390c950f9d47e36844c4956a5de1c58e6c3a4d81bb7b3e9e62ac412059386` |
| selection.csv | `22a65326e880e288d6f0f9e61ed244043d16985e2d5c1be0de3a4985ba7cdb84` |
