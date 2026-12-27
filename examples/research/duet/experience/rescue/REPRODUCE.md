# Reproduce the live interventions

Use the model, [protocol](PLAN.md) and scripts at revision `299c713139130921368c95886ba073ac94bf4136`. The inputs are `agreement.csv` and `assays.csv` from the [mutation study](../erosion/REPRODUCE.md). Its model, runner and scorer are unchanged in this revision. From the repository root, use Linux with g++ supporting C++20, Python 3.10 or later and NumPy.

## Run or rescore

Choose a fresh output directory for the intervention run. The two jobs run on CPUs. The commands below assume the mutation study outputs are in `$HOME/w32-erosion`.

```bash
P=examples/research/duet/experience
E="$HOME/w32-erosion"
OUT="$HOME/w32-rescue"
python3 -B "$P/rescue/rescue.py" "$OUT" --erosion "$E" --jobs 2
```

To validate and regenerate the summaries from the numbered files alone, use the same directories with `--read`. This replaces the output tables without simulating any worlds.

```bash
python3 -B "$P/rescue/rescue.py" "$OUT" --erosion "$E" --read
```

For a rehearsal, supply a four-origin erosion pilot and add `--pilot`. This mode uses only the older development keys and omits the inferential table. The synthetic and validation [tests](test_rescue.py) use pytest and compile a C++ intervention check.

```bash
python3 -B "$P/rescue/rescue.py" "$HOME/w32-rescue-pilot" --erosion "$HOME/w32-erosion-pilot" --pilot --jobs 2
python3 -B -m pytest -q "$P/rescue/test_rescue.py"
```

## Audit the outputs

* `000.csv` through `095.csv` contain the six training records, the 1,800-tick host record and ten R records per origin. All seven original records must match their inputs. The unchanged branch must also agree with the 13 outcome counters of the earlier in-place pause.
* `panel.csv` collects the 960 R records without the leading marker. Immediate counts describe the world **after** applying the intervention. A previously extinct population has zeroes for all counters, including site totals.
* `summary.csv` reports the number of available and surviving origins. `recovered` counts prior failures of the unchanged branch that survive this intervention. `lost` counts prior survivors that fail. Means use all 96 starts. `harvest_loss` distinguishes the average negative intake magnitude from the count of lost populations.
* `effects.csv` gives 20 paired differences in the order of the [plan](PLAN.md). Survival uses 0 or 1. Multiply by 100 for percentage points. For a decline check whether `upper_family` is below zero. The `positive` flag only checks the opposite direction.

In the panel, `edges` counts undirected adjacent pairs. `opposite` counts those with opposite mating types. `ready` further requires both to hold at least 60 energy. `eligible_neighbor` counts individuals incident to at least one such edge. Readiness alone does not ensure a successful birth. `total` is the sum of individual reserves. `resources`, `waste`, `impact` and `pending` are site totals. `occupied_stock` and `occupied_waste` restrict the sum to sites holding individuals. `hazards` counts occupied sites at risk on the first tick of the continuation.

Columns with the prefix `early_` cover the first 128 ticks of the 5,400-tick continuation. Both runs begin from copies of the same intervened world. Do not add their counters. `breeders` counts unique individuals born and then reproducing in the observation window. `earned` and `lost` are positive and negative harvest magnitudes. Other energy payments and losses are outside these counters.
