# Reproduce the mutation study

The four regimes and 19 comparisons are fixed in the [protocol](PLAN.md) at commit `23a4bd7dd9298d580a8252643b5a1fce9afef268`. Use that revision for the model, runner and scorer. Use Linux with g++ supporting C++20, Python 3.10 or later and NumPy. The experiment is CPU-only. Nothing is uploaded.

## Run

From the repository root, set `REFERENCE` to the archived [moderate panel](../MODERATE.md) and choose a new output directory.

```bash
P=examples/research/duet/experience/erosion
REFERENCE="$HOME/moderate.csv"
OUT="$HOME/w32-erosion"
python3 -B "$P/run.py" "$OUT" --reference "$REFERENCE" --jobs 2
python3 -B "$P/score.py" "$OUT" --reference "$REFERENCE"
```

If the original CSV is unavailable, the following command recreates it first. It takes the original 96 sources through all seven original host arms.

```bash
python3 -B examples/research/duet/experience/moderate.py "$HOME/moderate.csv" --jobs 2
```

An optional rehearsal uses only four older development origins, compiles the original experiment separately and checks the matched rows. It produces descriptive tables only.

```bash
python3 -B "$P/run.py" "$HOME/w32-erosion-pilot" --pilot --jobs 2
python3 -B "$P/score.py" "$HOME/w32-erosion-pilot" --pilot
```

After an interruption, repeat the same run command. One matched origin is the unit of recovery. The runner revalidates existing files and uses atomic rename for complete new origins. Allow only one active runner per output directory. If verification fails, inspect the discrepancy before interpreting any data. The [tests](test_erosion.py) supplied with the report also check that measurement boundaries preserve trajectories and that applicable regimes match the original simulation. Run them with `python3 -B -m pytest -q "$P/test_erosion.py"` in the revision containing the tests.

## Files and denominators

| File | Meaning |
| --- | --- |
| `sources.json` | Input digest, source digests and development flag. |
| `000.csv` through `095.csv` | Per-origin records. Unprefixed rows are archival checks. W records are main trajectory observations and A records are forks. |
| `agreement.csv` | The ten checked rows per origin in the original [moderate](../moderate.py) layout. |
| `windows.csv` | Initial census and ten windows per regime and origin. Each window ends at the scheduled stop or at extinction, whichever comes first. |
| `assays.csv` | Common transfers and mutation pauses. One pair of entry assays per origin, shared by all four regimes. |
| `effects.csv` | The nineteen planned contrasts over all 96 paired origins. Positive means the lower family limit exceeds zero. Negative directions require checking the upper limit. |
| `trajectories.csv` | Regime and time summaries. Population, activity totals and elapsed times average over every start. Individual traits and standardized responses average equally over living worlds. |
| `transfers.csv` | Availability and fresh survival counts, plus mean breeding children over all starts. Missing donors contribute zero. |
| `forks.csv` | Diagnostic splits among origins alive at the checkpoint. `future_alive` is survival of the actual continuation at `follow`. Counts `pause` and `fresh` refer to their respective alternative trajectories. |

In `windows.csv`, `clock` counts host transitions actually completed, including the final transition to extinction. `ticks` counts transitions during just this window. A population extinct before the window keeps the same clock, with zeros for activity and census. `breeders` counts distinct individuals both born and breeding in the window, so measurements cannot be summed to recover a lifetime total. After the first two windows of 1,800 and 5,400 ticks, every main window lasts 3,600 ticks. The final window starts at 32,400.

For a fresh assay, `available` is the number of potential donors at the checkpoint. Use the same host draw for all matching conditions in the same origin. `own` keeps both readings. `flat` duplicates the final reading. `pause` retains the actual host, genomes, agents, memories, age, ecological state and clock and disables both mutation streams. All three are observed for the same duration at a given checkpoint. These are separate copies and never affect the original trajectory. A living donor pool can be small and inbred. A fresh host also changes density, ages, energy reserves, placement and ecological history, so a change in survival after transfer alone has several explanations.

## Read the counters

The raw columns report sums or counts. In the summary files, the following denominators apply.

* `earned` and `lost` give gross positive and negative intake magnitudes. `net_per_action` averages each active world's net harvest per decision. Rest, reproduction payments, metabolic losses and death are outside net harvest.
* `sex` counts agents with negative expressed sex trait. `mature` counts agents holding at least 60 energy. `edges` counts undirected adjacent pairs with opposite sex and both balances eligible at census. Eligibility does not guarantee both will rest, select each other or have free space for a birth. `balance`, `health` and `ages` summarize living agents. `stock`, `waste` and `impact` average per site over all 1,024 sites in living worlds.
* `uptake4` through `uptake7` count expressed intake caps. Actual intake also requires sufficient stock. `wdl` and `jungle` give expressed resistance values. `life` gives the inherited addition to the base age limit. `bias`, `energy_slope`, `food_slope` and `waste_slope` report native policy coefficients for gather minus rest. `network_het`, `native_het` and `trait_het` count loci with unequal inherited copies per living agent, out of 36, 112 and 16 respectively.
* `opposed`, `gain`, `exact` and `aligned` count living individuals with at least one [qualifying hidden unit](../opposed/README.md). These categories require opposed inputs, opposed inputs favoring gather relative to rest after a gain, a sign guarantee for all nonzero changes regardless of recurrent state, and that same guarantee with a gain-oriented gather contrast, respectively.
* `probe_response` averages the difference in gather choices after a rise versus fall across 40 standardized contexts per living agent. `responsive` and `reverse` are shares of agents with positive and negative differences. `live_response` applies a related comparison to sampled decisions after nonempty gathers in the actual environment. `live_tested` counts worlds with eligible observations during the window, even if they later died. The live comparison changes the preceding reading and holds the later reading and prior hidden state fixed. `checked` counts factual reconstructions that had to agree.
* `sampled` is the number of newborns selected for a paired genotype comparison. `before` and `after` are summed standardized score differences for the same child with mutation suppressed and with the regime's actual mutations. `newborn_change` divides after minus before by 40 and by sampled births within each world, then averages over worlds with samples. Positive and negative values represent a change in the response score, independent of whether the offspring later reproduced. Corresponding columns track newly acquired or lost opposed inputs and increases or decreases in the uptake cap. The procedure replays inheritance in a scratch copy. It does not insert a second child.

Empty conditional statistics are blank. Their denominators depend on survival, decisions or births. Use the all-origin results for the assigned interventions and the conditional summaries to investigate mechanisms.
