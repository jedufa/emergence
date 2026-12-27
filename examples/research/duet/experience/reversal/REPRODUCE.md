# Reproduce the sign-switch panel

The [design](PLAN.md), scripts and simulator are frozen at `0b88ad20916d0863b01e37b5f02da43a9684ef94`. Use the later report revision for [audit.py](audit.py), [calendar.cpp](calendar.cpp), [describe.py](describe.py) and [tests](test_reversal.py). The core experiment uses the CPU only. Use Linux with g++ supporting C++20, Python 3.10 or later and NumPy. Pytest is needed only for the tests. No other hardware, service or credentials are required.

## Run or rescore

From the repository root, choose a new output directory. To reproduce the isolated build with a local Git checkout, the commands below extract the frozen inputs to a temporary directory. They leave the checkout unchanged.

```bash
set -eu
P=examples/research/duet/experience/reversal
H=0b88ad20916d0863b01e37b5f02da43a9684ef94
SRC=$(mktemp -d)
OUT="$HOME/w32-reversal"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git archive "$H" examples/research engine/perf/cuda_full_evolution_v2/native | tar -xf - -C "$SRC"
python3 -B "$SRC/$P/study.py" "$OUT" --jobs 2
```

One original source and all of its branches make up a recovery unit. If interrupted, repeat the last command using the same revision and output directory. Completed files are validated before reuse. Use only one active runner per directory. The CSVs carry the full key and schedule. They do not authenticate the input revision. Avoid mixing results across builds or experiments.

The following commands require all 80 numbered files. They regenerate the tables, compare every combined row with the originals, verify orientation from two synthetic energy traces per genotype, follow the transmitted homologs, rebuild all 30 origin-level effects, re-evaluate the intervals using resampling multiplicities and count actual calendar transitions over all sites.

```bash
python3 -B "$SRC/$P/study.py" "$OUT" --read
python3 -B "$P/audit.py" "$OUT" --calendar
python3 -B "$P/describe.py" "$OUT"
python3 -B -m pytest -q "$P/test_reversal.py"
```

The [pilot instructions](PILOT.md) cover the four separate development origins. Pass `--pilot` to both `study.py` and `audit.py` for their complete rehearsal. These commands do not compute inferential intervals on the pilot.

## Output map

| File | Meaning |
| --- | --- |
| `000.csv`–`079.csv` | Raw W and C records. Each file represents one original world and its matched copies. |
| `windows.csv` | W records with names. Each origin has eight source paths with 15 in-place windows and 20 fresh transfers. The phase letter is the climate. An epoch of zero denotes a fresh challenge. |
| `chromosomes.csv` | C records. One row per living individual at the end of each A, AA, AB, ABB and ABA phase. |
| `origin.csv`, `effects.csv` | Thirty assigned differences per origin and paired summaries, respectively. A positive flag requires a positive adjusted lower bound. Read the upper bound to identify negative differences. |
| `timing.csv`, `trajectories.csv` | Per-origin signed scores and crossing times, and mean source trajectories by time window. |
| `calendar.csv` | Physical hazard transitions within each phase, at fixed sites, without conditioning on agent locations. Each site and 32-tick block has five spoiled ticks. No cross-phase transition enters the counts. |
| `ancestry.csv`, `transmission.csv` | Origin-specific and aggregate summaries of physical chromosome histories. |
| `phases.csv`, `transfers.csv` | Phase and fresh challenge means with extinctions retained. Transfer occupancy uses the mean number of decisions per tick. Deaths follow from initial population plus births minus terminal population. |
| `harvest.csv` | Descriptive within-origin comparisons of net harvest per decision for donors evolved in each climate. |
| `crossings.csv` | Time to a second qualifying window. Blank `requires` uses all starts. A named prerequisite requires a qualifying response at the end of that prior phase. The median is conditional on reaching the criterion. |

## Counters and cautions

The compiled loop makes two narrow substitutions in a temporary copy of [cell.hpp](../memory/cell.hpp). It accepts a site calendar through the existing hazard interface and permits paired observation during ongoing mutation. Factual action checks remain in place. The same energy, reproduction, sensor and inheritance code applies throughout. Mutation writes occur during inheritance. At each sampled decision the replay omits the mutation bit while evaluating the action, which must still exactly match the actual action.

* In W rows, `risk` counts observations of spoiled sites at occupied positions. `risky` counts gather attempts at them. `earned` and `lost` are positive and negative intake magnitudes. Other energy payments are outside these counters. `mutations` counts actual circuit allele changes. It excludes native mutation events.
* `checked` counts sampled factual actions. `matched`, `prefer`, `avoid`, `stable` and `absent` give the matched harvest sample and the four possible gather responses. `stable` means gather in both contexts. `absent` means gather in neither. `pairs`, `up`, `down`, `both` and `neither` concern a separate symmetric energy probe. Only the matched harvest probe enters the planned response score. `coded` counts observed comparison channels in that probe. `inexact` records departures from the signed numerical difference.
* The `same` intervention reconstructs the score as if the two known readings were equal, leaving the actual state trajectory intact until actions differ. It does not collect matched decision probes. A blank response for that arm has no measured denominator. The cut controls still evolve alleles at disabled links. A circuit census computed from their genes describes the connections that would be available if the links were enabled.
* In C rows, `copy0` and `copy1` are the 22 signed alleles of each physical chromosome with three added to each digit. Preserve leading zeros. Each `prior` and `side` identify a particular carrier ID and homolog at the immediate phase start. `steps` counts physical transmissions along its surviving path, `edits` sums realized allele changes there. For phase A, all 256 original diploid genomes were zero. To follow an ABA copy through all three phases, look up its AB tag, then that homolog's A tag. Forked branches can reuse numeric IDs. Always include source and path in the lookup.
* `p_to_n`, `n_to_p` and `p_n_p` classify a strand by the signed gather-versus-rest effects of its successive diploid carriers. A chromosome may have changed hundreds of times during descent. These indicators specify endpoint states only. `unchanged` requires no edits on that phase's surviving transmission path. `represented` counts distinct phase-start homologs among the descendants. Average fractions in `transmission.csv` weight each original source equally, with zero for absent denominators.
