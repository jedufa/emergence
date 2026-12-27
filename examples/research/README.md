# Controlled comparisons in development

This directory contains research controls and executable checks. Pin the full source, registry, build, request, RNG subjects, placement and reducer version for each comparison. Rebuild the native owners, CUDA extensions and compact reducer. Historical binaries and qualification do not carry over. Use the original commit for historical replay. These changes do not revise old results.

## W32

Start with [the internal memory experiments](duet/README.md) for the latest CPU results, [decision log](duet/experience/LOG.md) and [reproduction guide](duet/REPRODUCE.md). For an existing pinned GPU campaign see the [read-only snapshot](week/SNAPSHOT.md) and [paired crossover analysis](week/EXTENSION.md).

See the [CPU two-tick study](delay/README.md) for experiments in which the circuit receives no risk clock, remembered site or gather veto. The [results](delay/RESULTS.md) include transfer to fresh populations, connection removal and a 12,600-tick stress test.

See the [one-command W32 GPU study](week/README.md), its [work plan](week/PLAN.md) and [CPU findings](week/ACHIEVEMENTS.md) for the delayed-warning experiments.

The seven original bits remain the default. The native initializer now finishes clearing memory before publishing its header. Movement expenditure follows the occupied site after movement resolves, including blocked attempts. Movement counters can therefore change even where state transitions agree. They include the movement charge only, excluding ordinary upkeep.

Each optional control changes one mechanism. They are available in the generic native science world table and use the existing 22 fields. The older mutation-only scalar receipt remains restricted. The serial diagnostic uses a fixed fee of 30. A direct science table can set a different fee.

| Control | Effect when enabled |
| --- | --- |
| `reproduction.balanced_transfer.enabled` | Each partner must be able to pay. The child receives twice the fee, which must be 1 through 16,383. Selection pressure still sets the other eligibility threshold. |
| `inheritance.whole_copy.enabled` | With `recombination.enabled` false, draw one intact copy from each parent. Leaving both off reproduces the fixed first-copy rule. |
| `environment.jungle.symmetric.enabled` | Use 1/8 for each direction of change. Retain the original boundaries and damage law. |
| `policy.random_ties.enabled` | Break equal maximum scores by reservoir sampling with separate counter addresses. |

In compact evidence, `recombination_birth_count` counts births with a choice field. To measure changes between parental copies, inspect adjacent block choices and the active law. A nonzero pattern can represent an intact copy. A change of choice need not change an allele.

The registry adds `native-forager-24-margin-32-v1`, `native-forager-32-margin-32-v1` and `native-forager-32-margin-0-v1`. The middle founder gathers below 32 energy and otherwise rests under original tie handling. The last removes the margin protecting against movement and attack. Compare them on matched seeds and check actual behavior before interpreting selection. A deterministic random profile assigned to 256 slots still supplies one initial policy. Sex locus 0 is retained for registered profiles.

Use `initialization.spatial_placement_profile = "w32_uniform_sites_mt19937_v1"` to scatter agents across sites with the founder seed, matching the study's Fisher–Yates draw order. Earlier profiles shuffle founder identities across the initializer's occupied slots. Keep each agent's UID distinct from its slot. Preserve the logical random subject when comparing CPU and GPU. Bind physical IDs separately.

Run `python examples/research/selection_window_design.py` to audit the historical selection-window example. A mutation step has no effect when mutation is off. Zero pressure after a zero baseline has no onset effect. The 1,024 rows give 696 distinct nominal schedules including seed and eight seed blocks. A different physical RNG subject can still change a trajectory. Use seed blocks for inference and allocate redundant treatments to independent repeats in new requests.

Run `python -m pytest -q tests/test_eiel_w32_research_controls.py` for executable fixtures. The C++20 adapter compiles the serial body of the CUDA source with host integer intrinsics and staged initialization. It checks row bytes at frontiers 0 and 5,000. It does not test parallel ordering, device execution, sparse transport or checkpoint restore. Serial study interventions are excluded from the CUDA dispatch ABI.

## Other engines and measurement

* Ordinary generations share scoring and turnover rules, including the drive penalty. `turnover_on_overflow=False` selects cap-only timing. `offspring_fitness_weight=0` removes the explicit offspring score in ordinary selection. Neither option restores the previous scoring implementation. With behavior logging enabled inspect actual contributors in `turnover.jsonl`. Check preview scores against realized events.
* The WDL memory assay distinguishes normal operation, reset with upkeep and full ablation. Check measured reset counts and charges. Record visibility and the scheduled hazard independently. A visible cue is not evidence that an agent uses memory.
* For Workhorse indexed continuation see [scientific_control.py](../../engine/perf/cuda_full_evolution_v2/workhorse/scientific_control.py). Enable `--research-effects mutation_target delayed_charge fractional_growth` to isolate target sampling, carry fractional damage and test fractional resource growth. The resource multiplier is an experimental parameter. Compare depletion, empty gathers, damage and reproductive outcomes at matched exposure. The original adaptive expedition runner retains V1.
* New science requests use `exact_tracked_genotype_state_id_v2` for signed diploid trait projections. Rebuild the native reducer. Keep V1 for existing literal identities and unversioned bundles. Report census presence, age survival with incomplete follow-up and unique population totals separately. Mixed ancestry is not direct evidence of retained behavior. Evaluate current actions on common states. Classification requiring independent cause or strategy evidence must stay unresolved when those observations are missing.

## Does a warning improve ordinary gathering?

Run in a new output directory with a C++20 compiler and the CPU research dependencies. The optional job count controls concurrent processes. Save the contrasts outside the output directory so the runner can require a fresh directory.

```bash
python examples/research/run_patch_memory.py --jobs 4 /tmp/w32-patch-run > /tmp/contrasts.csv
python examples/research/run_patch_memory.py --score-only /tmp/w32-patch-run
```

All panels use the serial W32 study setup, subject 1, scattered founders, gather below 32, margin 32, normal mutation and recombination, balanced transfers, an eligibility floor of 30 and otherwise the historical laws. Each origin evolves once for 5,000 ticks or to extinction. We copy that state for each intervention and follow it for up to another 2,500 ticks. We count post-switch births, and separately the number of unique post-switch children subsequently named as parents during the same window. Late births have less follow-up. Every arm retains extinct starts. No charge is attached to memory.

Each episode has a fresh fair sign at every site and a shared delay of 2–5 ticks. On warning, a site records its observer UID and sign. During a risky period, gathering still depletes actual food. On a spoiled site the actual uptake amount is debited instead of credited. The only possible policy intervention is to remove gather from the existing action competition. There is no separate answer or reward for correctness. All assisted controllers know the risk window. The clock baseline has exact timing. Match requires the same UID at the same site at warning and readout. A returning agent still qualifies. No cue transfers to offspring or replacements.

| Treatment | Rule during risk |
| --- | --- |
| ordinary | Original policy |
| clock | Veto gathering everywhere |
| skip | Veto for matching agents regardless of sign |
| informed | Veto if a matching warning said spoiled |
| independent | Same readout using a separate fair sign |
| reversed | Same readout using the opposite sign |
| cautious | Veto unless a matching warning said good |
| cautious_noise | Same fallback using the independent sign |

The first six rules give the fixed panel, 64 origins starting at 50000017 with stride 1013. The second panel asks whether a rare modifier spreads among skip residents. It uses 128 different origins starting at 61000021 with stride 1031. Randomly chosen agents, one per 16 rounded up, receive one copy at the switch. Any carrier expresses the supplied rule. One of each parent's two copies transmits independently to the child. The marker has no mutation and is keyed by UID. The skip arm is a neutral marker. Ordinary, informed, reversed and independent rules apply only to carriers. Frequency uses living copies divided by twice the current population, zero after extinction. Separate frequency, retention, whole-population survival and births. An override allows a decision and need not change it.

The windows panel varies risk duration across 1, 4 and 8 ticks using 64 further origins starting at 73000019 with stride 1021. The sign persists for that window. A fresh announcement occurs the tick after it ends. The clock, skip, ordinary, informed and independent arms were followed by two cautious controls after inspecting early runs. This is exploratory. Paired arms within a duration have the same externally scheduled weather. Different durations also change the timetable of later announcements.

The challenge follows the windows study with 128 fresh origins starting at 87000023 with stride 1049. It tests a rare cautious modifier against residents using the clock rule during eight-tick windows. The neutral marker uses the same clock policy. The third arm uses a cautious modifier with independent signs. The primary comparison is final allele frequency against the neutral marker across all 128 starts. The earlier mixed panel has different residents and timing. Do not pool them.

Contrasts use 20,000 percentile bootstrap draws of entire origins, seed 88888, including ties. Inspect both all-start and switch-eligible estimates. Intervals are descriptive and unadjusted for multiple comparisons. These are supplied policies and a supplied marker. No recurrent architecture or warning rule evolves from scratch in this assay.

## Separate prospective GPU design

`python examples/research/confirmation_panel.py` prints a 1,024-row manifest for the separate delayed-response replication. The earlier origin series beginning at 23000011 is retired because some seeds were used in timing tests. The new origin series and its transfers are reserved. Do not use them for development, benchmarks, configuration selection or the gathering assay. Generating the manifest runs no worlds.
