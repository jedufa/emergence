# Evolved two-tick control in W32

In a fresh test on **128 starting worlds**, populations evolved a response to a past sign while other signs kept arriving. At full exposure, 125 survived for 1,800 ticks. None survived with their recurrent connections cut. After transferring only the inherited circuit coefficients to new populations with ordinary waste clearance, 75 survived. These tests started with zero circuit weights. The model supplies the recurrent architecture, local signs, native forager and ecological problem.

Read the [frozen protocol and work plan](PLAN.md), [independent cleanup comparison](RECOVERY.md) and [results, limitations and next work](RESULTS.md). The [earlier study](../week/README.md) used a timed safety gate and a site check. This study has neither. It is CPU-only. No GPU campaign is required.

## Reproduction

Run from this directory on a little-endian Linux CPU with g++, Python and NumPy. Use a fresh output directory for each run. These experiments compile the W32 serial kernel directly, require assertions and do not load Torch. The native source, compiler and flags belong with the output. The original measurements used g++ 14.2 and Python 3.12 with NumPy 2.3.5. The bundled scripts specify the C++ flags.

```bash
mkdir -p /tmp/w32-timing
python3 confirm.py /tmp/w32-timing/panel --jobs 8 > /tmp/w32-timing/effects.csv
python3 mechanism.py /tmp/w32-timing/mechanism.csv --jobs 8
python3 persist.py /tmp/w32-timing/persistence.csv --jobs 8
python3 persist.py /tmp/w32-timing/rates.csv --scan --jobs 8 > /tmp/w32-timing/rate_effects.csv
python3 wiring.py /tmp/w32-timing/panel /tmp/w32-timing/wiring.csv --jobs 8
python3 tables.py /tmp/w32-timing/panel /tmp/w32-timing/mechanism.csv /tmp/w32-timing/tables --rates /tmp/w32-timing/rates.csv
```

To analyze existing runs, use `python3 confirm.py /tmp/w32-timing/panel --score-only` and `python3 persist.py /tmp/w32-timing/rates.csv --scan --score-only`. For the exploratory search, `python3 screens.py /tmp/w32-timing/screens --jobs 8` replays 13 screens. Add `--only decay ecology` for the final two. All output paths are outside the source tree.

Run `python3 -m pytest -q -o addopts= tests/test_eiel_delay_*.py` from the repository root for the focused checks. No external service, CUDA device or account is used.

## Data guide

Each origin has six source populations. The selected condition has extra waste removal and moderate training risk. Baseline uses ordinary removal. Noise receives uninformative signs during training. Benign has no training spoilage. No_feedback suppresses recurrence. Immediate starts at full exposure. Every source starts with the same native world per origin. These are experiments on the same initial conditions.

| Label in panel.csv | Meaning |
| --- | --- |
| train | End of 3,600 training ticks |
| intact, cut, unrelated, inverted | Same selected starting state followed by 1,800 ticks of full exposure with the indicated intervention |
| mutating, steady, withdraw | Keep circuit mutation on under full exposure, keep the training regime unchanged, or remove extra cleanup at the switch |
| start, late_start, ongoing_start | Fresh founders carrying samples of the early, late or continuously mutating donor coefficients. No recipient ticks have elapsed |
| host_blank | Suppress the early transferred circuit’s action scores in the recipient |
| host, late, ongoing | Recipient after 1,800 ticks with ordinary cleanup, using the corresponding set of donors |
| _cut, _unrelated, _one, _three | Disable feedback, replace clues with unrelated signs, or alter the forecast lead by shifting the observed stream |
| host_clean, late_clean, clean_* | Additional cleanup continues in recipients |
| frozen, frozen_cut | Late recipient with ordinary and circuit mutation disabled, with or without feedback |
| full_signal | Control population given genuinely predictive signals for the last 1,800 source ticks |

The probe fields are signed counts on **fresh founders**. The C++ driver repeats the current probe alongside branch rows. Read them from the three start rows only. Divide by 7,168 for a probability difference. In the tables, positive_good is 1 when the positive sign forecasts good food, −1 for the other convention and 0 for the combined rows. The exact coefficient test checks strict separation of the gather-minus-rest margin across all possible two-unit states and both intervening signs. It is conservative. Other actions can still win. The live controller probes and realized intake counters test different aspects of the behavior.

In wiring.csv each row is one living individual at one observation, with the two inherited haplotypes a and b. Add corresponding entries to obtain expressed coefficients. Matrix r01 is the effect from unit 1 into unit 0. Hidden states are ternary. In the file, exact = 1 means correct separation for that world's polarity, −1 means reversed and 0 means neither. A missing population contributes no living rows. Recover all-start denominators from panel.csv. The replay verifies every recorded population counter against the locked run before exporting that origin.

In the development screens, kind encodes the extra cleanup interval in thousands. The remainder selects ordinary mutation (0), initially unexpressed variation (1 through 5), altered sign prevalence (10), bursts of changes (30, 50, 80 or 120), or one change per matrix in selected transmissions (200). The number of units is two except in w4 and w6. Numerical risk is the probability of spoilage given an unfavorable sign per 1,024 unless it selects a schedule in screen.cpp. The arm is the training policy and mode is the test policy. The three intervention rows from one evolving input reuse training. Do not pool the screens or count the interventions as independent seeds.

In persistence.csv and rates.csv, training and challenge are consecutive windows with counters reset at the boundary. All other arms share the same challenge endpoint per origin. Their after column measures time since that split. The counts for each arm are cumulative over the continuation, including for worlds extinct at the observation. Extra, half, third, fourth and fifth remove one additional unit at intervals of 1, 2, 3, 4 and 5 ticks. Ordinary uses only the native rule. The 64-origin pilot also includes a taper and a feedback cut. In the 80-origin comparison, all rate effects subtract the extra arm. Survival is a fraction. Breeders counts distinct window-born children that reproduced at least once within the same window.
