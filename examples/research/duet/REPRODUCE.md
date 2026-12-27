# Reproduce the W32 two-sign and energy studies

For the new strict transfer, one-reading controls and recorded examples use [the internal memory replay guide](experience/REPLAY.md). The commands below cover the earlier series.

Start at the repository root in Bash. These are CPU experiments using the serial W32 kernel. The study environment used Python 3.12.16, NumPy 2.3.5 and g++ 14.2 on a little-endian host. The scripts run directly from the checkout. The installable repository requires Python 3.14 or newer and its tests were run with Python 3.14.11. Keep assertions enabled. The drivers compile their own C++20 executables.

## Score saved records or regenerate them

Set `ARCHIVE` to the absolute directory containing the extracted `duet/` folder. This setup reads existing CSVs and writes new results elsewhere. Run only the lines for the studies you need. The effects files contain the contrasts, bootstrap intervals and directions across paired origins.

```bash
cd examples/research/duet
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
echo "$out"
mkdir -p "$out/ramp" "$out/level" "$out/timing"
data="$ARCHIVE/duet"
mode=(--score-only)
```

For a **fresh simulation**, replace the last two assignments with the following block before running the study commands. This uses the original seed lists. Most drivers require previously unused output filenames. Choose a new output directory for another run.

```bash
data="$out/data"
mkdir -p "$data/ramp" "$data/level" "$data/timing"
mode=(--jobs 2)
```

### Supplied forecasts

```bash
python3 panel.py "$data/locked.csv" "${mode[@]}" > "$out/effects.csv"
python3 absence.py "$data/absence.csv" "${mode[@]}" > "$out/absence-effects.csv"
python3 spacing.py "$data/spacing.csv" "${mode[@]}" > "$out/spacing-effects.csv"
python3 order.py "$data/order.csv" "${mode[@]}" > "$out/order-effects.csv"
python3 establish.py "$data/establish.csv" "${mode[@]}" > "$out/establish-effects.csv"
python3 recovery.py "$data/recovery.csv" "${mode[@]}" > "$out/recovery-effects.csv"
python3 ramp/compare.py "$data/ramp/confirm.csv" "${mode[@]}" > "$out/ramp/effects.csv"
python3 compare.py "$data/compare.csv" "${mode[@]}" > "$out/compare-effects.csv"
```

The first panel tests [two delays](PLAN.md). The next panels cover [withdrawal and spacing](RETENTION.md), [training order](ORDER.md), [establishment](ESTABLISH.md), [transport](RECOVERY.md), [schedule selection](ramp/RESULTS.md) and [agreement](AGREEMENT.md). The agreement confirmation uses `compare.csv`. The similarly named `agreement.csv` is exploratory.

### Personal energy

```bash
python3 experience/confirm.py "$data/personal.csv" "${mode[@]}" > "$out/personal-effects.csv"
python3 experience/transport.py "$data/conserve.csv" "${mode[@]}" > "$out/conserve-effects.csv"
python3 experience/level/compare.py "$data/level/compare.csv" "${mode[@]}" > "$out/level/effects.csv"
python3 experience/earned.py "$data/earned.csv" "${mode[@]}" > "$out/earned-effects.csv"
python3 experience/pair.py "$data/pair.csv" "${mode[@]}" > "$out/pair-effects.csv"
python3 experience/stationary.py "$data/stationary.csv" "${mode[@]}" > "$out/stationary-effects.csv"
python3 experience/payment.py "$data/pair.csv" "$data/payment.csv" "${mode[@]}" > "$out/payment-effects.csv"
python3 experience/moderate.py "$data/moderate.csv" "${mode[@]}" > "$out/moderate-effects.csv"
```

Study designs cover [signed changes](experience/PLAN.md), [transport](experience/TRANSPORT_PLAN.md), [ending levels](experience/level/PLAN.md), [earned energy](experience/EARNED_PLAN.md), [paired readings](experience/PAIR_PLAN.md), [stationary risk](experience/STATIONARY_PLAN.md), [higher eligibility](experience/PAYMENT_PLAN.md) and [the independent moderate replication](experience/MODERATE_PLAN.md). Payment reuses the 96 origins from `pair.csv` and checks their reference counters in both modes. Keep both inputs in the order shown.

The [timing invasion study](experience/invasion/README.md) has its own command format. For a fresh run first execute `python3 experience/invasion/timing.py run "$data/timing/timing.csv" --jobs 2`. Score the completed panel with

```bash
python3 experience/invasion/timing.py score "$data/timing/timing.csv" > "$out/timing/effects.csv"
python3 experience/invasion/timing.py arms "$data/timing/timing.csv" > "$out/timing/arms.csv"
```

## Tables and action checks

These commands read completed records. Each table exporter creates a new directory. For the optional component table append `--components "$data/parts.csv"` to the first line if available. To generate those components first, run `python3 components.py "$data/locked.csv" "$out/parts.csv"` and use `--components "$out/parts.csv"` instead.

```bash
python3 tables.py "$data/locked.csv" "$out/tables"
python3 tables.py "$data/absence.csv" "$out/retained" --absence
python3 tables.py "$data/spacing.csv" "$out/spaced" --spacing
python3 tables.py "$data/order.csv" "$out/time-tables" --order
python3 tables.py "$data/establish.csv" "$out/established" --establish
python3 tables.py "$data/recovery.csv" "$out/flows" --recovery
python3 retention.py "$data" > "$out/retention-audit.txt"
python3 ramp/audit.py "$data/ramp/confirm.csv" "$out/ramp/effects.csv" "$out/ramp/confirmed_summary.csv"
python3 tallies.py agreement "$data/compare.csv" "$out/comparison"
python3 tallies.py personal "$data/personal.csv" "$out/sensed"
python3 tallies.py conserve "$data/conserve.csv" "$out/conserved"
python3 tallies.py earned "$data/earned.csv" "$out/paid"
python3 tallies.py pair "$data/pair.csv" "$out/paired"
python3 tallies.py stationary "$data/stationary.csv" "$out/exact-stationary"
python3 tallies.py payment "$data/payment.csv" "$out/doubled"
python3 tallies.py moderate "$data/moderate.csv" "$out/replication"
```

For the [live decision audit](LIVE.md), rescore a saved replay in a fresh directory so the generated tables leave the archive unchanged.

```bash
mkdir "$out/live"
cp "$data/live/replay.csv" "$out/live/"
python3 live.py "$data/locked.csv" "$out/live" --score-only
```

To generate the replay, replace all three lines with `python3 live.py "$data/locked.csv" "$out/live" --jobs 2`.

## Discovery and diagnostic runs

These commands simulate the exploratory cases. Their repeated origins must stay separate from the prospective estimates. Components, reserve and taper require the completed main panel. Bridge requires the order panel.

```bash
dev="$out/discovery"
mkdir "$dev"
python3 pilot.py "$dev" initial
python3 pilot.py "$dev" gradual
python3 panel.py "$dev/development.csv" --development
python3 components.py "$dev/development.csv" "$dev/parts-pilot.csv" --development
python3 components.py "$data/locked.csv" "$dev/parts.csv"
python3 reserve.py "$data/locked.csv" "$dev/reserve.csv"
python3 taper.py "$data/locked.csv" "$dev/taper.csv"
python3 longer.py "$dev"
python3 depth.py "$dev/depth.csv"
python3 bridge.py "$data/order.csv" "$dev/bridge.csv"
python3 agreement.py "$dev/agreement.csv"
python3 activation.py "$dev/activation.csv"
python3 pressure.py "$dev/pressure.csv"
python3 pressure.py "$dev/slope.csv" --extend
python3 experience/screen.py "$dev/taste.csv"
python3 experience/ladder.py "$dev/ladder.csv"
python3 experience/eligibility.py "$dev/eligible.csv"
python3 experience/eligibility.py "$dev/expense.csv" --expense
python3 experience/eligibility.py "$dev/split.csv" --split
python3 experience/pair.py "$dev/pair-dev.csv" --development
python3 experience/level/measure.py "$dev/level.csv" --ladder "$dev/ladder.csv"
python3 experience/level/compare.py "$dev/level-probes.csv" --development
python3 experience/level/strict.py "$dev/strict.csv"
python3 experience/level/strict.py "$dev/strict-ramp.csv" --ramp
```

For specialized replays, use the commands and input requirements in each guide.

- [Chromosome and policy bias](bias/README.md), [movement](movement/README.md), [energy ledger](ledger/README.md) and [ecology](ecology/README.md).
- [Selected wiring examples](wiring/README.md), [all-origin reachability](reachable/README.md), [mistimed transfer](anomaly/README.md) and [schedule development](ramp/README.md).
- [Level controls](experience/level/README.md), [strict level ecology](experience/level/STRICT.md), [opposing weights](experience/opposed/README.md), [family transfer parity](experience/parity/README.md) and [first payments](experience/parity/PAYMENTS.md).

## Repository checks

With the repository test environment active, run these from the repository root.

```bash
python3 -m pytest -q -o addopts= tests/test_eiel_duet_*.py
checks=$(mktemp -d)
g++ -std=c++20 -O3 -fno-strict-aliasing examples/research/duet/checks.cpp -o "$checks/duet"
"$checks/duet"
```
