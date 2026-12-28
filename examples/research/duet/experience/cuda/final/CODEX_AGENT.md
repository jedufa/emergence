# Reproduce the Duet GPU comparison

The measured configuration is `vector4` at K=64 with a 2,304 MiB explicit memory cap on a 6 GiB GTX 1660 Ti. See [the results](README.md) and [the comparison protocol](BENCH.md). The experiment is separate from the production runner.

## Prepare a clean checkout

From a local clone of `jedufa/emergence` with that repository as `origin`, use a fresh worktree. Leave the production checkout, service, inputs, outputs, GPU settings and permissions unchanged. If a campaign is running, perform only these preparation checks.

```bash
set -euo pipefail
git fetch origin refs/heads/codex/duet-final-optimization
rev=$(git rev-parse --verify 'FETCH_HEAD^{commit}')
run=$(mktemp -d "$HOME/duet-final-XXXXXXXX")
git worktree add --detach "$run/source" "$rev"
cd "$run/source"
git rev-parse HEAD | tee "$run/source-commit.txt"
d=examples/research/duet/experience/cuda
python3 -BS "$d/final/test_bench.py"
python3 -BS "$d/final/review/test_scorecard.py"
python3 -BS "$d/diagnostics/test_diagnose.py"
```

These tests use saved rows and synthetic instrumentation. No simulator runs during preparation.

## Repeat the comparison on an idle GPU

Check GPU availability, disk, the existing CUDA toolkit and the host compiler. The measured setup used CUDA 12.4 and GCC 13. Set `DUET_CAMPAIGN_ROOT` to the verified production directory containing `status.json` or its immediate parent. Use the same shell and worktree as above. The launcher requires a paused or completed campaign and checks the device before running. Never pause or resume a campaign for this test.

```bash
: "${DUET_CAMPAIGN_ROOT:?Set the verified production directory}"
export CXX=g++-13
python3 -BS "$d/final/bench.py" --out "$run/results" \
    --campaign-root "$DUET_CAMPAIGN_ROOT" --fresh-baseline --confirm --profile \
    2>&1 | tee "$run/operator.log"
python3 -BS "$d/final/review/scorecard.py" "$run/results/diagnostic_return.zip" \
    | tee "$run/SCORECARD.md"
```

Retain the complete run directory locally, including failures. Do not retry with a different expected hash, drop rows or reduce the panel on failure. A counter permission error can leave the timing comparison valid. Report achieved occupancy as unknown in that case.

## Isolate a movement regression

If the first forward control diverges, preserve the failed run. With the same GPU still idle and the same binaries available, compare the earliest one-tick output in a fresh directory. This is a separate diagnostic and does not replace any benchmark control.

```bash
probe=$(mktemp -d "$run/terrain-XXXXXXXX")
printf '%s\n' '3950000034 0 0 0 3950000034 1 1' > "$probe/plan.txt"
for name in baseline compact vector4
do
    DUET_STREAM_BUDGET_MIB=128 "$run/results/build/$name/duet-gpu" --k 1 \
        < "$probe/plan.txt" > "$probe/$name.txt"
    test -s "$probe/$name.txt"
    cmp "$probe/baseline.txt" "$probe/$name.txt"
done
```

The full first control uses 2,417 development ticks and 257 challenge ticks. Baseline extinction occurs at tick 830. Report any mismatch before interpreting throughput.
