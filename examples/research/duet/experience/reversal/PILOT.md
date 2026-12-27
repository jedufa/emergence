# Choosing the shared risk

These CPU rehearsals used four development pairs already studied elsewhere, source `1050000013 + 2111*i` and recipient `1060000019 + 2179*i` for i from 0 to 3. None belongs to the fresh panel. We inspected these outcomes to choose the calendar and phase length. No inference uses them.

## Viability with only a current reading

The `viable` grid tried four rates of spoilage with all state links disconnected from the start. The `gap` grid filled the interval between four and six. Each entry counts worlds alive at 11,520 ticks and worlds producing at least one breeding child during the last 3,840 ticks. Each rate and schedule started again from the same four initial conditions.

| Spoiled per 32 | A alive | A breeding | B alive | B breeding |
| --- | ---: | ---: | ---: | ---: |
| 4 | 4 | 4 | 4 | 4 |
| 5 | 4 | 4 | 4 | 4 |
| 6 | 0 | 2 | 4 | 4 |
| 8 | 0 | 0 | 0 | 0 |
| 10 | 0 | 0 | 0 | 0 |

We chose five as the highest tested rate where both current-level controls stayed viable. Six preserved B while all A controls died by the last checkpoint. Early reproduction alone would have given a misleading picture.

## Try changing sign

The `change` grid allowed recurrent links to evolve from a blank circuit. Each letter lasted 14,400 ticks. Responses are mean matched gather preference in the final 4,800 ticks of each phase. A positive value favors gathering after a gain. All worlds lived to the end of these runs.

| Spoiled per 32 | Order | First | Second | Third |
| --- | --- | ---: | ---: | ---: |
| 5 | ABA | +0.081 | −0.082 | +0.218 |
| 5 | BAB | −0.001 | +0.212 | +0.016 |
| 4 | ABA | +0.006 | −0.007 | +0.163 |
| 4 | BAB | 0.000 | +0.036 | +0.031 |

A positive response appeared slowly. A negative response in B was small or absent, especially from blank circuits. We extended phases to 24,000 ticks, chose A as the starting environment, kept independent B starts and added matched continuations at both switches. This is an adaptive choice informed by development data.

The full rehearsal from [study.py](study.py) kept both disconnected arms alive and breeding in 4/4 worlds. The live preference over the final three windows of A, AB and ABA averaged +0.416, −0.048 and +0.505. Only one of four origins met the sustained criterion in all three. Mean reciprocal home advantages in breeding children were −79.25 and −33.0 for the two donor pairs. A directional response need not signal increased fitness.

The instrumented study and simpler change screen agreed on all 24 overlapping initial checkpoints at 4,800, 9,600 and 14,400 ticks. We compared population and every additive metric. Breeders and corresponding first-payment counts use different measurement boundaries and cannot be summed.

## Rehearse

From this directory, choose new directories for both runs. The risk screen writes each output once. Pass `--score` to re-read its CSVs. The main runner offers `--read` for the same purpose.

```bash
for grid in viable gap change
do
    python3 -B pilot.py "$HOME/w32-reversal-grid" "$grid"
done
python3 -B study.py "$HOME/w32-reversal-rehearsal" --pilot --jobs 2
```

| Development output | SHA-256 |
| --- | --- |
| `viable.csv` | `33ffee55e1089a380c92ecc077d289ba5be0657ca252c23fc6e6cbc0ddb35593` |
| `gap.csv` | `40b83909721365ad8d1ced54a4d807caefb5e056bbb4ba795ac3740d9cd8b29d` |
| `change.csv` | `f8a2b5cb91e45cb2e4b7553f942b98dcf5de12ef4ba7550321c4bc2aeba8fa36` |
| `windows.csv` | `f04b38ba8bd5b0bff46ccb7ffb48f57e15463bfda1c4840c33da42c9622cbb64` |
| `chromosomes.csv` | `da4abaa0ebeb235501df130fcdb31b0048888ea0223d5188439af292fd12747e` |
