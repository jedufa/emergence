# A detector that can be wrong

The observer in [the plan](PLAN.md) chooses a feature, a direction and a threshold from a single complete founder block. No second-block labels influence fitting. Run the two commands in order, preserving the same destination.

```sh
python3 -B -m finder.run freeze "$ROOT/D/samples/run" "$ROOT/finder"
python3 -B -m finder.run test "$ROOT/E/samples/run" "$ROOT/finder"
```

Append `--audit` to check the files without writing. Both commands recheck the complete survey and require the expected engine identity. `lock.json` includes the ranking and training origins. `evaluation.json` compares the fixed predictions to simple flags on disjoint starts. Cross-validation F1 is used for model selection and should not be reported as holdout accuracy. The selector does not mutate the simulation or steer either mission.
