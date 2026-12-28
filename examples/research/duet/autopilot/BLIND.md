# A fixed, unattended Duet investigation

The two [mission plans](blind/PROTOCOL.md) specify previously unexamined blocks D and E. They are public recipes only. Use separate, initially empty output locations. A fresh copy will follow the same selection and intervention policies. Repeating the same founders is a reproducibility check.

Run from this directory after `python3 -B prepare.py` on a Linux CPU host. Each block below is substantial. The command performs 1,024 development runs, two challenges per entrant, and up to 994 additional challenge branches, including the withheld comparison. The cap excludes startup, replay and retry costs. There is no network, scheduler account or GPU requirement.

```sh
ROOT="$(mktemp -d)"
python3 -B lab.py run "$ROOT/D" --first 2560 --starts 1024 --index 3 --objective memory --extra-cap 994 --reference --jobs 6
python3 -B lab.py run "$ROOT/E" --first 3584 --starts 1024 --index 4 --objective memory --extra-cap 994 --reference --jobs 6
python3 -B lab.py audit "$ROOT/D"
python3 -B lab.py audit "$ROOT/E"
```

Append `--until survey` to pause after surveying the population. Inspect progress with `python3 -B lab.py status "$ROOT/D"` and continue with `python3 -B lab.py resume "$ROOT/D" --jobs 6`. Audit a completed prefix with the same stopping point. Status checks file presence only. Audit replays the decisions against recorded evidence. Progress goes to standard error. The final JSON and the richer inbox.json in the output directory list exceptions and the questions behind them.

The precise rule set is the source. It includes a comparison against the pre-challenge forecasts, paired field changes, signal isolation, duration and recovery comparisons, selected reversals and birth interventions. The new [birth study](hunt/PLAN.md) chooses transmitted, zero-copy and blind-coverage examples, tests identifier and sham controls and may switch the later food field. It receives no user-selected birth. A zero-copy event can have ordinary pedigree descendants.

The selector is deterministic. Its latitude is limited by the registered templates. It does not generate arbitrary theories or prove general scientific claims. Every live intervention in this version targets the CPU replay model.

## Forecast lock

The [one-feature detector search](finder/README.md) runs alongside the fixed missions. [LOCK.sha256](blind/LOCK.sha256) identifies the model fitted on D before E closed. The feature choice is not used to select experimental worlds. The numerical comparison is an independent read-only analysis of the complete surveys.

The [stream benchmark](stream/README.md) times summary processing on the design cohorts. It measures the CPU observation path. The [vector4 adapter](ingest/README.md) checks an existing result directory offline. Neither module launches a GPU.
