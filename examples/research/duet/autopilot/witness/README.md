# Birth intervention worker

This is the measurement layer for a controller. The controller chooses a field, score mode, target birth and optional new field. One native CPU process reconstructs a survey start and keeps that entry in memory. Each call runs a fresh deep copy through extinction or the 14,400-tick horizon. There is no scheduling or event selection in this module.

## Build and smoke test

Run from `autopilot/` with Python 3.10+ and g++ supporting C++20. No third-party packages are needed.

```sh
python3 -B -m witness.smoke --survey samples/B --origin 2258686657
```

This compiles a private temporary worker, checks both archived survey branches, exercises all four operations on a birth, changes the future field, repeats runs and rejects a bad receipt. An alternative survey entrant needs recorded modes 0 and 8 and at least one birth in the first 3,000 challenge ticks. Use `--exe PATH` for an existing binary built by `compile_exe`.

## API

```python
from pathlib import Path
from prospect import sim
from witness.worker import Witness, compile_exe, source_id, verify

def inspect_entry(folder, seed):
    data = sim.read_data(Path(folder) / 'data' / f'{seed}.z')
    sim.verify(data['start'])
    exe = Path('.build/witness')
    fingerprint = compile_exe(exe)  # compile once per version
    if fingerprint != source_id():
        raise ValueError('worker source changed')
    with Witness(exe, seed) as worker:
        if worker.start != data['start']:
            raise ValueError('development mismatch')
        truth = worker.measure(seed, 0)
        control = next(b for b in data['branches'] if b['mode'] == 0)
        if truth['branch'] != control:
            raise ValueError('control mismatch')
        if not truth['births']:
            return None
        event = truth['births'][0]  # replace with a controller-selected event
        trial = worker.measure(seed, 0, 'reserve', event)
        return verify(trial, worker.start, seed, 0, 'reserve', event)
```

`measure(field, mode, op='trace', target=None, suffix=None, until=3000)` returns a JSON-compatible dictionary. `verify(record, start, field, mode, op, target, suffix, until)` accepts the same defaults and returns `prospect.sim.brief(record['branch'])`. Pass a fresh trace event as the target and use the same field and mode. Mode 0 is intact. Mode 8 substitutes the second reading for the third. `until` is the output cutoff, from 0 to 14,400. It does not shorten the simulated challenge. A suffix switches only the food field after the target tick and applies to any targeted operation, including a sham. The branch field is the initial key. Save the whole record, source fingerprint and entry identity.

| Operation | Target birth | Immediate next numeric ID if the target ID is N |
|---|---|---|
| `trace` | All ordinary births | Normal sequence |
| `sham` | Keep | N + 1 |
| `cancel` | Suppress | N |
| `reserve` | Suppress | N + 1 |
| `extra` | Keep | N + 2 |

A target must match the committed pair, child ID, site, tick and both post-action balances. The worker intervenes after site selection and before resource transfer. Canceled parents retain 15 energy each. A full arena may reassign the open slot to another already planned birth on the same tick. IDs influence policy and random draws. Reservation controls the immediate next number only. Later histories can diverge.

## Record fields

- `branch` contains the standard four challenge rows. `op`, `target`, `suffix` and `until` record the request.
- `frames` starts at the entry census, tick 0, and ends at the earlier of extinction and `until`. Each row includes `tick`, `living`, `energy` (sum), `rich` (energy at least 60), `births` and `deaths` during that tick.
- `births` is emitted for traces only. Each row gives `tick`, `uid`, parents `a` and `b`, `site`, and `energy_a`, `energy_b` before transfer. At the final horizon `copy0` and `copy1` count transmitted descendants of the two inherited memory strands, allowing further mutation. `copies` is their sum. `pedigree` counts distinct living agents reached through either parent. `copies3600` and `pedigree3600` are earlier counts, zero for births after 3,600. Extinction gives zero terminal ancestry. These features depend on outcomes and are unsuitable for forecasting.
- `receipt` records `hit`, `committed`, `next_id`, `after_a` and `after_b` (the two resulting balances). A trace has zeros. Unknown targets fail verification. A valid intervention can leave aggregate outcomes unchanged.
