# Replay one recorded birth

Run from `autopilot/` with Python 3 and a C++20 g++ compiler. Supply a
verified original sham record. The worker reconstructs a single founder
and starts each challenge from a fresh copy of the same entry state.
Builds use disposable source copies.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from prospect import sim
from causal_native.worker import Worker, compile_exe, compare, verify

saved = sim.read_data(Path("ORIGINAL_SHAM.z"))
seed, event = saved["branch"]["seed"], saved["target"]
with TemporaryDirectory() as work:
    exe = Path(work) / "worker"
    identity = compile_exe(exe)
    with Worker(exe, seed) as worker:
        start = worker.start
        screen = {op: worker.measure(seed, op, event)
                  for op in ("sham", "reserve", "escrow", "refund")}
assert screen["sham"]["branch"] == saved["branch"]
for op, item in screen.items():
    print(op, verify(item, start, seed, op, event)["end"])
changes = compare(screen, event)
```

All arms use four 3,600-tick windows, stopping active simulation at
extinction. Pass the same optional `suffix` to `measure` and `verify` to
switch the food field after the event. Compare each suffix against its
own sham. For an original control, require the stored source and branch
to match. Use original births with spare capacity after the tick so a
removed child cannot make room for an additional commitment.

## Interventions

A and B refer to the recorded parent UIDs in order. The ordinary kernel
debits 30 then returns 15 per parent before either observes its energy.
The table reports the final cost. A retained newborn starts with 30.
Positive external energy is added to the world and negative energy leaves it.

| Operation | Target born | A pays | B pays | External | Next ID minus target |
|---|---|---|---|---|---|
| sham | yes | 15 | 15 | 0 | 1 |
| reserve | no | 0 | 0 | 0 | 1 |
| cancel | no | 0 | 0 | 0 | 0 |
| extra | yes | 15 | 15 | 0 | 2 |
| escrow | no | 15 | 15 | −30 | 1 |
| pay_a | no | 15 | 0 | −15 | 1 |
| pay_b | no | 0 | 15 | −15 | 1 |
| refund | yes | 0 | 0 | +30 | 1 |
| refund_a | yes | 0 | 15 | +15 | 1 |
| refund_b | yes | 15 | 0 | +15 | 1 |

The following probes keep the original birth, allocation and payments.

- `no_mating`, `no_mating_a` and `no_mating_b` remove only the newborn,
  parent A or parent B respectively from subsequent mate eligibility.
  This can change other individuals' choice of partner.
- `rest` overrides the newborn's proposed action with rest before movement,
  intake and energy accounting. The original controller proposal remains
  available for native checks. Rest permits mating if otherwise eligible.
- Append `_at_T` to any of those four operations to apply it only at
  one challenge tick T, strictly after the target birth. Use a one-based
  absolute challenge tick. A dead participant cannot be affected.

For a combined experiment use the same-suffix sham, the base operation,
and the combined arm in the same `compare` call. Permitted bases are
`sham`, `reserve`, `escrow`, `pay_a`, `pay_b`, `refund`, `refund_a`
and `refund_b`.

- Append `_sense_a` or `_sense_b` to replace the first parental energy
  reading after the commitment with the value for the opposite payment
  choice. The physical transaction stays unchanged.
- Append `_bar_a_at_T` or `_bar_b_at_T` to exclude that parent from
  mate eligibility for tick T only. For example, `reserve_bar_a_at_100`
  is compared with `reserve` when the birth precedes tick 100.
- The `relative_to` field identifies the base used for bystander differences
  in combined arms.

## Evidence and limits

- `receipt` records immediate allocation, actual final payments, external
  transfer, observed parent balances and the energy readings pushed into
  their memories. `forced` counts scheduled rest decisions and `changed`
  counts decisions whose proposal differed from rest.
- `frames` contains the entry census and each post-tick census through
  the event plus 96 ticks or earlier extinction. `family` follows the
  original parent IDs and the committed target through the full challenge.
  The first mating is the first **subsequent committed birth**. Failed
  courtship is outside this measurement. Death causes list all active
  native death tests on the terminal tick.
- `local` covers the event and the next 96 ticks for those three individuals.
  Action −1 marks a newborn with no decision yet. Sensor −1 denotes no
  reading on birth or death. An absent child stays absent even if a later
  birth reuses the number. `fee` records controller upkeep, distinct from
  the parental payments in the receipt.
- `bystander_rows(item)` decodes the compact bystander block. This cohort
  is everyone alive just before the event except the parents. New arrivals
  never join it. It may include other relatives. `compare` reports the
  earliest different action, survival, successful mating or offspring ID,
  and energy or site, breaking within-tick ties by UID. Offspring ID
  differences can occur even for the same pair. A null result applies
  only to that measured cohort and time interval.
- Shared ancestry, finite observation horizons and changes in later
  ID allocation all limit interpretation. These probes test dependence
  on a particular intervention in this world.

Run `python3 -B -m unittest causal_native.test_worker` for offline checks.
Set `DUET_CAUSAL_SHAM` to a saved original sham path to opt in to a full
native replay with sibling reserve, cancel and extra controls. This takes
considerably longer than the offline tests.
