# Overnight assignment amendment v1

The original B-stage collision was one of many. This opt-in amendment
preserves the unmodified schedule for historical audits and makes a
distinct design for a new run. It gives no admission or execution authority.

## Rule

For each of the six bands independently, leave every available
identifier in its original slot. In increasing order of conflicting
identifier, take the next free number from the 65,536 positions
immediately after the original 1,048,576 positions. Never borrow
from another band. This gives a one-to-one substitution without
changing stage, order, wave, sample size, prefix, field matching,
intervention, model, mutation address, duration or estimator. A
substituted identifier changes the simulated history. Treat the
amended panel as a separate assignment and never splice it into an
old run. The same A founder is used at all three maturation times,
and repeated B field labels share their exact replacement.

Include every prior and active identifier in the device-side input.
The local JSON format is an object containing an integer array named
`identifiers`. Previous signed-copy reservations are reconstructed
and checked against the public digest. Numeric identifiers in the
Duet tables, seed files and reference schedules are included too.
The private inventory is essential for dynamic or unindexed plans.
The Assist experiment planner reserves all six replacement banks.
No code here contacts a device or changes an existing inventory.

## Offline check

Use an unmodified inventory and a new path outside the repository.

```sh
P=examples/research/duet/experience/cuda/overnight
export DUET_PRIVATE_RESERVATIONS="$PRIVATE_DIR/amended-reservations.json"
python3 -BS "$P/amend.py" "$PRIVATE_DIR/reservations.json" --write "$DUET_PRIVATE_RESERVATIONS"
python3 -BS "$P/amend.py" "$DUET_PRIVATE_RESERVATIONS" --verify
python3 -BS "$P/run.py" --root "$PRIVATE_DIR/new-preview" --plan-only
```

The first command writes a private extended copy with the substitution
pairs and a digest over relevant reservations. The second recomputes
it. Prepare and execute with the same current inventory. On a change
before a new launch, rebuild the amendment and prepare a fresh root. A changed relevant inventory, duplicate, malformed or out-of-bank
assignment, a collision or an exhausted bank rejects the amendment.
Ordinary inventories still reject overlapping assignments. An amended
preview is disposable and separate from any production root. For a live
preparation use the [operator guide](README.md) only under hardware
authorization. Retain the private inventory and original revision with
the campaign. An old campaign stays on its pinned revision.

## Development evidence

A local audit reproduced all 88 assignment digests of the available
prior sequential campaign, including its rehearsal. Its 3,453,649
distinct keys collided at 5,154 positions. The public and fixed
reservation checks added another 374 positions. The amended preview
replaced 5,528 of 6,291,456 planned identifiers. By band the counts
were 915, 911, 911, 937, 970 and 884. A direct enumeration of all
six bands checked uniqueness, disjointness and preservation of every
nonconflicting slot. The five first-wave input files contained 385,024
rows and passed the CPU plan reader. No private inventory is published.

This example covers only the available reservation list. It does not
establish completeness on a particular GPU host. Refresh that list
before new use. This environment ran the offline scheduler tests and
plan preview. The campaign adapter was exercised in offline preparation and
admission tests. The device and hardware rehearsal remain unverified. The original device, time, storage and owner priority
checks still apply.
