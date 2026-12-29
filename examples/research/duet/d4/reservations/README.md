# D4 founder and field reservations · 29 December 2026

Reserve both columns across tracks, including unused rows. The [pilot](pilot/assignments.csv)
has 16 founders, [discovery](discovery/assignments.csv) 64 and
[replication](replication/assignments.csv) 64. Each founder has one distinct
field key shared across four conditions. The 288 keys are mutually disjoint.
One founder supplies one matched comparison. Ecology is assigned from founding.
The `prefix` and `ticks` columns describe the 57,600 developmental and 14,400
challenge ticks. Preserve early extinctions. A reservation records neither
execution nor eligibility for confirmation.

Assist created and verified all three plans in one locked registry at
[main 1a8fe31](https://github.com/jedufa/emergence/tree/1a8fe31d4c4a6766529c347dbb53aef0648a7124).
The public inventory check also passed on
[parallel research adbf007](https://github.com/jedufa/emergence/tree/adbf0077583becac7df491277f69586f7a2a1d14).
Coverage includes indexed Duet tables, fixed CPU and GPU schedules, signed-copy
reserves and overnight replacement banks. Literal searches found no keys in
either checkout before publication. Private device history and unindexed
dynamic campaigns were unavailable. Reconcile those ledgers before claiming
freshness across hosts. Keep any later collision visible and exclude the
affected case from independent replication.

## Coordinate before merging

From D4, verify every saved plan and export sorted identifiers to a private
directory. Supply a trusted checkout of another track **without D4** to
repeat its public checks. A checkout containing D4 will reject its own rows.

```sh
p=examples/research/duet/d4/reservations
python3 -BS "$p/check.py" --against "$OTHER_TREE" > "$WORK/d4.keys"
sha256sum "$WORK/d4.keys"
```

Expected SHA-256 is `bfe027b0d8f34a3af8db5c7f63468498df681742ec2450d567a289683806d84b`.
Omit `--against` to verify the saved files alone. On the other track, combine
these keys with its existing private exclusions and pass that list to
`assist experiment --reserved FILE`. After integration Assist indexes the
assignment CSVs directly.

To reproduce the reservation from either pinned checkout above, point
`PLANS` at this directory and use a fresh private registry. Compare each
output to the frozen plan before running any experiment.

```sh
set -e
for cohort in pilot discovery replication; do
    spec="$PLANS/$cohort/spec.json"
    python3 -BS -m tools.eiel assist experiment "$spec" --registry "$REGISTRY"
    python3 -BS -m tools.eiel assist experiment "$spec" --registry "$REGISTRY" --verify
    diff -r "$PLANS/$cohort" "$REGISTRY/d4-$cohort"
done
```

Before opening a new panel, include the [additional control
fields](CONTROL_FIELDS.md) alongside the assigned founder and field
keys. The combined export also includes the two witness panels.
