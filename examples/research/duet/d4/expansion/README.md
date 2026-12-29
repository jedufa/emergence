# Additional D4 CPU reservations · 29 December 2026

Reserve every founder and field, including unopened blocks. The 16 blocks
from [b01](b01/spec.json) to [b16](b16/spec.json) have 128 founders each.
At zero-based index `i` use `1160100749 + 14983*i` and
`1345010671 + 14983*i` respectively. The 4,096 IDs are distinct and
disjoint from the [original 288](../reservations/README.md). The earlier
64-founder replication remains separate.

Each founder supplies one matched comparison. Keep the same field for
`combined` (static patches) and `rotating_scattered` (scattered addresses
and rotation every eight ticks). Both start at founding. See the
[layout rules](../STRUCTURE.md). This contrast changes two factors
together. The Assist manifest describes paired terminal survival after
57,600 developmental and 14,400 challenge ticks. A reservation alone
records no execution or study endpoint beyond that default comparison.
Specify the study and its admission, analyses and stopping rules separately.

## What was checked

Assist reserved each block in a locked registry containing the three
original plans at [D4 989c587](https://github.com/jedufa/emergence/tree/989c587fac5a62a48786fd72442eae0240d5700a).
Indexed tables and fixed schedules passed on that tree and on
[main 52e419e](https://github.com/jedufa/emergence/tree/52e419e26791536ec307ab60bc8e47c72093d0b7)
and [parallel research adbf007](https://github.com/jedufa/emergence/tree/adbf0077583becac7df491277f69586f7a2a1d14).
Literal searches also found no proposed ID in those checkouts.
The supplied extra exclusion list used the full 8,192-pair prefix of
the [public ERG recipe](https://github.com/jedufa/emergence/blob/adbf0077583becac7df491277f69586f7a2a1d14/examples/research/duet/experience/erg_memory/verify.py).
Its 66 cross-role overlaps leave 16,318 distinct IDs, already covered
by the fixed mission band. No private device ledger or unindexed
dynamic history was available. Recheck available ledgers on admission.
Preserve any later collision and exclude it from independent claims.
Cross-host freshness remains unverified.

## Verify and share exclusions

From the D4 checkout, set `WORK` to a private directory and `OTHER` to a
trusted checkout without the expansion. An inventory containing its own
reservations rejects them. Omit `--against` for file verification alone.

```sh
set -e
d=examples/research/duet/d4
python3 -BS "$d/expansion/check.py" --against "$OTHER" > "$WORK/expansion.keys"
sha256sum "$WORK/expansion.keys"
cat "$d"/expansion/b??/manifest.json | sha256sum
python3 -BS "$d/reservations/check.py" > "$WORK/original.keys"
sort -nu "$WORK/original.keys" "$WORK/expansion.keys" > "$WORK/d4.keys"
```

The expansion keys hash to `83ba5a5bea3d743c056c8d3ca6ec23fc162b9c4025caf291453f0a0e65eb4cd3`.
The concatenated manifests hash to `fc24a6aa563a82c8c648c9179f3b56cc2be203124060315c8a3a15180df84213`.
On another track combine all 4,384 D4 keys with that track's existing
exclusions and supply the union to `assist experiment --reserved FILE`.

To reproduce the allocation, use D4 989c587. Set `PLANS` to this
expansion directory, `ERG` to the trusted adbf007 checkout and
`REGISTRY` to a new private directory. The ERG list hashes to
`9a0453d6754bc79689de930bcf101407129e19551f1a84c1400df87e582e02d1`.
A later `--verify` checks the stored bytes, registry and supplied
exclusions. Repeat the public check separately.

```sh
set -e
EXCLUSIONS="$WORK/erg.keys"
(cd "$ERG" && python3 -BS - <<'PY'
from examples.research.duet.experience.erg_memory.verify import keys
print(*sorted({k for pair in keys(8192) for k in pair}), sep="\n")
PY
) > "$EXCLUSIONS"
mkdir -m 700 "$REGISTRY"
for cohort in pilot discovery replication; do
    cp -R "examples/research/duet/d4/reservations/$cohort" "$REGISTRY/d4-$cohort"
done
for plan in "$PLANS"/b??; do
    python3 -BS -m tools.eiel assist experiment "$plan/spec.json" \
        --registry "$REGISTRY" --reserved "$EXCLUSIONS"
    python3 -BS -m tools.eiel assist experiment "$plan/spec.json" \
        --registry "$REGISTRY" --reserved "$EXCLUSIONS" --verify
    diff -r "$plan" "$REGISTRY/d4-${plan##*/}"
done
```
