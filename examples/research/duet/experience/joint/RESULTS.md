# Early sharing helped under easier mating, with no established winner

The [plan](PLAN.md) at 84b27cb crossed two minimum balances for
mating with two payment rules. These were 40 fresh seeds, giving
160 histories. Each history had a prepared gathering policy, empty
memory genes, room for six units and a clock. From 57,600 all paid
personally, faced the higher risk and used threshold 60. Each parent
always paid 15. Every history retained all agents and resources.

## Counts by earlier rule

P means personal payment. S redistributes the same number of current
charges to a uniform sample of living agents without replacement.
One S60 world was already extinct by the switch. It remains in the
denominator. All other populations had 512 living at the switch.

| Arm | At switch | Alive at 72,000 | Alive at 115,200 | Flagged survivors / flagged | Other survivors / other |
| --- | ---: | ---: | ---: | ---: | ---: |
| P40 | 40 | 0 | 0 | — / 0 | 0/40 |
| P60 | 40 | 4 | 4 | 2/2 | 2/38 |
| S40 | 40 | 8 | 8 | 5/5 | 3/35 |
| S60 | 39 | 10 | 10 | 7/10 | 3/30 |

No population survived to 72,000 in either private restriction under
any rule. One copy used only two readings. The other substituted just
reading two for reading three. The flag is the previously chosen
+25 percentage point response to a past gain before the shock. It
missed eight survivors across the four arms. It is an imperfect
indicator. P40 provides no evidence about precision among flagged cases.

| Arm | Total mild births | Unit-ticks | Debits | Mean response in points |
| --- | ---: | ---: | ---: | ---: |
| P40 | 7,538,611 | 1,514,124,016 | 11,832,733 | +0.33 |
| P60 | 6,890,216 | 1,461,475,086 | 11,420,042 | +4.49 |
| S40 | 7,511,796 | 2,546,126,032 | 19,889,189 | +9.82 |
| S60 | 6,660,175 | 2,327,671,330 | 18,179,385 | +14.97 |

A unit-tick is one expressed unit carried for one decision. With w
units an agent generates one charge with probability w/128. Larger
networks increase total exposure. The realized bills differ between
evolved worlds despite the same price and current billing rule.

## Five paired tests of survival to 115,200

| First minus second | First only | Second only | Tie | Difference | Adjusted p |
| --- | ---: | ---: | ---: | ---: | ---: |
| S60 − P60 | 9 | 3 | 28 | +15 pp | 0.730 |
| S60 − S40 | 9 | 7 | 24 | +5 pp | 1 |
| S60 − P40 | 10 | 0 | 30 | +25 pp | 0.00977 |
| S40 − P40 | 8 | 0 | 32 | +20 pp | 0.0391 |
| P60 − P40 | 4 | 0 | 36 | +10 pp | 0.625 |

Two-sided sign tests, ties excluded, factor five. **The combined
claim failed.** The first three rows all had to pass. The difference
of differences was −5 points (8 positive, 10 negative, 22 zero).
This is descriptive. It cannot establish an interaction. The larger
[prior mating](../fertility/RESULTS.md) and [cost](../carry/RESULTS.md)
replications have different contrasts and must remain separate.
The S60 vs P60 comparison here had the same direction as the prior
cost result and did not independently meet its adjusted test.

## Reproduce from this directory

```bash
python3 joint/run.py combined.csv --jobs 6
python3 joint/analyze.py combined.csv results
python3 joint/run.py direct.csv --direct --jobs 6
cmp combined.csv direct.csv
```

The ordinary build adjusts energy before application and compensates
native action scores. The second build subtracts the charge at
metabolism in a disposable copy of the native code, with different
optimization and automatic variable initialization. Both share the
same lottery, controller and other rules. Compare all 48 windows per
history, including zeros after extinction, and keep only 40 seeds
as units of inference.

For the archived second implementation, the forward runner produced the
first 60 complete histories in normal order with three workers. We ended
that pass at the split to avoid redoing the work of the six-worker pass,
which rebuilt the executable and ran the remaining 100 in reverse case
order. Within each history every window stayed in ordinary chronological
order. The archive keeps both tables separately. The verifier restores
case order only and compares every byte, including both headers, to the
ordinary build. The single --direct command above reproduces the same
content in one pass. These repeats test implementation, never outcomes
on new seeds.
