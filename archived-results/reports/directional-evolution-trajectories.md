# Reciprocal directional evolution trajectories

Public excerpt of the 31 August 2026 final report (`EIEL-DOC-002529`). It preserves the as-reported rates and focal-frequency measurements. The [campaign overview](../lineage-and-reproduction.md#reciprocal-directional-evolution--31-august-2026) records the final decision and limits.

Source report SHA-256 `2a10e6fa31ec2c7fd4d561045679879b684c7fd732c7ba675275ab2f686c2b67`.

## Reproductive-rate trajectories

Rates are terminal cumulative `births_as_parent / reproduction_eligible` over mixed worlds.

| scope | worlds | A rate | B rate | ΔR | A/B ratio | A > B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all mixed | 768 | 0.1893450 | 0.0205669 | 0.1687781 | 9.206 | 768/768 |
| E-A reference | 192 | 0.1753810 | 0.0207550 | 0.1546250 | 8.450 | 192/192 |
| E-B weaker demand | 192 | 0.1562840 | 0.0197950 | 0.1364890 | 7.895 | 192/192 |
| E-C stronger demand | 192 | 0.2419540 | 0.0208210 | 0.2211330 | 11.621 | 192/192 |
| E-D transfer | 192 | 0.2121150 | 0.0207460 | 0.1913690 | 10.225 | 192/192 |
| V0 standing only | 256 | 0.1898852 | 0.0215477 | 0.1683375 | 8.812 | 256/256 |
| V1 baseline mutation | 256 | 0.1935434 | 0.0105607 | 0.1829827 | 18.327 | 256/256 |
| V2 recombination off | 256 | 0.1850049 | 0.0052467 | 0.1797582 | 35.261 | 256/256 |

A had the independently predicted reproductive-rate advantage in every mixed world, but this did not produce a persistent A population-frequency increase.

## A/B frequency trajectories

`f_A` and `f_B` are pooled among live focal descendants where the focal denominator is nonzero. `focal worlds` counts worlds with at least one focal A or B descendant; `A/B positive` counts worlds with each identity present.

| absolute tick | f_A | f_B | focal worlds / 768 | A/B positive worlds |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.5000 | 0.5000 | 768 | 768 / 768 |
| 1,000 | 0.0000 | 1.0000 | 260 | 0 / 260 |
| 2,500 | 0.0000 | 1.0000 | 254 | 0 / 254 |
| 5,000 | 0.0000 | 1.0000 | 252 | 0 / 252 |
| 10,000 | 0.0000 | 1.0000 | 249 | 0 / 249 |
| 15,000 | 0.0000 | 1.0000 | 237 | 0 / 237 |
| 25,000 | 0.0000 | 1.0000 | 196 | 0 / 196 |
| 40,000 | 0.0000 | 1.0000 | 134 | 0 / 134 |
| 50,000 | 0.0000 | 1.0000 | 104 | 0 / 104 |
| 75,000 | 0.0000 | 1.0000 | 51 | 0 / 51 |
| 100,000 | 0.0000 | 1.0000 | 25 | 0 / 25 |
