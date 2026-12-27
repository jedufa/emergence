# The rescue ended after external scoring stopped

With [continuous help](JOINT_RESULTS.md), 15 of 18 continuations
reached tick 72,000. With the same help limited to the first 3,600
challenge ticks, **none reached 72,000**. The first challenge window
matched its continuous counterpart exactly in all 18 comparisons.

Two populations failed before the withdrawal point. The remaining
sixteen still produced 7,506 births after withdrawal, but all went
extinct within 360–2,017 further ticks. On the original field with
the companion reversed, 282 agents were alive at 61,200. They and
their descendants produced another 152 births. The last agent died
at 62,062. Continuing the scoring change instead left 512 agents at
72,000.

## Matched outcomes

All branches start from seed 4082144908 at tick 57,600 and change
the interval from C−A to C−B at scoring. The companion is either
neutralized or reversed. Temporary help ends after tick 61,200.
The population, stored balances, hidden values, genomes, clock and
food field continue without a reset. All temporary branches ended
with zero agents. In the last two columns, a tick gives the time
of extinction and bold cells give the living count at 72,000.
Birth counts cover the challenge only. Later births are the subset
after withdrawal.

| Field | Companion | Alive at 61,200 | Continuous births | Temporary births | Later births | Continuous end | Temporary end |
|---|---|---:|---:|---:|---:|---:|---:|
| 4082144908 (original) | neutral | 0 | 927 | 927 | 0 | 59049 | 59049 |
| 4082144908 (original) | reverse | 282 | 37742 | 5504 | 152 | **512 alive** | 62062 |
| 4060000011 | neutral | 306 | 35644 | 6106 | 474 | **466 alive** | 62489 |
| 4060000011 | reverse | 407 | 40757 | 8291 | 452 | **462 alive** | 62283 |
| 4060010204 | neutral | 12 | 2332 | 2327 | 3 | 61681 | 61560 |
| 4060010204 | reverse | 477 | 41677 | 9954 | 888 | **468 alive** | 63217 |
| 4060020397 | neutral | 345 | 36663 | 5556 | 1066 | **512 alive** | 62744 |
| 4060020397 | reverse | 97 | 26278 | 2348 | 26 | **412 alive** | 61753 |
| 4060030590 | neutral | 391 | 38933 | 6356 | 434 | **512 alive** | 62813 |
| 4060030590 | reverse | 319 | 39626 | 6971 | 647 | **512 alive** | 62664 |
| 4060040783 | neutral | 224 | 34676 | 3879 | 225 | **425 alive** | 62315 |
| 4060040783 | reverse | 491 | 41116 | 8173 | 733 | **486 alive** | 62739 |
| 4060050976 | neutral | 299 | 33374 | 4508 | 527 | **475 alive** | 62691 |
| 4060050976 | reverse | 0 | 1021 | 1021 | 0 | 59610 | 59610 |
| 4060061169 | neutral | 280 | 36014 | 4086 | 327 | **505 alive** | 62515 |
| 4060061169 | reverse | 475 | 41952 | 8795 | 432 | **512 alive** | 62509 |
| 4060071362 | neutral | 248 | 35093 | 4477 | 555 | **512 alive** | 63209 |
| 4060071362 | reverse | 368 | 39798 | 6299 | 565 | **512 alive** | 62507 |

Continuous neutralization produced 7/9 successes, continuous reversal
8/9. Both temporary versions gave 0/9. The 18 comparisons reuse one
selected population and nine fields. They show that the observed
rescue depended on continued external help beyond the chosen cutoff.
They do not determine what would happen with a longer intervention,
or whether ordinary mutations could ever produce those computations.

## Verification

The [protocol](WITHDRAW.md) fixed the cutoff before these runs.
Each new branch starts from the same regenerated source as the
continuous control. Through 61,200 it uses the same scoring code.
Starting with the decision for tick 61,201, the scoring hook checks
the actual scores against a fresh computation with ordinary hidden
values and returns without changing them. After withdrawal, recorded
exposures, modifications and changed scores were all zero.

From the repository root set `ROOT` to the archive directory containing
`filters/joint` and `filters/withdraw`. Run the following standard-library
check after verifying the joint study.

```bash
e=examples/research/duet/experience
python3 -BS "$e/filters/withdraw.py" "$ROOT/filters/withdraw" --verify
```

For generation use a new `withdraw` directory next to the continuous
`joint` panel, omit `--verify` and use a C++20 g++ compiler. The
verifier checks the 24 source observations, all paired first windows,
absence of later scoring changes, timing and accounting. It rebuilds
`res/episodes.csv` and `res/groups.csv` and compares both byte for byte.
