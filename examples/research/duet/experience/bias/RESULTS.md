# Identical initial genomes. Different chances of continuing.

Under the [design](PLAN.md) at c24bf78 every founder population had
exactly its native initial W32 bytes, checked in all three arms. Both
added chromosomes started with **zero loci**. We varied a single feature,
the constant multiplier on seven action intercepts, from the first decision
through every subsequent generation. The original overwrites of +100 were
retained. In all 6,144 paths the ecology, possible energy sensor and mutation
rules were experimental.

## The setting that produced the most grandchildren lost most populations

Each row counts worlds, except for the first-window birth total. All 2,048
seeds produced births in every arm. A grandchild is a birth with at least
one nonfounder parent. The two reduced-gain sets alive at 2,400 were
disjoint. The 24 sources still alive at 57,600 are the complete set used
by the [timing follow-up](../timing/PLAN.md).

| Constant | Births by 2,400 | Grandchild by 2,400 | Alive at 2,400 | Alive at 57,600 | Alive at 72,000 | Latest only at 72,000 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 15,312 | 0 | 0 | 0 | 0 | 0 |
| 1 | 148,899 | 1,335 | 22 | 19 | 3 | 0 |
| 0 | 153,716 | 1,544 | 5 | 5 | 1 | 0 |

Gain 32 makes each +100 a 3,200-point preference. W32 even places two
founders at adjacent sites with balances of 300, gives both a rest bias
and leaves a nearby vacancy. A resting pair can reproduce immediately.
With 30 at birth and an eligibility threshold of 60, a child must gather
and later rest. In 594 original-gain worlds an extra unit appeared.
None developed a connected sensor-to-action path. Birth-created units
start blank and can acquire weights only in later transmissions.

Gain 1 preserved a weaker prior, and gain 0 silenced all intercepts.
Both allowed grandchildren. Gain 1 yielded fewer worlds with grandchildren
than 0 but **more** living populations at 2,400. The gain operates on all
intercepts throughout life. This study cannot assign the effect solely
to the original +100 alleles or to a particular age.

## Every planned comparison

All p values are two-sided exact sign tests of discordant origins adjusted
by eleven. Wins favor the first arm. The last two comparisons start the
history restriction at 57,600.

| Event | First vs second | Wins | Losses | Ties | Adjusted p |
| --- | --- | ---: | ---: | ---: | ---: |
| Grandchild | 0 vs 32 | 1,544 | 0 | 504 | 3.57 × 10⁻⁴⁶⁴ |
| Grandchild | 1 vs 32 | 1,335 | 0 | 713 | 2.93 × 10⁻⁴⁰¹ |
| Grandchild | 0 vs 1 | 522 | 313 | 1,213 | 5.10 × 10⁻¹² |
| Alive 2,400 | 0 vs 32 | 5 | 0 | 2,043 | 0.6875 |
| Alive 2,400 | 1 vs 32 | 22 | 0 | 2,026 | 0.00000525 |
| Alive 2,400 | 0 vs 1 | 5 | 22 | 2,021 | 0.01665 |
| Alive 72,000 | 0 vs 32 | 1 | 0 | 2,047 | 1 |
| Alive 72,000 | 1 vs 32 | 3 | 0 | 2,045 | 1 |
| Alive 72,000 | 0 vs 1 | 1 | 3 | 2,044 | 1 |
| Alive 72,000 | 0 intact vs latest | 1 | 0 | 2,047 | 1 |
| Alive 72,000 | 1 intact vs latest | 3 | 0 | 2,045 | 1 |

No long-horizon contrast passed. The four intact survivors show a
possibility under the reduced gains. The population benefit is unresolved.
The [inherited pilot](../inherited/PLAN.md) keeps the original gain
through every founder's life and allows a different scalar only at birth.

## All four successes

| Seed | Constant | First unit | First motor path | First two-reading path | Births | Longest ancestry | Final population |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3310814471 | 1 | 1 | 1,573 | 6,055 | 214,135 | 960 | 420 |
| 3312321937 | 1 | 32 | 5,993 | 9,773 | 201,030 | 951 | 373 |
| 3332869354 | 0 | 10 | 1,436 | 3,609 | 225,594 | 1,002 | 490 |
| 3356398932 | 1 | 37 | 1,503 | 3,583 | 214,087 | 860 | 512 |

The first survivor in index order was chosen after seeing results.
At the original gain that origin died by step 468. At zero it died by
555. At gain 1 its first grandchild arrived at 29. At step 57,600 it
had 512 living agents, 56 without added memory and 220 with a path of
depth two or more. The latest-only copy died at 58,499. On the intact
path all 420 final agents had depth at least two. Of 13,779 final-window
matched probes, 11,755 favored gathering only after a gain and 25 only
after a loss. See the [family reconstruction](../roots/README.md).

## Verify from the beginning

```bash
python3 examples/research/duet/experience/from_zero.py --verify
```

With Python 3.10+ and g++ on little-endian Linux, omit --verify for one
continuous run or use it for **two separate builds**. The first uses
the original feature and an exact correction to each action score.
The other changes the native feature directly in a disposable copy of
the source, disables the correction and builds at a different optimization
setting with automatic variable pattern initialization. Neither imports
a checkpoint, a controller or an event sequence. The row, schedule and
ordered controller still share an implementation, so common errors can
reproduce exactly.

We matched all 28 intact panel measurements and all 29 [boundary
records](ledger.csv). Both implementations wrote the same 9,446,370
state bytes and 20,549,088 event bytes, including 214,135 births and
213,971 deaths. These digests were added after the original measurements.
They are evidence about the new cross-build replays. Only the measurement
rows existed in the first panel.

Use --out NEW_FOLDER to retain both binary tapes and their CSV indexes.
The first state record includes 1,024 site phases. Each record then
contains the native row and, for living slots in order, two sizes with
allele bytes, silent lengths, working values, age, up to six recent
balances and up to two site/intake pairs. Values are 32-bit little-endian
except alleles and the native row. The chronicle event schema is reused.
The tapes omit derived caches and inactive controllers. They are for
comparison, without a claim of restartability or cross-platform identity.
