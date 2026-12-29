# Stable neighboring sites mattered together

All four diagnostic conditions had the same scheduled number of
hazardous cells on every tick for a given founder. Each held the same
native physiology, pressure transition, renewal cost and field key.
The original stable 2×2 arrangement reproduced every reference frame.

| Geometry and time | 2,400 | 4,800 | 57,600 | 72,000 | Median hazard exposure |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed patches | 27 | 26 | 26 | 26 | 4.53% |
| Fixed scattered cells | 16 | 14 | 14 | 1 | 8.92% |
| Rotating patches | 12 | 8 | 8 | 0 | 13.05% |
| Rotating scattered cells | 10 | 7 | 7 | 1 | 13.19% |

Counts are occupied populations out of 64. Exposure is the median
world fraction of decisions made on harmful sites, including early
losses. It is an outcome of movement, births and deaths. Scattering
redistributes complete cell histories. Rotation changes the assigned rank every
eight ticks using a ring that covers every rank once every 2,048 ticks.

Scattering stable qualities erased 26 original successes but added one
different survivor. Stable scattered sites sometimes supported development,
yet 13 of 14 entrants died after pressure increased. Rotating qualities
with intact patches lost all 26 original successes. The only survivor on
rotating scattered cells also survived on the original patches. The
large advantage requires both properties in this implementation.
The evidence does not establish a general requirement for clustering or
a cognitive explanation. Site alignment, access to mates, offspring
placement and competition for adjacent cells can all contribute.

The [pilot](../../pilot/structure/audit.json) had five survivors on fixed
patches and none elsewhere. Two rotating scattered cases passed 4,800,
meeting the predeclared feasibility test. [Pilot rows](../../pilot/structure/structure.csv)
and [receipt](../../pilot/structure/receipt.json) are separate.

**Exceptions worth tracing.** Static scattered 1140774734 finished with
54 occupants. Rotating scattered 1141044428 finished with 493. They had
324 and 376 hazardous sites at the higher pressure respectively. Neither
is a fresh discovery founder. Keep all other entrants when inspecting
why these paths survived.

[Design](../../../STRUCTURE.md) · [Unselected outcomes](structure.csv) ·
[Matched audit](audit.json) · [Build and cost](receipt.json)

The [alternate build](alt-receipt.json) matched all 256 geometry records,
including the independent map totals, five frame hashes and all aggregate
comparisons. A change of rank can leave the binary hazard unchanged.
[Both exceptions](../exceptions/README.md) were tested alongside every
other entrant in their three comparison arms.
