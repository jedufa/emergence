# Two memories help only when the controller separates the right things

[Plan](PLAN.md) · [Frozen choices](selected.json) · [All scores](results.json) ·
[Independent offers](../revisit/PLAN.md)

Four symbols carry two independent food relationships. The reward
mapping within each pair switches twice. Each symbol can address
either of two registers. The experiment supplies the addressing
mechanism and the two actions. It leaves every address, action and
update entry open to optimization on energy.

**The best partition separated the two relationships exactly.**
The best trained controller that writes all experience into one bit
lost 110 units over 2,560 turns. Two bits with the right grouping
earned 2,310. A wrong grouping could perform worse than one bit.
The controller inherits this grouping. It cannot change which memory
a symbol uses when the environment groups the symbols differently.

## What was selected

The two-bit rule starts by preferring the lower symbol of each
pair. After a gather costs energy it reverses its preference for
that pair alone. It leaves the other pair unchanged. The previously
explored [lose-on-gather rule](../bit/README.md), applied independently
to the correct pairs, matched **every** test action. The enumeration
recovers a simple rule and its partition. It does not beat that rule.

| Symbols addressing the second bit | Training energy | Tied local specifications |
|---|---:|---:|
| None | −110 | 1 |
| 0 | +186 | 2 |
| 1 | +210 | 1 |
| 0, 1 | +2,310 | 1 |
| 2 | +206 | 2 |
| 0, 2 | −1,843 | 1 |
| 1, 2 | −1,843 | 1 |
| 0, 1, 2 | +226 | 1 |

We tested 1,679,616 specifications per row after eliminating
unreachable positive feedback on rest. Complementary addresses only
rename the registers. We checked both labels of each selected route
with a scalar reader. The single best local specification of the
winning row represents 16 encodings differing on unreachable entries.
This is exhaustive in the defined class of shared rules that read
and write one addressed bit, with identical initial zeros.

## Does the separation survive changing environments?

Each row has 128 independent schedules crossed with four initial
orientations, totaling 49,152 turns. The one-bit column uses the
training optimum at constant address. Collapse keeps the two-bit
winner's tables but forces both memories to share one address. All
values are total net energy except the last column, which counts
correct choices of the intact rule. The ledger contains no death.

| Regime | Two bits | One-bit optimum from training | Collapse | Correct /49,152 |
|---|---:|---:|---:|---:|
| Balanced packets | +49,508 | +138 | −27,961 | 45,332 |
| Irregular interleaving | +42,418 | −3,682 | −11,018 | 43,914 |
| Alternating blocks | +45,688 | −1,742 | +40,014 | 44,568 |
| Pair by the second feature | −33,627 | −41,369 | −116,605 | 31,879 |
| Pair by parity | −33,520 | −41,089 | −28,110 | 31,892 |

Full beat the frozen one-bit training winner on net in 128/128
schedule groups in each row. This comparison alone is misleading.
The collapsed version beat full on net in the parity test and made
**more correct choices in both changed phases** of the block test,
14,554 versus 14,550 and 14,545 versus 14,518. The per-turn energy
advantage over collapse was just 0.1154 in blocks, compared with
1.5761 in packets and 1.0872 under irregular interleaving. The
storage and routing overhead would have to fit these margins for a
relative benefit under those particular schedules.

When the true mapping was stable across eight intervening visits
to the other address, full got 3,072/3,072 returning decisions right
in the block test. Clearing the returning bit yielded 1,536/3,072.
In irregular schedules the comparison was 152/164 versus 82/164.
Balanced packets never left eight visits between looks. These are
repeated tests of the same selected circuit. They do not measure
the frequency of spontaneous discovery in W32.

## Reproduce

From the repository root use
`python3 -BS -m examples.research.duet.autopilot.lifetime.d2.routing.select`
to recompile the C++17 enumeration and match the frozen choices and
checksums. Run the sibling module `routing.run` for transfer,
including separate denominators by context and phase, charged
gathers, sham, erasure and all other trained routes. The two
enumeration builds matched all 13,436,928 specifications in
aggregate counts, optima, code ties and energy checksums.
