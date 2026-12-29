# A three-row controller can use a bad meal to change course

**Designed feasibility test, 29 December 2026.** A legal Duet controller
used past energy readings to make travel pay after its real costs. On fresh
stationary fields the controller kept 48 of 64 copies alive. Limiting the
same circuit's readout to its most recent observation kept 21 alive. Across
the 64 pairs, 27 survived only with history and none only without it.
When conditions changed once, the corresponding counts were 30 and one.

These are isolated copies from **one** historical world. This is a witness
for the [measurement framework](../../../../../../docs/research/Emergence_EIMF_Design_v1.md)
and an extension of the [external calibration](../calibration/README.md).
The experiment supplies the genome. Evolution has yet to find this solution.
A short fixed response to a loss is enough for the observed effect. There is
no demonstrated learning, reversal, novelty transfer or population benefit.

## Results and counterexamples

Each cell gives the number alive at tick 128 and the total energy held by
those survivors. Each assigned death contributes zero to that total. The
CSV files also retain the last signed balance of every subject, even on
death. All policies pay for three private rows. The controller and field
assignment were fixed before testing panel 1.

| Policy | [Development](development.csv) stationary | Development seasonal | [Fresh](fresh.csv) stationary | Fresh seasonal |
| --- | ---: | ---: | ---: | ---: |
| Intact or exact replay | 48 / 15,535 | 48 / 14,628 | 48 / 16,166 | 47 / 15,298 |
| Latest only or stock only | 16 / 4,796 | 17 / 5,674 | 21 / 7,017 | 18 / 6,847 |
| Current stock and energy | 36 / 4,353 | 30 / 3,166 | 37 / 4,602 | 29 / 3,313 |
| Gather | 36 / 6,009 | 30 / 3,906 | 36 / 6,405 | 28 / 3,837 |
| Rest | 60 / 1,621 | 60 / 1,621 | 60 / 1,621 | 60 / 1,621 |
| Move north on any decrease | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

On fresh stationary fields, intact won 39 paired living balances, lost nine
and tied 16 against latest only. Seasonal counts were 38, ten and 16.
Rest kept more copies alive in every condition while acquiring no energy.
The naive controller lost energy by moving and could keep fleeing its own
travel bill. On the fresh stationary fields it moved north 738 times
immediately after a move. A positive energy result cannot stand in for
lifetime survival or superiority over all possible reactive policies.

## How to reproduce the controller

The [native harness](../../witness.cpp) isolates slots 0–63 in place from
3957669562. Each copy retains its physiology, location and 30 starting
energy. It runs the W32 CPU challenge rules at risk 384/1024, with the
unpooled 3/128 processing bill, no mutation and no mates. Absolute time
starts at zero. No copied state enters an evolutionary population.

Both strands are identical. All unspecified policy and circuit bases
are zero. The three private rows each have input +1 and links −1 from
every lower index. With zero initial state, an ordinary post-action energy
reading x updates the rows simultaneously to (x, x−e, x−e−d) from (e,d,a).
The last two represent the change in energy and the change in that change,
with zero prehistory. The usual ±1023 clipping remains active. A first
reading alone cannot distinguish a bad meal from the zero initial state.

- East gets 32 from constant weight 1. Gather gets 64 from constant
  weight 2 plus five times stock feature 3. This favors gathering at
  stock of 40 or more.
- North has constant weight −6. On each strand row d has north motor −2
  and row a has north motor −1. Its score is
  `−192 − 384 sign(d) − 192 sign(a)`. In this stock range north wins
  when d is negative and a is nonpositive. Other actions score zero.
- All actions come from the native first-maximum readout. Latest-only
  scoring replays just one reading while the actual circuit keeps updating.
  No-op replay replaces the newest reading by itself. Stock-only has no
  private motor output. Its choices and physical path match latest-only.
  The energy shortcut adds a rest score equal to pre-bill energy
  rounded down to a multiple of eight. The naive rival uses only a −3 north motor on d per strand.

Each slot gets one field key, `0xd4ca1000 + 257 × slot` in development
and `0x6da70000 + 257 × slot` on fresh fields. Both schedules include
slower recovery and hidden quality. Period zero keeps quality stationary.
Period 64 changes quality and swaps productivity bands at tick 64. Terrain,
slot, physiology and time-indexed charge draws stay matched. Total fees can
differ after a death. Intact paid 4,503 for travel and 145 for processing
on fresh stationary fields, 4,551 and 142 on fresh seasonal fields.

## Which losses matter?

The first changed decision between intact and latest-only followed spoiled
food in 27 copies, movement in 36 and never occurred in one, in each panel
and schedule. This prompted a [selective interruption](../../witness_dependency.py)
after both panels had been opened. The observer restricted scoring to one
reading only on the next decision after a specified event. The actor never
receives an event label. These interventions depend on the realized path
and are exploratory. Their effects cannot be added together.

| [History restriction](interruptions.csv) | Development stationary | Development seasonal | Fresh stationary | Fresh seasonal |
| --- | ---: | ---: | ---: | ---: |
| Only after harmful intake | 12 / 2,948 | 12 / 2,435 | 13 / 2,812 | 14 / 3,762 |
| Only after movement | 50 / 21,488 | 51 / 20,762 | 46 / 20,835 | 47 / 20,648 |
| Only after positive intake | 48 / 15,535 | 48 / 14,628 | 48 / 16,166 | 47 / 15,298 |

The history response after harmful intake helped. Suppressing it after
movement often saved energy, although two fewer copies survived on fresh
stationary fields. That intervention gives the experimenter control over
which decisions use history. Only the intact policy is a witness here.
Restriction after positive intake changed no choices. Unrestricted and
always-restricted one-tick loops reproduced both original control tapes.

## Audit and replay

From repository root, using C++20 and the Python standard library, run
the following with a new private work directory. The long step tapes
remain there. [The reader](../../witness.py) records all seven scores,
winners, pre-score private values, physical costs and outcomes. It checks
the private update and motor arithmetic independently. The first audit
mistakenly required the destination to agree on the first different
action. It now matches pre-action data only. Corrupting a score, fee,
private value or one-tick control was rejected in separate spot checks.

```sh
work=$(mktemp -d)
python3 -BS -m examples.research.duet.d4.witness "$work/witness-0" --panel 0
python3 -BS -m examples.research.duet.d4.witness "$work/witness-1" --panel 1
python3 -BS -m examples.research.duet.d4.witness_dependency "$work"
data=examples/research/duet/d4/data/witness
cmp "$work/witness-0/rows.csv" "$data/development.csv"
cmp "$work/witness-1/rows.csv" "$data/fresh.csv"
cmp "$work/witness-selective/rows.csv" "$data/interruptions.csv"
```

The two CPU builds matched byte for byte across 151,054 decisions in
2,048 primary copies and 100,830 decisions in 1,280 follow-up copies per
build. The primary panels took 3.230 and 1.322 seconds on the first build,
2.380 and 2.276 on the alternate, excluding compilation and offline audit.
The follow-up took 7.501 and 13.778 seconds including audit and excluding
compilation. No GPU work. Source inputs include the D4 build and habitat
at fe5710f and the witness files in this directory's revision.

`first_change` is the zero-based tick of the first winner difference
against intact, or −1. In the primary files only latest-only records this
comparison. `altered` counts private score changes under the intervention.
`triggers` counts scheduled restrictions in the selective comparison.
`feedback` counts survived gatherings and `negative` counts the spoiled
subset. `travel` includes the base movement action and physical surcharge.
The ledger also charges one per gather. The following SHA-256 digests
refer to uncompressed step tapes and transformed source lists.

| Object | SHA-256 |
| --- | --- |
| Development main sources | `407f85f27f0da3a3d40c4db0f00758d1039653a58f3ec741e5dc752669339ab2` |
| Development alt sources | `cdbbfd0a85972ae7d4bb38b6bb4f517390744482f100af5bb1501992f9ac61d8` |
| Development tape0 | `1249ccfd9514d5676c96974fb9e4bd9afa5b11b85fb895779b0239559bf031f8` |
| Development tape64 | `9bae4d2617e991809766043a41bcc1a7732af70d8e2e600ff8fe459d65dfd5ef` |
| Fresh tape0 | `86402b591c3217f810779347e5880be67709c59ab72c0550c182b7a71ef0af5d` |
| Fresh tape64 | `e516788a4c34b680734abedd7e21ebf6ee6b3624d54b33a2ff901a26c31e02ca` |
| Selective main sources | `e30a200ad656615a9916b09ccfff2b7bc02209ee4b5bdf7fec35bb91d31423ad` |
| Selective alt sources | `30b51b570c03798843336c6d0981d8d05f04cf594cab86fdd07fbcee00a757b7` |
| Selective tape0-0 | `513cb3ebd798f0552b5d9bb01e1b9717027441f60b00702741b162935cd94c8a` |
| Selective tape0-64 | `713642705727b784fa32eeee53ff94b26bf3ca219f21def142c00b4f842dce4b` |
| Selective tape1-0 | `b9fefbbdb35c2cfa9fc71b2436f8b02f5791a222913cdd9afc9d83769aa21c55` |
| Selective tape1-64 | `5ef2a5a5046710ef1abbfd856efc39c41bacac18e0a6c6068a9b4ee3aaabc996` |
