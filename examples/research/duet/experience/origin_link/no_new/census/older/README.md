# Older readings sometimes changed scores with the third reading intact

We revisited all living endpoints of the [two true-input branches](../../README.md)
at 72,000. Ten ordinary populations had 4,703 agents. Twelve populations
with new mutations stopped at 57,600 had 6,006. Ten origins occur in
both sets. This is a post hoc census of saved states.

A through F denote actual balances from newest to sixth newest. Each
probe starts from the same real history. D→E supplies E in place of D.
F→E and C→B work the same way. **D→E and F→E leave C alone.** Nothing
was fed back to the world.

## Count the same agents first

With six readings and six memory rows, every probe was possible. The
entries count agents with a change in **any of the seven memory scores**.
The sign columns count changes in the sign of rest minus gather, including
changes to or from zero.

| Branch | Agents | C→B | D→E | F→E | C→B sign | D→E sign | F→E sign |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 1,605 | 316 | 102 | 3 | 194 | 14 | 1 |
| Frozen | 1,477 | 248 | 229 | 25 | 125 | 24 | 4 |

All 25 frozen F→E vector changes came from the 150 eligible agents of
origin **3869184017**. Four changed the contrast sign, all when A=B.
Among those 150, 65 matched all six [oriented expressions and contrast
weights](../../../../filters/inheritance/outputs/exceptions/terms.csv)
of the exceptional C→B history on a different field. Ten of those 65
changed scores under F→E. The [terminal sequences](../../../../filters/inheritance/outputs/exceptions/strands.csv)
of the two branches are disjoint. Both branches share a starting population.

## Include every agent eligible for each probe

The groups use the real A and B. Eligibility requires enough history
and width for the substituted reading. Unequal counts cases where the
replacement differs from the original value. Contrast counts any change
in rest minus gather, including changes in magnitude alone.

| Branch | A and B | Probe | Eligible | Unequal | Vector | Contrast | Sign |
|---|---|---|---:|---:|---:|---:|---:|
| Ordinary | Equal | C→B | 3,523 | 763 | 752 | 750 | 506 |
| Ordinary | Equal | D→E | 3,164 | 753 | 163 | 127 | 23 |
| Ordinary | Equal | F→E | 1,231 | 181 | 2 | 2 | 1 |
| Ordinary | Different | C→B | 1,096 | 298 | 210 | 206 | 90 |
| Ordinary | Different | D→E | 938 | 267 | 34 | 28 | 4 |
| Ordinary | Different | F→E | 374 | 228 | 1 | 0 | 0 |
| Frozen | Equal | C→B | 4,675 | 854 | 854 | 854 | 612 |
| Frozen | Equal | D→E | 4,111 | 796 | 276 | 176 | 40 |
| Frozen | Equal | F→E | 1,188 | 152 | 14 | 14 | 4 |
| Frozen | Different | C→B | 1,228 | 360 | 285 | 274 | 132 |
| Frozen | Different | D→E | 1,041 | 283 | 56 | 30 | 9 |
| Frozen | Different | F→E | 289 | 147 | 11 | 11 | 0 |

The [per-world counts](counts.csv) retain 54 ordinary and 63 frozen
agents too young for A versus B. For each probe, `n` equals `young`
plus `narrow` plus `eligible`. The minimum history and width are 3 and
3 for C→B, 5 and 4 for D→E, and 6 and 6 for F→E. `flip` requires opposite
nonzero signs. `common` restricts counts to six readings and six rows.
The two `common_match` columns count matches to the six expressions
and weights, then matches with changed scores.

Both replays apply clipping at every update. One eligible ordinary
agent showed clipping in the true state and all three replays. The
counts describe memory alone. They do not measure subsequent choices
or population outcomes. Agents share histories and ancestry.

## Verify

From the repository root with Python 3.10+ and the standard library,
the first command checks denominators and nested counts against the
published boundaries. The second uses the complete [raw run](../../REPLAY.md)
to check hashes, strand membership against entry, actual hidden states
and every probe. It regenerates the table byte for byte.

```bash
g=examples/research/duet/experience/origin_link/no_new
python3 -BS "$g/census/older/verify.py"
python3 -BS "$g/census/older/verify.py" --raw frozen-study
```
