# Two beginnings

Generate a self-contained HTML replay with two real histories and an
interactive explanation of the [comparison circuit](../origin_link/RESULTS.md)
found in a separate population. See [the family analysis](../families/RESULTS.md)
for the selection rule and the consequences of changing one birth.

From the repository root on little-endian Linux, with Python 3.10+
and g++ supporting C++20, use a fresh tape directory.

```bash
d=examples/research/duet/experience/cockpit
python3 -BS "$d/replay.py" Two_Beginnings.html --out recordings
```

With a copy of the [opening panel](../opening/README.md), add
`--panel results/opening/panel.csv` for the selection and exact row
checks. The optional command `node "$d/check.cjs" Two_Beginnings.html`
exercises play, stepping, ancestry, census and the calculator in a
Node 22+ test environment. It does not check the layout of a browser.

Open the generated file locally in a modern browser with JavaScript
and DecompressionStream support. Step from 7 to 8, tap a parent and
turn on the ancestry overlay. At 82 compare the offspring to the
ordinary birth at 89. Either timeline shows actual end-of-tick
positions and the preceding action. At high speed some ticks pass
between displays. Pausing and stepping exposes all the recorded
ticks. After extinction the recording stops.

The arithmetic tab lets you change past energy readings for an
isolated unit. It does not resimulate the world or predict an
agent's full action. No network connection or video codec is needed.
