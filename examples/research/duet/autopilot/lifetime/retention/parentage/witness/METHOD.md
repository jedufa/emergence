# Verifying the delayed parent decision

[Result](README.md) · [Audit plan](PLAN.md) · [Aggregate checks](summary.json)

## Public tests

Run from the repository root. The tests use the published aggregate
counts, repository archive and synthetic boundary cases. No prior
local capture is required.

```sh
python3 -BS -m unittest examples.research.duet.autopilot.lifetime.retention.parentage.witness.test_witness
```

These tests check source hashes, exposure counts, clipping, controller
arithmetic, settlement rules and private workspace restrictions. The
full historical check below independently recomputes the observations.

## Private historical verification

The following command requires the native CPU build environment.
Use an owner-only temporary directory outside the checkout. The
context manager removes it after verification. No observations are
written into the source tree.

```sh
python3 -BS - <<'PY'
from tempfile import TemporaryDirectory
from examples.research.duet.autopilot.lifetime.retention.parentage.witness import native, run

with TemporaryDirectory() as work:
    run.verify(native.capture(work))
print('Historical aggregate verified')
PY
```

The two disposable builds observe the original assignment. Each must
match archived population states, ordered births, strand transmission,
endpoint choices and comparisons. The additional observations must
agree byte for byte. A digest binds those checks before any aggregate
comparison. There is no public export step.

The analysis recovers the private controller from both donations.
It checks sparse and dense recurrences, the ordinary motor calculation
and the actual seven-way winner on each choice. All changed readings
are tested on private copies. Calculation stops at the first changed
winner or the selected decision.

For the physical check, both actions leave the actor in place.
The actor survives under either energy outcome. The calculation
reconstructs eligible partners, mutual choices, vacant sites and
competition for space from the same post-movement roster. It checks
every recorded settlement before evaluating the immediate effect of
the alternative action. A reused numeric child ID cannot establish
the same family in two different settlements.
