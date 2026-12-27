# Two physical ways to remember one reading

In the first 45 complete origins of [the unrestricted panel](FLEXIBLE_PLAN.md), both simple and cyclic circuits contained the exact comparison. At ordinary eligibility in the centered arm, 11 hosts had a majority using the simple case, and 12 had a majority using the cyclic case. This motivated a descriptive replay of the **entire** panel for the two unrestricted signed designs without intercepts (models 0 and 1). The old development origin zero was used to test the replay.

## Exhaustive classification

Let the highlighted unit have state h, the other k. Write their updates before clipping as

    h′ = u x + a h + b k
    k′ = v x + c h + d k

where x is the single raw or centered reading and all coefficients lie in {−1, 0, 1}. The [enumerator](enumerate_paths.py) checks exactly 729 input and wiring patterns. Two successive linear updates are fully determined by responses to the four basis vectors for h, k, previous and current reading. Look for an output equal to current minus previous, up to sign, independent of both earlier internal values.

There are eight patterns of each of two kinds after counting unit swaps and sign conventions. Neither frequency is a prediction about random mutation. Silent alleles, expression and selection induce a different distribution.

* Direct. The other unit receives the level and stores it. The comparison unit uses the current level and the earlier stored value. The partner now represents the current level up to sign.
* Loop. Only the comparison unit receives the level. It has a negative self link, the other a positive self link and their cross links have opposite signs. The partner now represents the previous level up to sign. Two updates cancel all influence from the older state in the unclipped system.

The finite state bound can break the calculation. Check actual and alternative probe states against these identities. This enumeration targets a sufficient exact computation. Other circuits can still switch behavior with previous input.

## Replay

Run [anatomy.py](anatomy.py) with [anatomy.cpp](anatomy.cpp) on all 96 original source and host keys at each input offset. Compare every original demographic, energy and action probe counter in the six source and two ordinary intact host intervals with the completed flexible.csv (1,536 rows). No new worlds count as independent evidence. Do not mix in the four development keys.

Use the same matched gain and loss probes as [the original decision rule](PLAN.md) on real post-update states. Count gather-only-after-gain and the converse for each kind of exact channel. Repeat these choices with only the comparison channel held at zero, preserving the other channel. Then retain the real comparison but force the partner to respond to the fixed current level with its own sign convention, removing previous information there. All probes affect scoring for the current counterfactual only. Count changes to a gain-only response within decisions. Keep the first numerically verified example with such a change per origin, interval and type. Include the committed tick, individual identifier, coefficients, actual pair of readings, intake, internal values, both alternative actions and the two modified gather masks (bit zero after loss and bit one after gain).

Report all types and both observation windows. These are repeated decisions sampled in existing populations. Counts describe mechanism without estimates of independent replication from pooled actions. The comparison with earlier outcomes remains conditional on this selection of models.

Run `python enumerate_paths.py > paths.csv` and `python anatomy.py anatomy.csv --flexible flexible.csv --jobs 2` from this directory. Use `--score-only` for the final counter check alone.
