# Two separate carriers reassembled the missing pair

[Prediction](RETURN.md) · [Window](README.md) · [Descent record](recovery.json)

At tick 59,308 the last individual carrying the pair died. At tick
59,364 two individuals, 177524 and 178253, had child 178431. These
two parents were alive for **every one of the 56 intervening population
boundaries**. Neither matched the old diagnostic. One of the four
labelled donations between them worked, and it was the one transmitted.
Two other contacts during the gap could have supplied the exact pair
but did not.

One physical strand in the returning pair had passed through the first
matching carrier, 176011. The other had never passed through a matching
individual. The first prediction passed and the stronger claim that
both strands traveled through one earlier match failed. The pair was
reassembled under frozen mutation, using whole strands. No acquired
hidden state needed to be transmitted.

| Individual | Birth | Removal | Ticks | Onward donations | Earlier matches on either strand path |
|---|---:|---:|---:|---:|---|
| 176011 | 58,550 | 58,944 | 394 | 8 | None |
| 176068 | 58,570 | 58,667 | 97 | 0 | 176011 |
| 176236 | 58,616 | 59,010 | 394 | 2 | 176011 |
| 177123 | 58,911 | 59,305 | 394 | 3 | 176011, 176236 |
| 178280 | 59,303 | 59,308 | 5 | 0 | 176011, 176236, 177123 |
| 178431 | 59,364 | 59,370 | 6 | 0 | 176011 |

Only three individuals lived long enough for 305 decisions. Only those
three reproduced. The returning child could never have made the long
delayed choice in its own life. What returned was an inherited controller
that could produce the response under the original fixed inputs.
This distinction also limits what the [actual histories](EXPRESS.md)
can tell us.

Use the [verified recordings](README.md) and run from repository root.

```sh
m=examples.research.duet.autopilot.lifetime.retention.parentage.assembly.access.window
python3 -BS -m unittest "$m.test_recovery"
python3 -BS -m "$m.recovery" --work "$work" --observations "$observations"
```
