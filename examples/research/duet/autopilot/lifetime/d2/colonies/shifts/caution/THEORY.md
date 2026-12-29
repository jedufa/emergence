# What changes in the long run?

[Plan](LIMIT.md) · [Derivation check](limit.py) · [Exact fractions](limit.json)

With independent food changes and slow rule shifts, the pending bit
pays for at most **0.1052 extra energy per tick** against the free
switch in the [stationary model](../theory/RATES.md). There is no
extra budget at zero food noise or when every gap chooses a fresh fair
rule. A fee of 1/8 exceeds the calculated budget at all six tested
rates. Here the animal never dies. The [finite study](README.md)
separately keeps the physical cost of orienting, mistakes and death.

## Start just after a meal

All three controllers gather on exactly one of two fair cues. Each
signed offer therefore has an independent half chance of being a meal,
even given the complete past and current hidden conditions. A meal
corrects the preference immediately. Define agreement of the guessed
and true rule just after a meal to be +1 if they match and −1 otherwise.
Let its stationary mean be U.

Count signed offers through the next meal as N and intervening gaps as K.
Then N takes positive integer values with probability 2⁻ᴺ. Conditional
on N, K is binomial with N trials and gap probability h. Each following
gap changes the actual rule with probability q. Each following signed
offer flips food independently with probability p. Write r = 1 − 2q
and t = 1 − 2p.

Let X and Y be sign and rule agreement immediately before the next meal.
A gap prediction error multiplies X by the current rule agreement.
Each change of actual rule multiplies every later rule agreement by −1,
including at the gap where it occurred. Thus among K gaps, alternating
rule flips enter the sign product an odd number of times. Each independent
food flip enters once. Conditional on N and K this gives

* For even K, mean X is tᴺ r^(K/2) and mean XY is U tᴺ r^(K/2).
* For odd K, mean X is U tᴺ r^((K+1)/2) and mean XY is tᴺ r^((K−1)/2).
* Mean Y is U rᴷ for either parity.

Toggling on loss gives agreement XY after the meal. Keeping the guess
gives Y. All three toggle on losses after odd counts. Write A for the
expectation of tᴺ r^((K−1)/2) over odd counts, with zero contributed by
even counts. Write B for the expectation of tᴺ r^(K/2) over even counts,
with zero contributed by odd counts. Then U = A + b U, where

* Switch has b = B.
* Pending replaces the zero-gap contribution in B with the probability
  of zero gaps, protecting the guess when no evidence about gaps arrived.
* Parity replaces the entire even contribution with the expectation
  of rᴷ on even counts. Use B evaluated at t = 1 and r replaced by r².

This separates two effects. Pending improves the coefficient over
switch by the expectation of (1 − tᴺ) on zero gaps. The difference
between parity and pending is the expectation of rᴷ − tᴺ r^(K/2)
on positive even counts. That expression can be positive or negative.
On the tested slow-change grid, parity fares worse in quiet worlds
and better in noisy worlds.

## Evaluate the averages

The probability generating function for the weighted gap count is

    E[t^N z^K] = t (1 − h + h z) / (2 − t (1 − h + h z)).

For a first return, condition on a gap immediately before the final
offer. The corresponding function has numerator t z and the same
denominator. Splitting each series into its odd and even powers gives,
with a = 2 − t (1 − h) and D = a² − (t h)² r,

    A = 2 t h / D                  B = 2 a / D − 1
    A_return = t a / D             B_return = t² h r / D.

The recurrence gives U = A / (1 − b). Ordinary signed accuracy is
(1 + B + r U A) / 2. Because the current gathering chance is always
half, the pre-meal agreement has the same distribution as at a random
signed offer. For first-return accuracy substitute the two return
coefficients in the accuracy formula, leaving U unchanged.

On average a signed offer and its possible blank use 1 + h ticks.
Upkeep costs that much, gathering costs another half on average, and
the mean food payment is 4 (B + r U A). Divide the balance by 1 + h.
Any fixed fee per tick subtracts directly in this immortal model.

An independent check enumerates actual sensory choices, signed meal
outcomes, gaps and unrelated food changes. It verifies that all four
hidden label choices collapse to the same transition law on relative
errors and the extra flag. Solving stationary balance in fractions
reproduces both accuracies, post-meal rule agreement and energy for all
18 policy and rate combinations. The [earlier solution](../theory/rates.py)
also checks switch and parity in the unit tests.

## Additional algebra after seeing the results

At the tested noise p = 1/32 and h = 1/5 the two eight-state rules
exchange rank at **q ≈ 0.11092752**. This follows from the same formulas.
It is an extrapolation for the stationary model only. No new physical
tests at this rate were performed.

In detail, put c = 1 + h. Subtract the pending carry coefficient b
from the parity coefficient. The shared zero-gap term cancels, leaving

    2 h² r [r / (c (c² − h² r²)) − t² / (a (a² − t² h² r))].

For 0 < r ≤ 1, all outside factors and denominators are positive.
With t = 15/16 the numerator after removing denominators and multiplying
by 5120 is 10000 r − 9 r² − 7776. It increases strictly on [0,1] and
has exactly one root there. Since U = A / (1 − b), a greater carry
coefficient improves accuracy and energy. Parity wins below the stated
rule change probability, pending wins above it until q = 1/2, and then
all first returns are unpredictable. The [test](test_caution.py)
checks the factorization at the tested rates and brackets the root.
