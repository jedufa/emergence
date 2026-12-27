# Refine the winner bound with the simulator's actual tie rule

The [earlier design](../CHOICES_PLAN.md) intentionally allowed arbitrary
tie resolution. Its strict test produced 72 forced changes in the
relative arm. We subsequently observed that the selected host mask
keeps the first maximum. A review of the alternative winner alone
suggested up to 117 certifiable changes, with 76 definite replacements
by that alternative. These are exploratory checks on the same records.

Use all 54 archived decisions again. Verify the actual flag mask,
integer scoring rule and ordering before using the tighter analysis.
For each observation with winner i and vector M, every competitor j
gives a lower bound on unknown native score differences

    N[i] − N[j] ≥ M[j] − M[i] + (j < i)

where the last term is one when a tie would prefer j. Combine both
known winners and each of the seven possible new winners. Reject a
candidate only on a contradictory cycle. Check surviving candidates
against an explicit example assignment of native scores. These
assignments are mathematical witnesses and need not be reachable
from native policy features. All actual scores must satisfy the
constraints. Thus exclusion certifies impossibility, and a sole
remaining candidate certifies a particular winner.

Show all four arms, plus physical transfer where the edited motor
changes only its own contribution and the template debit stays
fixed. This differs from a correction multiplier which acts on
both signs. Record both weaker and stronger bounds. Keep only the
original paired constraints for each record. Report duplicate
events by field, step and identity, and repeat counts for identical
phased scores and inputs. Do not treat proposals as independent trials.
