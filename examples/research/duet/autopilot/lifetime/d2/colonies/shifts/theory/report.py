"""Reproduce the deterministic certificates and exact probabilities with no simulator."""
import json
from . import exact, parity, proof, rates, rules


def build():
    code = rules.four_state_code()
    rules.check(exact.classify(code)==exact.TOGGLE, 'control mismatch')
    return {
        'scope': 'analytical controls, no birth or death, no release to selection',
        'single_blank_control_hex': format(code, '015x'),
        'parity_guard': parity.certificate(),
        'proof': {r: proof.verify(r) for r in ('switch','runs')},
        'intermeal_induction_nodes': {r: proof.verify_meal_law(r) for r in ('switch','runs')},
        'examples': proof.examples(),
        'stationary': rates.summary(),
        'code_space': exact.count(),
    }


if __name__ == '__main__':
    print(json.dumps(build(), indent=2, sort_keys=True))
