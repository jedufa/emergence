"""Direct checks of legacy Python helpers using fixed inputs, no worlds or RNG."""
from types import SimpleNamespace


class FixedDraw:
    def __init__(self, value):
        self.value = value

    def random(self):
        return self.value

    def choice(self, steps):
        assert tuple(steps) == (-1, 1)
        return 1


def main():
    from agents.modular_genome_v1 import resolve_b2_caps
    from evolution.reproduction import _inherit_memory_dim, _mutate_memory_dim_step

    if not __debug__:
        raise RuntimeError("Enable assertions for this check.")
    for low, high in ((0, 8), (8, 16), (16, 32), (32, 64)):
        for a, b in ((low, high), (high, low)):
            x, y = SimpleNamespace(memory_dim=a), SimpleNamespace(memory_dim=b)
            assert _inherit_memory_dim(x, y, FixedDraw(0.9), 0.05) == low
    # The helper floors the probability. This does not imply all enclosing
    # simulation modes call the helper when mutation is disabled.
    assert _mutate_memory_dim_step(0, FixedDraw(0.001), 0) == 8
    assert _mutate_memory_dim_step(0, FixedDraw(0.002), 0) == 0
    assert _mutate_memory_dim_step(64, FixedDraw(0), 0.2) == 64
    default = resolve_b2_caps()
    assert default["max_modules_per_agent"] == 12
    assert default["max_connections_per_agent"] == 32
    print("Legacy helper checks passed for adjacent-parent ties, floor and caps.")


if __name__ == "__main__":
    main()
