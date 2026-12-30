from __future__ import annotations

import math
from typing import Optional

class MultipliersMixin:
    def set_multipliers(
        self,
        *,
        food_spawn_mult: Optional[float] = None,
        action_cost_mult: Optional[float] = None,
        rest_cost_mult: Optional[float] = None,
    ):
        updates = {}
        for name, value in (
            ("food_spawn_mult", food_spawn_mult),
            ("action_cost_mult", action_cost_mult),
            ("rest_cost_mult", rest_cost_mult),
        ):
            if value is not None:
                numeric = float(value)
                if not math.isfinite(numeric):
                    raise ValueError(f"{name} must be finite")
                updates[name] = max(0.0, numeric)
        for name, value in updates.items():
            setattr(self, name, value)

    def reset_multipliers(self):
        self.food_spawn_mult = 1.0
        self.action_cost_mult = 1.0
        self.rest_cost_mult = 1.0
