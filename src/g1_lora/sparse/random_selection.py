from __future__ import annotations

import random


def random_select_modules(
    candidates: list[str],
    fraction: float,
    seed: int = 42,
    min_selected: int = 1,
) -> list[str]:
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1].")
    rng = random.Random(seed)
    count = max(min_selected, round(len(candidates) * fraction))
    count = min(count, len(candidates))
    return sorted(rng.sample(candidates, count))
