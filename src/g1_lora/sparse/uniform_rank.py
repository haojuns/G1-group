from __future__ import annotations


def uniform_rank_modules(candidates: list[str], rank: int) -> tuple[list[str], int]:
    if rank <= 0:
        raise ValueError("rank must be a positive integer.")
    return list(candidates), int(rank)
