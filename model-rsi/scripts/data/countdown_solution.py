"""Countdown 只在冻结训练题时生成参考动作。"""
from functools import lru_cache
from hashlib import sha256


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def task_id(nums, target):
    key = f"{tuple(sorted(nums))}:{target}"
    return "countdown-" + sha256(key.encode()).hexdigest()[:16]


def _positive(value):
    return type(value) is int and value > 0


def _combine(a, b):
    yield "+", a + b
    yield "*", a * b
    if a > b:
        yield "-", a - b
    if a % b == 0:
        yield "/", a // b


@lru_cache(maxsize=64)
def _witnesses(nums):
    """One witness per reachable value. Equal input numbers occupy distinct bits."""
    tables = {}
    for mask in range(1, 1 << len(nums)):
        if mask & (mask - 1) == 0:
            tables[mask] = {nums[mask.bit_length() - 1]: ()}
            continue
        found = tables[mask] = {}
        left = (mask - 1) & mask
        while left:
            right = mask ^ left
            # Visiting both orders covers noncommutative operations.
            for a, actions_a in tables[left].items():
                for b, actions_b in tables[right].items():
                    for op, value in _combine(a, b):
                        if value not in found:
                            found[value] = (*actions_a, *actions_b, f"{a} {op} {b} = {value}")
            left = (left - 1) & mask
    return tables[(1 << len(nums)) - 1]


def solve(nums, target):
    """Blind exact oracle, returning a legal solution or None."""
    _check(isinstance(nums, (list, tuple)) and 1 <= len(nums) <= 4 and all(map(_positive, nums))
           and _positive(target), "Illegal solver input")
    witness = _witnesses(tuple(sorted(nums))).get(target)
    return None if witness is None else list(witness)
