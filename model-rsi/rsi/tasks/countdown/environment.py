"""Countdown 的数字池、动作执行与终局判分。"""
from functools import lru_cache
from itertools import combinations
import re


def _operations(a, b):
    values = {"+": a + b, "*": a * b}
    if a > b:
        values["-"] = a - b
    if a % b == 0:
        values["/"] = a // b
    return values


@lru_cache(maxsize=4096)
def _reachable(pool):
    """只检查初始题目可解性。交互时不透露中途是否走入死路。"""
    if len(pool) == 1:
        return frozenset(pool)
    answers = set()
    for i, j in combinations(range(len(pool)), 2):
        rest = pool[:i] + pool[i + 1:j] + pool[j + 1:]
        # 数字池已排序，大数在前覆盖所有合法的正数减法和整除。
        for value in _operations(pool[j], pool[i]).values():
            answers.update(_reachable(tuple(sorted(rest + (value,)))))
    return frozenset(answers)


def execute(pool, line):
    """返回错误类型或新数字池。每个操作数必须独立消耗一次。"""
    match = re.fullmatch(r"\s*([0-9]+)\s*([+*/-])\s*([0-9]+)\s*=\s*(-?[0-9]+)\s*", line)
    if not match:
        return "format", None
    left, op, right, claimed = match.groups()
    a, b = int(left), int(right)
    remaining = list(pool)
    try:
        remaining.remove(a)
        remaining.remove(b)
    except ValueError:
        return "operand_missing", None
    value = _operations(a, b).get(op)
    if value is None:
        return "illegal_op", None
    if value != int(claimed):
        return "arithmetic", None
    return None, tuple(sorted(remaining + [value]))


class Countdown:
    def __init__(self, nums: list[int], target: int):
        if type(target) is not int or target <= 0:
            raise ValueError("Expected a positive integer target")
        if len(nums) not in (3, 4) or any(type(n) is not int or n <= 0 for n in nums):
            raise ValueError("Expected three or four positive integers")
        self._nums = tuple(nums)
        self.target = target
        self.reset()
        if target not in _reachable(self._pool):
            raise ValueError("Unsolvable task")

    @property
    def nums(self) -> list[int]:
        return list(self._nums)

    @property
    def pool(self) -> list[int]:
        return list(self._pool)

    @property
    def history(self) -> list[str]:
        return self._history.copy()

    @property
    def done(self) -> bool:
        return self.termination is not None

    @property
    def success(self) -> bool:
        return self.termination == "success"

    def _observation(self) -> dict:
        return {"pool": self.pool, "done": self.done, "success": self.success}

    def reset(self) -> dict:
        self._pool = tuple(sorted(self._nums))
        self._history: list[str] = []
        self.termination: str | None = None
        return self._observation()

    def step(self, action: str) -> dict:
        if self.done:
            raise ValueError("Cannot act after termination")
        if not isinstance(action, str):
            raise TypeError("Countdown actions must be strings")
        error, after = execute(self._pool, action)
        self._history.append(action)
        if error:
            self.termination = error
        else:
            self._pool = after
            if len(after) == 1:
                self.termination = "success" if after[0] == self.target else "target_miss"
        return self._observation()

    def stop(self) -> dict:
        if not self.done:
            self.termination = "early_stop"
        return self._observation()

    def snapshot(self) -> dict:
        return {
            "environment": "countdown",
            "nums": self.nums,
            "target": self.target,
            "history": self.history,
            "pool": self.pool,
            "termination": self.termination,
        }
