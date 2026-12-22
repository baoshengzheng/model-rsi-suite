"""Build disjoint, reproducible Countdown task manifests from the pinned public Parquet."""

import hashlib
from functools import lru_cache
from itertools import combinations


CHECKSUM = "a1b37bea0f439c858b11b908daa682e521f13f9592f1866b08650f58b730d126"
EXAMPLE_GROUPS = {(2, 3, 4), (2, 3, 4, 5), (2, 3, 4, 9)}


def ensure_source(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError(f"Countdown 原始题库与冻结版本不同 | {path}")


def read_tasks(path):
    try:
        import pyarrow.parquet as parquet
    except ImportError:
        import duckdb

        cursor = duckdb.connect().execute("SELECT nums, target FROM read_parquet(?)", [str(path)])
        while rows := cursor.fetchmany(8192):
            yield from rows
        return
    for batch in parquet.ParquetFile(path).iter_batches(columns=["nums", "target"]):
        yield from zip(batch.column(0).to_pylist(), batch.column(1).to_pylist())


@lru_cache(maxsize=50000)
def results(a, b):
    small, large = sorted((a, b))
    options = {small + large, small * large}
    if large > small:
        options.add(large - small)
    if large % small == 0:
        options.add(large // small)
    return frozenset(options)


def solvable(nums, target):
    if len(nums) == 2:
        return target in results(*nums)
    for i, j in combinations(range(len(nums)), 2):
        rest = nums[:i] + nums[i + 1:j] + nums[j + 1:]
        for value in results(nums[i], nums[j]):
            if solvable(rest + (value,), target):
                return True
    return False


def split_for(group):
    bucket = int(hashlib.sha256(group.encode("ascii")).hexdigest(), 16) % 100
    if bucket < 80:
        return "mine"
    if bucket < 90:
        return "gate"
    return "regression" if bucket < 95 else "accept"
