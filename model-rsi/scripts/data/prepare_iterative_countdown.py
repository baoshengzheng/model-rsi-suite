"""从已固定的 Countdown 语料一次性导出 train、validation、test 题单。"""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import zip_longest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.data.countdown_solution import solve, task_id
from scripts.data.prepare_tasks import EXAMPLE_GROUPS, ensure_source, read_tasks, solvable, split_for


# 沿用历史题组边界，确保旧评测题不会成为新训练题。不再导出回归或复核题。
SPLITS = {"mine": "train", "gate": "validation", "accept": "test"}


def _rank(seed, key):
    return sha256(f"{seed}:{key}".encode()).digest()


def _draw(groups, split, count, seed):
    """同组不同目标至多选一个，交替取三数和四数题，某侧耗尽时继续取另一侧。"""
    buckets = [sorted((nums for nums in groups if len(nums) == size),
                      key=lambda nums: _rank(seed, nums)) for size in (3, 4)]
    selected = []
    for pair in zip_longest(*buckets):
        for nums in pair:
            if nums is None:
                continue
            targets = sorted(groups[nums], key=lambda t: _rank(seed, (nums, t)))
            target = next((t for t in targets if solvable(nums, t)), None)
            if target is None:
                continue
            row = dict(task_id=task_id(nums, target), nums=list(nums), target=target, split=split)
            if split == "train":
                # 原语料只有数字和目标。冻结一次可行参考解，后续各轮不在线求解。
                row["solution"] = solve(nums, target)
                if not row["solution"]:
                    raise ValueError(f"参考解生成失败 {row['task_id']}")
            selected.append(row)
            if len(selected) == count:
                return selected
    raise ValueError(f"{split} 可用题组不足，要求 {count}，实际 {len(selected)}")


def build_splits(rows, counts, seed):
    if set(counts) != set(SPLITS.values()) or any(n <= 0 for n in counts.values()):
        raise ValueError("必须指定 train、validation、test 的正数题量")
    pools = {name: defaultdict(set) for name in SPLITS.values()}
    for numbers, target in rows:
        nums = tuple(sorted(numbers))
        if nums in EXAMPLE_GROUPS:
            continue
        split = SPLITS.get(split_for(",".join(map(str, nums))))
        if split:
            pools[split][nums].add(target)
    return {name: _draw(groups, name, counts[name], seed) for name, groups in pools.items()}


def publish(output, splits):
    """完整写好三份题单才发布。重复执行时只接受内容完全相同的已冻结目录。"""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "frozen"
        staged.mkdir()
        for name, rows in splits.items():
            content = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
            (staged / f"{name}.jsonl").write_bytes(content)
        if output.exists():
            for item in staged.iterdir():
                saved = output / item.name
                if not saved.is_file() or saved.read_bytes() != item.read_bytes():
                    raise FileExistsError(f"已有题单不符，请使用新目录 {output}")
        else:
            staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="原始 Countdown Parquet 路径")
    parser.add_argument("--output", type=Path, required=True, help="三份 JSONL 题单的输出目录")
    parser.add_argument("--train", type=int, default=800)
    parser.add_argument("--validation", type=int, default=200)
    parser.add_argument("--test", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.source.is_file():
        parser.error(f"缺少已固定的 Countdown 语料 {args.source}")
    ensure_source(args.source)
    counts = {name: getattr(args, name) for name in SPLITS.values()}
    splits = build_splits(read_tasks(args.source), counts, args.seed)
    publish(args.output, splits)
    print(f"Countdown 题单已核对 | 目录 {args.output} | 数量 {counts} | 种子 {args.seed}")


if __name__ == "__main__":
    main()
