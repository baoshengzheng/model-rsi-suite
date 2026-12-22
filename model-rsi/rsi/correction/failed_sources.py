"""只读训练题初采。按题号选择原始失败分支和直接成功候选，不读历史纠正结果。"""
from collections import Counter
from pathlib import Path

from rsi.loop.engine import task_seed
from rsi.loop.files import digest, read, tasks


def select_sources(source, cfg, rounds, adapter, *, direct=None, current_job=None):
    """默认读取 R00 历史轮次。传入 current_job 时核对当轮任务及父模型。"""
    train = list(tasks(cfg, "train"))
    selected = {}
    counts = Counter()
    if current_job:
        train = train[:current_job.get("limit") or len(train)]
    for number in rounds:
        directory = source if current_job else source / f"r{number:03d}/train"
        job = read(directory / "job.json")
        if current_job:
            if job != current_job or job["split"] != "train" or job["config"] != cfg:
                raise ValueError("当前采样任务不符")
            seed = job["seed"]
        else:
            meta = read(directory / "summary.json")
            seed = (cfg["seed"] + number) % 2**32
            if (job["split"] != "train" or job["adapter"] is not None or job["config"] != cfg
                    or job["seed"] != seed or job["limit"] is not None or meta["total"] != len(train)):
                raise ValueError(f"{directory} 不是同一 R00 的完整训练初采")
        for i, task in enumerate(train):
            key = task["task_id"]
            folder = directory / "tasks" / f"{i:05d}"
            result = read(folder / "result.json")
            if result["task_id"] != key or result["seed"] != task_seed(seed, key):
                raise ValueError(f"初采题号或种子错位 | {folder}")
            counts["sampled"] += 1
            if result["initial_success"]:
                # 同一题在多轮中可能多次成功。固定最早一条，排除曾入选教师的错题。
                if direct is not None:
                    direct.setdefault(key, folder / "sample.json")
                continue
            counts["failed"] += 1
            path = folder / "sample.json"
            trace = read(path)
            if (trace["task_id"] != key or adapter.success(trace) or trace.get("corrected_step")
                    or adapter.infrastructure_error(trace)):
                raise ValueError(f"非原始模型错例 | {path}")
            reward = (trace.get("terminal_result") or {}).get("reward_detail") or {}
            if reward.get("reward_valid") is False or reward.get("reward_type") == "reward_unverifiable":
                counts["unverifiable"] += 1
                continue
            counts["eligible"] += 1
            # 不根据旧续写是否成功来挑样。优先无守卫拒绝的轨迹，其次选最早一轮。
            blocked = len(trace.get("blocked_tool_calls") or [])
            if key not in selected or blocked < selected[key]["blocked"]:
                selected[key] = dict(task_id=key, source_round=number, blocked=blocked,
                                     sample=str(path.relative_to(source)), sha256=digest(path),
                                     trajectory_id=trace["trajectory_id"])
    rows = [selected[t["task_id"]] for t in train if t["task_id"] in selected]
    counts.update(selected=len(rows), with_guard=sum(bool(r["blocked"]) for r in rows))
    if direct is not None:
        for key in selected:
            direct.pop(key, None)
    return dict(counts=dict(counts), items=rows)


def load_trace(source, row):
    path = Path(source) / row["sample"]
    if path.name != "sample.json" or not path.resolve().is_relative_to(Path(source).resolve()):
        raise ValueError("错例路径越界")
    if digest(path) != row["sha256"]:
        raise ValueError(f"错例在冻结后变化 | {path}")
    trace = read(path)
    if trace["task_id"] != row["task_id"] or trace["trajectory_id"] != row["trajectory_id"]:
        raise ValueError(f"错例来源错位 | {path}")
    return trace
