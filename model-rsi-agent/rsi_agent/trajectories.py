"""从已保存的初采轨迹读取数据。索引只存题号、轨迹 ID 与摘要，不复制正文。"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from rsi.loop.controller import same_or_write
from rsi.loop.engine import _check_trace, task_seed
from rsi.loop.files import digest, read, tasks


def _read_raw(train, index, key):
    path = train / "tasks" / f"{index:05d}" / "sample.json"
    if path.resolve() != path.absolute():
        raise ValueError("训练轨迹不能来自链接路径")
    raw = path.read_bytes()
    trace = json.loads(raw)
    if (trace.get("task_id") != key or not trace.get("trajectory_id")
            or trace.get("split", "train") != "train"
            or any(k in trace for k in ("corrected_step", "source_trajectory_id", "supervise_from_step"))
            or not isinstance(trace.get("messages"), list) or not isinstance(trace.get("steps"), list)):
        raise ValueError(f"任务 {key} 缺少完整初采轨迹或来源错位")
    meta = dict(task_id=key, trajectory_id=trace["trajectory_id"], sha256=sha256(raw).hexdigest())
    return trace, meta


def index_trajectories(train, job):
    """逐条获取完整数据并固定顺序。此步不调用模型、模拟器或成功判定。"""
    total = job["config"]["sizes"]["train"]
    if job["split"] != "train" or read(train / "raw.json") != dict(split="train", total=total):
        raise ValueError("本轮初采尚未完成")
    items = []
    for i, task in enumerate(tasks(job["config"], "train")):
        _, meta = _read_raw(train, i, task["task_id"])
        items.append(meta)
    if (len(items) != total or len({r["task_id"] for r in items}) != total
            or len({r["trajectory_id"] for r in items}) != total):
        raise ValueError("轨迹缺失或题号、轨迹 ID 重复")
    path = train / "trajectories.json"
    same_or_write(path, dict(total=total, job_sha256=digest(train / "job.json"), items=items))
    return dict(total=total, index_sha256=digest(path))


def _index(train):
    path = train / "trajectories.json"
    if not path.is_file():
        raise ValueError("本轮尚未执行 get_trajectories")
    journal = train.parent / "agent.json"
    if journal.exists():
        # 分页查询和严格判分共同验证已提交的索引，防止调换轨迹顺序。
        saved = [e["result"]["index_sha256"] for e in read(journal)["events"] if e["tool"] == "get_trajectories"]
        if saved != [digest(path)]:
            raise ValueError("轨迹索引尚未提交或在取回后发生变化")
    data = read(path)
    job = read(train / "job.json")
    if (job["split"] != "train" or data["job_sha256"] != digest(train / "job.json")
            or data["total"] != len(data["items"]) or data["total"] != job["config"]["sizes"]["train"]):
        raise ValueError("轨迹索引与初采任务不符")
    return data["items"]


def iter_trajectories(train, items, indices):
    for i in indices:
        trace, meta = _read_raw(train, i, items[i]["task_id"])
        if meta != items[i]:
            raise ValueError(f"取回后第 {i + 1} 条轨迹发生变化")
        yield trace


def get_trajectories(train, *, task_id=None, offset=0, limit=1):
    """按任务 ID 或题单位置分页获取原始 JSON，供工具使用，不推进训练状态。"""
    if offset < 0 or not 1 <= limit <= 20:
        raise ValueError("offset 必须非负，limit 取 1 到 20")
    items = _index(train)
    if task_id is not None:
        if offset or limit != 1:
            raise ValueError("按 task_id 查询时不能同时指定分页范围")
        indices = [i for i, row in enumerate(items) if str(row["task_id"]) == str(task_id)]
        if len(indices) != 1:
            raise ValueError("未找到唯一的训练任务 ID")
    else:
        indices = range(offset, min(len(items), offset + limit))
    return dict(total=len(items), items=list(iter_trajectories(train, items, indices)))


def score_trajectories(train, job, adapter, number):
    """在判分时生成当轮错例清单。组装 SFT 时仍由原框架独立核对来源。"""
    items = _index(train)
    counts = Counter()
    selected = []
    stats = Counter(sampled=len(items))
    for i, trace in enumerate(iter_trajectories(train, items, range(len(items)))):
        key = items[i]["task_id"]
        _check_trace(adapter, items[i], trace)
        direct = adapter.success(trace)
        outcome = "direct" if direct else "failed"
        result = dict(task_id=key, seed=task_seed(job["seed"], key), initial_success=direct, outcome=outcome)
        same_or_write(train / "tasks" / f"{i:05d}" / "result.json", result)
        counts[outcome] += 1
        if direct:
            continue
        # 每道题只有一条初采，按题单顺序沿用已核对的轨迹摘要。
        stats["failed"] += 1
        reward = (trace.get("terminal_result") or {}).get("reward_detail") or {}
        if reward.get("reward_valid") is False or reward.get("reward_type") == "reward_unverifiable":
            stats["unverifiable"] += 1
            continue
        stats["eligible"] += 1
        selected.append(dict(items[i], source_round=number, blocked=len(trace.get("blocked_tool_calls") or []),
                             sample=str(Path("tasks") / f"{i:05d}" / "sample.json")))
    same_or_write(train / "initial.json", dict(split="train", total=len(items), counts=dict(counts)))
    stats.update(selected=len(selected), with_guard=sum(bool(row["blocked"]) for row in selected))
    same_or_write(train / "selection.json", dict(counts=dict(stats), items=selected))
    return dict(direct=counts["direct"], **stats)
