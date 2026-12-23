"""按题单合并完整初采轨迹。判分和只读查询共用同一份 JSONL。"""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from rsi.loop.controller import same_or_write
from rsi.loop.engine import task_seed
from rsi.loop.files import digest, read, tasks


TRAJECTORIES = "trajectories.jsonl"


def _read_sample(train, index, key):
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
    return trace, raw


def merge_trajectories(train, job):
    """一次只保留一条轨迹。所有题目核对通过后才发布文件，中断可重试。"""
    total = job["config"]["sizes"]["train"]
    if job["split"] != "train" or read(train / "raw.json") != dict(split="train", total=total):
        raise ValueError("本轮初采尚未完成")
    path = train / TRAJECTORIES
    if path.resolve() != path.absolute():
        raise ValueError("合并轨迹不能写入链接路径")
    task_ids, trace_ids = set(), set()
    checksum = sha256()
    tmp = NamedTemporaryFile(dir=train, prefix=".trajectories-", delete=False)
    try:
        with tmp:
            for i, task in enumerate(tasks(job["config"], "train")):
                key = task["task_id"]
                trace, raw = _read_sample(train, i, key)
                if key in task_ids or trace["trajectory_id"] in trace_ids:
                    raise ValueError(f"第 {i + 1} 条初采的题号或轨迹 ID 重复")
                task_ids.add(key)
                trace_ids.add(trace["trajectory_id"])
                # files.write 固定写一行 JSON 和换行。原样拼接，保留纠错阶段要核对的字节摘要。
                if not raw.endswith(b"\n") or raw.count(b"\n") != 1:
                    raise ValueError(f"任务 {key} 的 sample.json 不符合采样器单行格式")
                tmp.write(raw)
                checksum.update(raw)
            if len(task_ids) != total:
                raise ValueError("初采轨迹数量与训练题单不符")
            tmp.flush()
            os.fsync(tmp.fileno())
        if path.exists():
            if digest(path) != checksum.hexdigest():
                raise ValueError("已合并的轨迹与本次初采不一致")
        else:
            os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return dict(total=total, file=path.name, sha256=checksum.hexdigest(), job_sha256=digest(train / "job.json"))


def _legacy_rows(train, receipt):
    """旧轮次只提交了索引，按旧回执读取，不改写历史数据。"""
    path = train / "trajectories.json"
    if digest(path) != receipt["index_sha256"]:
        raise ValueError("旧版轨迹索引发生变化")
    data = read(path)
    if (data["job_sha256"] != digest(train / "job.json") or data["total"] != receipt["total"]
            or len(data["items"]) != data["total"]):
        raise ValueError("旧版轨迹索引与初采任务不符")
    for i, meta in enumerate(data["items"]):
        trace, raw = _read_sample(train, i, meta["task_id"])
        if trace["trajectory_id"] != meta["trajectory_id"] or sha256(raw).hexdigest() != meta["sha256"]:
            raise ValueError(f"第 {i + 1} 条初采轨迹发生变化")
        yield trace, raw


def _rows(train, total):
    """流式核对回执。调用方必须读至末尾，校验成功后才能返回数据或写判分结果。"""
    journal = train.parent / "agent.json"
    receipt = None
    if journal.exists():
        saved = [e["result"] for e in read(journal)["events"] if e["tool"] == "get_trajectories"]
        if len(saved) != 1 or saved[0]["total"] != total:
            raise ValueError("缺少本轮 get_trajectories 回执或轨迹数量不符")
        receipt = saved[0]
        if "index_sha256" in receipt:
            yield from _legacy_rows(train, receipt)
            return
        if receipt["file"] != TRAJECTORIES or receipt["job_sha256"] != digest(train / "job.json"):
            raise ValueError("合并轨迹与初采任务不符")

    path = train / TRAJECTORIES
    if not path.is_file() or path.resolve() != path.absolute():
        raise ValueError("缺少有效的 trajectories.jsonl，请检查 get_trajectories")
    checksum = sha256()
    count = 0
    with path.open("rb") as stream:
        for count, raw in enumerate(stream, 1):
            checksum.update(raw)
            try:
                trace = json.loads(raw)
            except ValueError as exc:
                raise ValueError(f"合并轨迹第 {count} 行不是有效 JSON") from exc
            if not isinstance(trace, dict) or "task_id" not in trace or not trace.get("trajectory_id"):
                raise ValueError(f"合并轨迹第 {count} 行缺少题号或轨迹 ID")
            yield trace, raw
    if count != total or (receipt and checksum.hexdigest() != receipt["sha256"]):
        raise ValueError("合并轨迹条数或文件摘要与回执不符")


def get_trajectories(train, *, task_id=None, offset=0, limit=1):
    """按任务 ID 或题单位置分页获取原始 JSON，供工具使用，不推进训练状态。"""
    if offset < 0 or not 1 <= limit <= 20:
        raise ValueError("offset 必须非负，limit 取 1 到 20")
    if task_id is not None and (offset or limit != 1):
        raise ValueError("按 task_id 查询时不能同时指定分页范围")
    job = read(train / "job.json")
    if job["split"] != "train":
        raise ValueError("仅读取训练初采轨迹")
    total = job["config"]["sizes"]["train"]
    items = []
    for i, (trace, _) in enumerate(_rows(train, total)):
        if task_id is not None:
            if str(trace["task_id"]) == str(task_id):
                items.append(trace)
        elif offset <= i < offset + limit:
            items.append(trace)
    if task_id is not None and len(items) != 1:
        raise ValueError("未找到唯一的训练任务 ID")
    return dict(total=total, items=items)


def score_trajectories(train, job, adapter, number):
    """在判分时生成当轮错例清单。组装 SFT 时仍由原框架独立核对来源。"""
    total = job["config"]["sizes"]["train"]
    counts = Counter()
    results, selected = [], []
    stats = Counter(sampled=total)
    for i, (trace, raw) in enumerate(_rows(train, total)):
        key = trace["task_id"]
        # 题号和顺序已在合并时与题单核对。环境异常不能计为学生答错。
        error = adapter.infrastructure_error(trace)
        if error:
            raise RuntimeError(f"服务异常 | task_id={key} | {error}")
        direct = adapter.success(trace)
        outcome = "direct" if direct else "failed"
        result = dict(task_id=key, seed=task_seed(job["seed"], key), initial_success=direct, outcome=outcome)
        results.append(result)
        counts[outcome] += 1
        if direct:
            continue
        stats["failed"] += 1
        reward = (trace.get("terminal_result") or {}).get("reward_detail") or {}
        if reward.get("reward_valid") is False or reward.get("reward_type") == "reward_unverifiable":
            stats["unverifiable"] += 1
            continue
        stats["eligible"] += 1
        selected.append(dict(task_id=key, trajectory_id=trace["trajectory_id"], sha256=sha256(raw).hexdigest(),
                             source_round=number, blocked=len(trace.get("blocked_tool_calls") or []),
                             sample=str(Path("tasks") / f"{i:05d}" / "sample.json")))
    # 只暂存小型判分记录，整份文件校验通过后再发布，避免半份错题清单。
    for i, result in enumerate(results):
        same_or_write(train / "tasks" / f"{i:05d}" / "result.json", result)
    same_or_write(train / "initial.json", dict(split="train", total=total, counts=dict(counts)))
    stats.update(selected=len(selected), with_guard=sum(bool(row["blocked"]) for row in selected))
    same_or_write(train / "selection.json", dict(counts=dict(stats), items=selected))
    return dict(direct=counts["direct"], **stats)
