"""常规迭代和独立实验共用的教师纠正回放。只监督纠正动作与后续成功动作。"""
from collections import Counter
import json
from pathlib import Path

from rsi.loop.controller import log
from rsi.loop.engine import Policy, task_seed
from rsi.loop.files import digest, make_adapter, read, tasks, write
from .failed_sources import load_trace
from .shopping_teacher import action_for


def replay_one(folder, row, trace, task, teacher, adapter, client):
    if (teacher["task_id"] != row["task_id"] or teacher["source"] != row["sha256"]
            or trace["trajectory_id"] != row["trajectory_id"]):
        raise ValueError("教师结果与错例来源不符")
    if teacher["status"] != "diagnosed":
        return dict(outcome=teacher["status"])
    fix = action_for(teacher["diagnosis"])
    path = folder / "branch.json"
    if path.exists():
        branch = read(path)
    else:
        branch = adapter.apply_correction(task, trace, client, fix)
        if branch is None:
            return dict(outcome="replay_mismatch", step=fix.step)
        error = adapter.infrastructure_error(branch)
        if error:
            raise RuntimeError(f"环境故障，暂停恢复 | {error}")
        write(path, branch)
    if (branch["task_id"] != task["task_id"] or branch["source_trajectory_id"] != row["trajectory_id"]
            or branch["corrected_step"] != fix.step or branch["supervise_from_step"] != fix.step):
        raise ValueError("纠正分支或掩码错位")
    outcome = "repaired" if adapter.success(branch) else "failed"
    return dict(outcome=outcome, step=fix.step, terminal=branch["terminal_correction"])


def replay(root, *, current_round=False):
    if current_round:
        job = read(root / "job.json")
        cfg, source, seed, parent = job["config"], root, job["seed"], job["adapter"]
        out = root / "repaired"
    else:
        protocol = read(root / "protocol.json")
        cfg, source = protocol["config"], Path(protocol["source"])
        seed, parent = protocol["settings"]["training"]["seed"], None
        out = root / "train"
    adapter = make_adapter(cfg)
    pool = {t["task_id"]: t for t in tasks(cfg, "train")}
    items = read(root / "selection.json")["items"]
    out.mkdir(exist_ok=True, parents=True)
    partial = out / ".train.partial"
    model = None
    counts, positions, successful = Counter(), Counter(), Counter()
    supervised, terminal = 0, 0
    with partial.open("w", encoding="utf-8") as stream:
        for i, row in enumerate(items, 1):
            key = row["task_id"]
            task = pool[key]
            folder = out / "tasks" / str(key)
            result = folder / "result.json"
            teacher_path = root / "teacher" / str(key) / "result.json"
            if not result.exists():
                trace = load_trace(source, row)
                teacher = read(teacher_path)
                if teacher["status"] == "diagnosed" and model is None:
                    model = Policy(cfg, parent)
                client = model.for_repair(task_seed(seed, key)) if model else None
                record = replay_one(folder, row, trace, task, teacher, adapter, client)
                write(result, dict(record, task_id=key, teacher_sha256=digest(teacher_path)))
            record = read(result)
            if record["task_id"] != key or record["teacher_sha256"] != digest(teacher_path):
                raise ValueError("续跑时教师记录发生变化")
            counts[record["outcome"]] += 1
            if "step" in record:
                positions[record["step"]] += 1
            if record["outcome"] == "repaired":
                branch = read(folder / "branch.json")
                example = adapter.supervision(branch)
                if (branch["source_trajectory_id"] != row["trajectory_id"] or example["task_id"] != key
                        or example["supervise_from_step"] != record["step"]):
                    raise ValueError("训练样本来源或监督掩码不符")
                successful[record["step"]] += 1
                terminal += int(record['terminal'])
                supervised += example["supervised_actions"]
                stream.write(json.dumps(example, ensure_ascii=False, sort_keys=current_round) + "\n")
            if i == 1 or i % 10 == 0 or i == len(items):
                write(out / "progress.json", dict(done=i, total=len(items), counts=dict(counts)))
                log(f"纠正回放 | {i}/{len(items)} | {dict(counts)}")
    path = out / "train.jsonl"
    partial.replace(path)
    write(out / "summary.json", dict(total=len(items), counts=dict(counts), examples=counts["repaired"],
                                     supervised_actions=supervised, positions=dict(positions), terminal_corrections=terminal,
                                     successful_positions=dict(successful), data_sha256=digest(path)))
