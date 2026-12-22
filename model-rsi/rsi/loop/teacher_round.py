"""Shopping 整轮初采后，教师批量定位首错，Best 只续写一次。"""
from .controller import log, same_or_write
from .files import make_adapter, read, tasks, write
from .mixture import build_mix
from rsi.correction.failed_sources import select_sources
from rsi.correction.teacher_requests import check_call_limit, diagnose


def finish_round(path, job, execute, allow_calls):
    cfg = job["config"]
    adapter = make_adapter(cfg)
    direct = {}
    # 正式目录形如 r003/train。独立 probe 没有轮次编号。
    label = path.parent.name
    number = int(label[1:]) if label.startswith("r") and label[1:].isdigit() else None
    selection = select_sources(path, cfg, [number], adapter, direct=direct, current_job=job)
    same_or_write(path / "selection.json", selection)
    rows = selection["items"]
    initial = read(path / "initial.json")
    total = initial["total"]
    if (selection["counts"]["sampled"] != total or len(direct) != initial["counts"].get("direct", 0)
            or total != min(job["limit"] or cfg["sizes"]["train"], cfg["sizes"]["train"])):
        raise ValueError("初采题数或直接成功数量不一致")
    log(f"初采 | {total} 题 | 直接成功 {len(direct)} | 可交给教师 {len(rows)}")
    teacher = path / "teacher"
    # 请求额度只用于付费阶段。已完成的教师回执可直接恢复，不重新请求。
    if rows and not (teacher / "summary.json").exists():
        check_call_limit(rows, allow_calls)
        pool = {task["task_id"]: task for task in tasks(cfg, "train")}
        diagnose(teacher, cfg["teacher"], rows, path, pool, allow_calls)
    if rows and read(teacher / "summary.json")["total"] != len(rows):
        raise ValueError("教师诊断条数与错例不一致")
    repaired = path / "repaired"
    if not (repaired / "summary.json").exists():
        execute(repaired, "rsi.loop.repair_worker", path, "--round")
    stats = read(repaired / "summary.json")
    if stats["total"] != len(rows):
        raise ValueError("纠正阶段遗漏了错例")
    mix = build_mix(repaired, path, direct, adapter, cfg["direct_success_ratio"], job["seed"])
    success = stats["counts"].get("repaired", 0)
    attempted = success + stats["counts"].get("failed", 0)
    unmatched = total - len(direct) - attempted
    # counts 统计整轮采样，examples 和 mix 单独记录实际入库量。
    summary = dict(split="train", total=total, initial_success=len(direct), initial_accuracy=len(direct) / total,
                   initial_failed=total - len(direct), repair_attempted=attempted, repair_success=success,
                   repair_success_rate=success / attempted if attempted else None, unmatched=unmatched,
                   accepted_rate=mix["examples"] / total, positions=stats["positions"],
                   terminal_corrections=stats["terminal_corrections"],
                   counts=dict(direct=len(direct), repaired=success, failed=attempted - success, unmatched=unmatched),
                   **mix)
    write(path / "summary.json", summary)
