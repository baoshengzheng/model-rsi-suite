"""学生初采子进程。只保存训练轨迹，严格判分留给后续工具。"""
from pathlib import Path
import sys

from rsi.loop.engine import Policy, _check_trace, task_seed
from rsi.loop.files import make_adapter, read, tasks, write


def collect_raw(job, adapter, policy=None):
    cfg = job["config"]
    if job["split"] != "train" or job["limit"] is not None or cfg["sampling"]["correction"] != "teacher_step":
        raise ValueError("此入口仅支持 Shopping 全量训练初采")
    output = Path(job["output"])
    total = cfg["sizes"]["train"]
    done = 0
    for index, task in enumerate(tasks(cfg, "train")):
        path = output / "tasks" / f"{index:05d}" / "sample.json"
        if path.exists():
            # 中断后跳过已落盘的任务，逐题随机种子不受恢复位置影响。
            _check_trace(adapter, task, read(path))
        else:
            # 全部轨迹已存在、仅缺阶段标志时，无须重新加载权重。
            if policy is None:
                policy = Policy(cfg, job["adapter"])
            seed = task_seed(job["seed"], task["task_id"])
            trace = adapter.sample(adapter.question(task), policy.start(seed, True))
            _check_trace(adapter, task, trace)
            write(path, trace)
        done += 1
        if done == 1 or done % 10 == 0 or done == total:
            write(output / "progress.json", dict(split="train", phase="sample", done=done, total=total))
            print(f"保存初采轨迹 | {done}/{total}", flush=True)
    if done != total:
        raise ValueError("训练题单数量与冻结协议不符")
    write(output / "raw.json", dict(split="train", total=total))


if __name__ == "__main__":
    job = read(sys.argv[1])
    cfg = job["config"]
    adapter = make_adapter(cfg)
    collect_raw(job, adapter)
