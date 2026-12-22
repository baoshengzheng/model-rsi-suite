"""一次 GPU 子进程执行一个阶段，退出即释放显存。逐题恢复时不重做已提交的动作。"""
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

from .files import digest, make_adapter, read, resolve, tasks, write


def task_seed(seed, key):
    # 按任务派生种子，跳过已完成的题不会改变后面题目的随机序列。
    return int(sha256(f"{seed}/{key}".encode()).hexdigest()[:8], 16)


class Policy:
    """同一个模型服务采样和贪心续写。所有权重只从本地加载。"""
    def __init__(self, cfg, adapter):
        import torch
        from transformers import AutoModelForCausalLM, AutoModelForMultimodalLM, AutoProcessor, AutoTokenizer

        base = cfg["base"]
        multimodal = (Path(base) / "processor_config.json").exists()
        template = (AutoProcessor if multimodal else AutoTokenizer).from_pretrained(base, local_files_only=True)
        loader = AutoModelForMultimodalLM if multimodal else AutoModelForCausalLM
        model = loader.from_pretrained(base, dtype=torch.bfloat16, local_files_only=True,
                                       attn_implementation="sdpa", device_map={"": "cuda:0"})
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
        model.eval()
        factory = resolve(cfg["client"])
        sampling = cfg["sampling"]
        environment = dict(cfg["environment"], top_p=sampling["top_p"], top_k=sampling["top_k"])
        self.evaluation = factory(model, template, environment, sampling["evaluation_temperature"])
        self.continuation = factory(model, template, environment, sampling["continuation_temperature"])
        self.sampling = factory(model, template, environment, sampling["temperature"])

    def start(self, seed, train):
        import torch

        torch.manual_seed(seed)
        return self.sampling if train else self.evaluation

    def for_repair(self, seed):
        # 断点恢复可能跳过初采，为续写单独派生随机流。
        import torch

        torch.manual_seed(task_seed(seed, "continuation"))
        return self.continuation


def _check_trace(adapter, task, trace):
    if str(task["task_id"]) != str(trace["task_id"]):
        raise ValueError("轨迹与任务不匹配")
    error = adapter.infrastructure_error(trace)
    if error:
        # 环境故障不能算学生答错。当前任务不提交，恢复时重做未完成的分支。
        raise RuntimeError(f"服务异常 | task_id={task['task_id']} | {error}")


def collect_one(task, folder, seed, train, adapter, policy, *, initial_only=False):
    key = task["task_id"]
    original = folder / "sample.json"
    if not original.exists():
        # 原题参考动作只传给 repair，初始采样和两种评测均不可见。
        visible = adapter.question(task)
        trace = adapter.sample(visible, policy.start(seed, train))
        _check_trace(adapter, task, trace)
        write(original, trace)
    else:
        trace = read(original)
        _check_trace(adapter, task, trace)

    direct = adapter.success(trace)
    record = dict(task_id=key, seed=seed, initial_success=direct, outcome="direct" if direct else "failed")
    if train and not initial_only and not direct:
        branch_path = folder / "branch.json"
        branch = read(branch_path) if branch_path.exists() else adapter.repair(task, trace, policy.for_repair(seed))
        if branch is None:
            record["outcome"] = "unmatched"
        else:
            _check_trace(adapter, task, branch)
            if branch["source_trajectory_id"] != trace["trajectory_id"]:
                raise ValueError("续写分支指向其他初采轨迹")
            if not branch_path.exists():
                write(branch_path, branch)
            passed = adapter.success(branch)
            record.update(outcome="repaired" if passed else "failed",
                          corrected_step=branch.get("corrected_step", branch["supervise_from_step"]),
                          terminal_correction=bool(branch.get("terminal_correction")))
    if train and not initial_only:
        record["accepted"] = record["outcome"] in ("direct", "repaired")
    write(folder / "result.json", record)
    return record


def collect(cfg, split, output, seed, adapter, policy, *, limit=None):
    train = split == "train"
    # 教师按整轮失败清单批量诊断。此阶段只提交初采，混合模块在续写后构造唯一训练输入。
    initial_only = train and cfg["sampling"]["correction"] == "teacher_step"
    if limit and not train:
        raise ValueError("评测必须使用完整题单")
    total = min(limit, cfg["sizes"][split]) if limit else cfg["sizes"][split]
    counts = Counter()
    correct, actions, terminal, positions = [], 0, 0, Counter()
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    # 每次从逐题结果重建训练文件，意外中断也不会追加重复数据。
    partial = output / ".train.partial"
    with (partial.open("w", encoding="utf-8") if train and not initial_only else nullcontext()) as examples:
        done = 0
        for i, task in enumerate(tasks(cfg, split)):
            if i >= total:
                break
            key = task["task_id"]
            folder = output / "tasks" / f"{i:05d}"
            saved = folder / "result.json"
            current_seed = task_seed(seed, key)
            row = (read(saved) if saved.exists() else
                   collect_one(task, folder, current_seed, train, adapter, policy, initial_only=initial_only))
            if row["task_id"] != key or row["seed"] != current_seed:
                raise ValueError(f"续跑时题单或种子发生变化 | task_id={key}")
            counts[row["outcome"]] += 1
            if row["initial_success"]:
                correct.append(key)
            if row.get("corrected_step"):
                positions[row["corrected_step"]] += 1
            if train and not initial_only and row["accepted"]:
                trace = read(folder / ("sample.json" if row["initial_success"] else "branch.json"))
                _check_trace(adapter, task, trace)
                example = adapter.supervision(trace)
                if example["supervised_actions"] < 1 or str(example["task_id"]) != str(key):
                    raise ValueError(f"监督动作无效 | task_id={key}")
                examples.write(json.dumps(example, ensure_ascii=False) + "\n")
                actions += example["supervised_actions"]
                terminal += int(row.get("terminal_correction", False))
            done = i + 1
            if done == 1 or done % 10 == 0 or done == total:
                progress = dict(split=split, done=done, total=total, counts=dict(counts),
                                elapsed_s=round(time.monotonic() - started, 1))
                write(output / "progress.json", progress)
                print(f"{split} | {done}/{total} | {dict(counts)} | {progress['elapsed_s']}s", flush=True)
    if done != total:
        raise ValueError(f"{split} 题单不完整")
    result = dict(split=split, total=total, counts=dict(counts))
    if initial_only:
        write(output / "initial.json", result)
        return result
    if not train:
        result.update(correct=correct, accuracy=len(correct) / total)
    else:
        attempted = counts["repaired"] + counts["failed"]
        accepted = counts["direct"] + counts["repaired"]
        result.update(initial_success=len(correct), initial_accuracy=len(correct) / total,
                      initial_failed=total - len(correct), repair_attempted=attempted,
                      repair_success=counts["repaired"], unmatched=counts["unmatched"],
                      repair_success_rate=counts["repaired"] / attempted if attempted else None,
                      accepted_rate=accepted / total)
        path = output / "train.jsonl"
        partial.replace(path)
        result.update(examples=accepted, supervised_actions=actions,
                      terminal_corrections=terminal, positions=dict(positions), data_sha256=digest(path))
    if train:
        print(f"采样完成 | 初采成功 {len(correct)}/{total} | 纠正成功 {counts['repaired']}/{attempted} "
              f"| 无有效纠正分支 {counts['unmatched']} | 入库 {accepted}/{total}", flush=True)
    write(output / "summary.json", result)
    return result


def main():
    job = read(sys.argv[1])
    cfg = job["config"]
    adapter = make_adapter(cfg)
    policy = Policy(cfg, job["adapter"])
    collect(cfg, job["split"], Path(job["output"]), job["seed"], adapter, policy, limit=job.get("limit"))


if __name__ == "__main__":
    main()
