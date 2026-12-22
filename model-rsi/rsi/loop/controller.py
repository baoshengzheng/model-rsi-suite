"""采样、训练、晋级、独立验收。仅在整轮决定落盘后切换 Best。"""
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

from rsi.common.locking import writer
from rsi.evaluation.promotion import compare, meets
from rsi.training.merge import publish
from .files import ROOT, digest, effective_config, inputs, read, write


def log(message):
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), message, flush=True)


def same_or_write(path, payload):
    if path.exists():
        if read(path) != payload:
            raise ValueError(f"续跑参数或来源变化，请用新实验名 | {path}")
    else:
        write(path, payload)


def adapter_path(root, version):
    if version == 0:
        return None
    return root / f"r{version:03d}" / "fit" / "adapter"


def _resolved(path):
    return Path(path).resolve() if path is not None else None


def _resource_config(cfg):
    """仅用于比较。root 已展开到各绝对路径，允许同一资源通过旧链接访问。"""
    result = dict(cfg)
    result.pop("root", None)
    for key in ("base", "source"):
        if key in result:
            result[key] = _resolved(result[key])
    result["data"] = {name: _resolved(path) for name, path in cfg["data"].items()}
    return result


class Backend:
    """GPU 阶段分进程执行，成功标记存在时直接复用同一阶段的结果。"""
    def __init__(self, cfg, *, allow_calls=0):
        self.cfg = cfg
        self.allow_calls = allow_calls

    def _execute(self, path, module, *args):
        path.mkdir(exist_ok=True, parents=True)
        cmd = [sys.executable, "-u", "-m", module, *map(str, args)]
        logfile = path / "run.log"
        log(f"启动 {path.name} | 日志 {logfile}")
        with (path / "worker.lock").open("ab") as lock, logfile.open("a", encoding="utf-8") as stream:
            import fcntl
            # 父进程异常退出时，仍在运行的子进程保留阶段锁。
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                    pass_fds=(lock.fileno(),))
        if result.returncode:
            raise RuntimeError(f"{module} 退出码 {result.returncode}，查看 {logfile}")

    def collect(self, path, split, seed, adapter, limit=None):
        job = dict(config=self.cfg, adapter=str(adapter) if adapter else None, weights=weights(adapter), output=str(path),
                   split=split, seed=seed, limit=limit)
        same_or_write(path / "job.json", job)
        if not (path / "summary.json").is_file():
            teacher = split == "train" and self.cfg["sampling"]["correction"] == "teacher_step"
            if not teacher or not (path / "initial.json").exists():
                self._execute(path, "rsi.loop.engine", path / "job.json")
            if teacher:
                from .teacher_round import finish_round
                finish_round(path, job, self._execute, self.allow_calls)
        summary = read(path / "summary.json")
        total = self.cfg["sizes"][split]
        if summary["split"] != split or summary["total"] != (min(limit, total) if limit else total):
            raise ValueError(f"任务未全部完成 | {path}")
        if split == "train" and digest(path / "train.jsonl") != summary["data_sha256"]:
            raise ValueError(f"训练数据校验失败 | {path}")
        if weights(adapter) != job["weights"]:
            raise ValueError(f"评测期间模型已变化 | {path}")
        return summary

    def fit(self, folder, parent, seed):
        path = folder / "fit"
        same_or_write(path / "train-config.json", self.cfg["training"])
        same_or_write(path / "source.json", dict(seed=seed, weights=weights(parent),
                      dataset=read(folder / "train/summary.json")["data_sha256"]))
        if not (path / "adapter").exists():
            args = ["--config", path / "train-config.json", "--data", folder / "train/train.jsonl",
                    "--output", path, "--base", self.cfg["base"], "--seed", seed]
            if parent:
                args += ["--adapter", parent]
            self._execute(path, "rsi.training.iterative", *args)
        summary = read(path / "summary.json")
        if (summary["seed"] != seed or _resolved(summary["parent"]) != _resolved(parent)
                or _resolved(summary["base"]) != _resolved(self.cfg["base"])):
            raise ValueError("候选权重来源不符")
        return summary

    def merge(self, root, adapter, output):
        self._execute(root / "merge", "rsi.training.merge", self.cfg["base"], adapter, output)


@lru_cache(maxsize=24)
def _file_hash(path, device, inode, size, mtime_ns, ctime_ns):
    return digest(path)


def weights(folder):
    if folder is None:
        return None
    hashes = {}
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        path = folder / name
        stat = path.stat()
        # 同一时钟刻度内原子替换等长文件时，旧、新文件的 ctime 可能相同。
        hashes[name] = _file_hash(path, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return hashes


class Loop:
    def __init__(self, root, cfg, backend=None):
        self.root = Path(root)
        self.cfg = cfg
        self.rules = cfg["promotion"]
        self.backend = backend or Backend(cfg)
        self.file = self.root / "state.json"

    def protocol(self):
        """预览和启动比较同一份完整配置。预览不创建目录或注册新系列。"""
        protocol = dict(config=self.cfg, inputs=inputs(self.cfg))
        path = self.root / "protocol.json"
        if path.exists():
            saved = read(path)
            saved["config"] = effective_config(saved["config"])
            if saved["config"] != self.cfg and _resource_config(saved["config"]) == _resource_config(self.cfg):
                # 保持磁盘上的旧协议原样，下面仍逐项校验题单摘要和权重信息。
                saved["config"] = self.cfg
            if saved != protocol:
                raise ValueError(f"续跑配置、题单或底座变化，请使用新系列名 | {path}")
        elif self.file.exists():
            raise ValueError(f"已登记系列缺少冻结协议 | {path}")
        return protocol

    def _state(self):
        protocol = self.protocol()
        if not (self.root / "protocol.json").exists():
            write(self.root / "protocol.json", protocol)
        if not self.file.exists():
            write(self.file, dict(best=0, weights=None, completed=0, stalls=0,
                                  tested=[], status="ready", phase="init"))
        return read(self.file)

    def register(self):
        with writer(self.root):
            return self._state()

    def _phase(self, state, phase):
        state["phase"] = phase
        write(self.file, state)
        log(f"R{state['completed'] + 1:03d} | Best R{state['best']:03d} | {phase}")

    def _evaluate(self, version, split):
        directory = self.root / f"r{version:03d}" / split
        return self.backend.collect(directory, split, self.cfg["seed"], adapter_path(self.root, version))

    def _round(self, state):
        previous = state["best"]
        parent = adapter_path(self.root, previous)
        if weights(parent) != state["weights"]:
            raise ValueError("Best LoRA 与已提交的晋级记录不一致")
        number = state["completed"] + 1
        folder = self.root / f"r{number:03d}"
        seed = (self.cfg["seed"] + number) % 2**32
        # 针对同一版本只跑一次主评。每轮采样使用新目录和新种子。
        self._phase(state, "best_validation")
        baseline = self._evaluate(previous, "validation")
        self._phase(state, "train")
        sample = self.backend.collect(folder / "train", "train", seed, parent)
        record = dict(round=number, parent=previous, seed=seed, sampled=sample["total"],
                      counts=sample["counts"], examples=sample["examples"],
                      terminal_corrections=sample["terminal_corrections"],
                      supervised_actions=sample["supervised_actions"])
        if "initial_accuracy" in sample:
            record.update(initial_accuracy=sample["initial_accuracy"], repair_attempted=sample["repair_attempted"],
                          repair_success_rate=sample["repair_success_rate"], accepted_rate=sample["accepted_rate"])
        if "mix" in sample:
            record["mix"] = {k: v for k, v in sample["mix"].items() if k != "direct_ids"}
        selected = baseline
        new_weights = state["weights"]
        if sample["examples"]:
            self._phase(state, "fit")
            fit = self.backend.fit(folder, parent, seed)
            if fit["input_rows"] != sample["examples"] or fit["train_rows"] <= 0 or fit["steps"] <= 0:
                raise ValueError("训练条数或步数异常")
            record.update(trained=fit["train_rows"], overlength=fit["input_rows"] - fit["train_rows"],
                          steps=fit["steps"], supervised_tokens=fit["supervised_tokens"])
            if "mix" in sample:
                from .mixture import trained_mix
                record["trained_mix"] = trained_mix(sample["mix"], fit)
            self._phase(state, "validation")
            candidate = self._evaluate(number, "validation")
            decision = compare(baseline, candidate, self.rules)
            if decision["promoted"]:
                selected = candidate
                new_weights = weights(adapter_path(self.root, number))
        else:
            decision = dict(promoted=False, reasons=["no_success"], before=len(baseline["correct"]), after=None)
        best = number if decision["promoted"] else previous
        stalls = 0 if decision["promoted"] else state["stalls"] + 1
        tested = list(state["tested"])
        status = "paused" if stalls >= self.rules["stall_limit"] else "ready"
        record.update(decision=decision, best=best, stalls=stalls)
        # 首轮完成后才判断送验。失败只记该版本已验收，不向训练端传递验收题或反馈。
        if best not in tested and meets(selected, self.rules["submit"]):
            self._phase(state, "test")
            result = self._evaluate(best, "test")
            passed = meets(result, self.rules["accept"])
            record["acceptance"] = dict(version=best, correct=len(result["correct"]),
                                        total=result["total"], passed=passed)
            tested.append(best)
            if passed:
                status = "accepted"
        record["status"] = status
        same_or_write(folder / "decision.json", record)
        state.update(completed=number, best=best, weights=new_weights, stalls=stalls,
                     tested=tested, phase="idle", status=status)
        write(self.file, state)
        log(f"R{number:03d} | {record}")

    def _export(self, state):
        """验收决定已提交。导出中断只重试合并，不能重新开一轮。"""
        version = state["best"]
        adapter = adapter_path(self.root, version)
        decision = self.root / f"r{state['completed']:03d}/decision.json"
        record = read(decision)
        acceptance = record["acceptance"]
        test = self.root / f"r{version:03d}/test"
        job, result = read(test / "job.json"), read(test / "summary.json")
        if (record["status"] != "accepted" or record["round"] != state["completed"]
                or record["best"] != version or version not in state["tested"]
                or not acceptance["passed"] or acceptance["version"] != version
                or acceptance["correct"] != len(result["correct"]) or acceptance["total"] != result["total"]
                or result["total"] != self.cfg["sizes"]["test"]
                or result["split"] != "test" or job["split"] != "test" or job["limit"] is not None
                or not meets(result, self.rules["accept"])):
            raise ValueError("Best 与独立验收记录不一致")
        if (weights(adapter) != state["weights"] or job["weights"] != state["weights"]
                or _resolved(job["adapter"]) != _resolved(adapter)):
            raise ValueError("Best 权重与验收时不一致")
        base = Path(self.cfg["base"]).resolve()
        if adapter is None:
            # 候选未晋级时，送验的 Best 可能仍是完整底座 R00。
            return base
        source = dict(best=version, base=str(base), adapter=str(adapter.resolve()),
                      weights=state["weights"], protocol_sha256=digest(self.root / "protocol.json"),
                      decision_sha256=digest(decision))

        def build(stage):
            self.backend.merge(self.root, adapter, stage)
            if weights(adapter) != source["weights"]:
                raise ValueError("合并期间 Best 权重发生变化")

        return publish(self.root, source, build)

    def _finish(self, state):
        if state["status"] != "accepted":
            raise ValueError("仅可合并独立验收通过的 Best")
        state["phase"] = "merge"
        state.pop("merge_error", None)
        state.pop("final_model", None)
        write(self.file, state)
        try:
            target = self._export(state)
        except (Exception, KeyboardInterrupt) as exc:
            state["merge_error"] = f"{type(exc).__name__}: {exc}"
            write(self.file, state)
            raise
        state.update(phase="idle", final_model=str(target))
        write(self.file, state)
        log(f"验收通过 | Best R{state['best']:03d} | 完整模型 {target}")
        return state

    def merge(self):
        if not self.file.is_file():
            raise ValueError("该系列尚未登记，无法合并")
        with writer(self.root):
            self.protocol()
            return self._finish(read(self.file))

    def run(self, rounds, resume_stalled=False):
        with writer(self.root):
            state = self._state()
            if state["status"] == "paused" and resume_stalled:
                state.update(stalls=0, status="ready")
                write(self.file, state)
            if state["status"] == "interrupted":
                state["status"] = "ready"
                state.pop("error", None)
            end = state["completed"] + rounds if rounds else None
            while state["status"] == "ready" and (end is None or state["completed"] < end):
                try:
                    self._round(state)
                except (Exception, KeyboardInterrupt) as exc:
                    # 只标注最近已落盘的阶段。服务故障和中断不会累计未晋级次数。
                    saved = read(self.file)
                    if saved["phase"] != "idle":
                        saved.update(status="interrupted", error=f"{type(exc).__name__}: {exc}")
                        write(self.file, saved)
                    raise
            if state["status"] == "accepted":
                return self._finish(state)
            return state
