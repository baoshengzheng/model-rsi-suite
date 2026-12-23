"""Shopping 阶段的上游适配层。所有输出都写入新系列目录。"""
from collections import Counter, defaultdict

from rsi.correction.failed_sources import load_trace
from rsi.evaluation.promotion import compare, meets
from rsi.loop.controller import Backend, Loop, adapter_path, same_or_write, weights
from rsi.loop.files import digest, make_adapter, read
from rsi.loop.mixture import trained_mix
from rsi.loop.teacher_round import finish_round

from .teacher import diagnose
from .trajectories import merge_trajectories, score_trajectories


class CommitBackend(Backend):
    """让原 Loop 核对已完成的结果，严禁在提交时补跑任何计算任务。"""

    def _execute(self, path, module, *args):
        raise ValueError(f"缺少 {path.name} 产物，提交阶段禁止启动其他任务")

    def collect(self, path, split, *args, **kwargs):
        if not all((path / f).is_file() for f in ("job.json", "summary.json")):
            raise ValueError(f"缺少已完成的 {split} 任务或摘要")
        return super().collect(path, split, *args, **kwargs)


class ShoppingRound:
    def __init__(self, root, cfg, state, limit=0, key=None):
        self.root, self.cfg, self.state = root, cfg, state
        self.limit, self.key = limit, key
        self.best = state["best"]
        self.number = state["completed"] + 1
        self.folder = root / f"r{self.number:03d}"
        self.train = self.folder / "train"
        self.parent = adapter_path(root, self.best)
        self.seed = (cfg["seed"] + self.number) % 2**32
        self.backend = Backend(cfg)

    def _job(self):
        if weights(self.parent) != self.state["weights"]:
            raise ValueError("Best 与已提交的权重不一致")
        return dict(config=self.cfg, adapter=str(self.parent) if self.parent else None,
                    weights=self.state["weights"], output=str(self.train),
                    split="train", seed=self.seed, limit=None)

    def sample(self):
        # 上游 engine 会立即判分。只替换训练初采入口，主评和验收保持原样。
        path = self.train
        same_or_write(path / "job.json", self._job())
        if not (path / "raw.json").exists():
            self.backend._execute(path, "rsi_agent.sample_worker", path / "job.json")
        raw = read(path / "raw.json")
        if raw != dict(split="train", total=self.cfg["sizes"]["train"]):
            raise ValueError("初采尚未完成")
        return dict(total=raw["total"])

    def get_trajectories(self):
        job = self._job()
        same_or_write(self.train / "job.json", job)
        return merge_trajectories(self.train, job)

    def score_trajectories(self):
        job = self._job()
        same_or_write(self.train / "job.json", job)
        return score_trajectories(self.train, job, make_adapter(self.cfg), self.number)

    def diagnose(self):
        rows = read(self.train / "selection.json")["items"]
        return diagnose(self.train, self.cfg, rows, self.limit, self.key)

    def continue_trajectories(self):
        path = self.train / "repaired"
        same_or_write(self.train / "job.json", self._job())
        n = len(read(self.train / "selection.json")["items"])
        if read(self.train / "teacher/summary.json")["total"] != n:
            raise ValueError("教师回执不完整")
        if not (path / "summary.json").is_file():
            self.backend._execute(path, "rsi.loop.repair_worker", self.train, "--round")
        data = read(path / "summary.json")
        if data["total"] != n:
            raise ValueError("纠正阶段遗漏错例")
        return {k: data[k] for k in ("counts", "examples", "terminal_corrections", "positions", "successful_positions")}

    @staticmethod
    def analyze_failures(train):
        """按初采失败类别统计回放结果，仅供人工查看。"""
        categories = {"partial_alternative_purchase", "valid_alternative_purchase", "wrong_purchase",
                      "repeat_loop", "max_steps", "invalid_action_limit"}
        groups = defaultdict(Counter)
        for row in read(train / "selection.json")["items"]:
            trace = load_trace(train, row)
            detail = (trace.get("terminal_result") or {}).get("reward_detail") or {}
            kind = detail.get("reward_type") or trace.get("status")
            group = groups[kind if kind in categories else "other"]
            result = read(train / "repaired/tasks" / str(row["task_id"]) / "result.json")
            group["selected"] += 1
            outcome = result["outcome"]
            group[outcome if outcome in {"repaired", "failed", "replay_mismatch"} else "no_correction"] += 1
        return {k: dict(v) for k, v in groups.items()}

    def build_sft(self):
        # 只让原 finish_round 组装数据。诊断及回放的产物必须已经存在。
        job = self._job()
        same_or_write(self.train / "job.json", job)
        for stage in ("teacher", "repaired"):
            if not (self.train / stage / "summary.json").is_file():
                raise ValueError(f"组装 SFT 前缺少 {stage} 阶段结果")

        def no_dispatch(*args):
            raise ValueError("组装数据时不能启动其他阶段")

        finish_round(self.train, job, no_dispatch, allow_calls=0)
        data = read(self.train / "summary.json")
        return dict(examples=data["examples"], supervised_actions=data["supervised_actions"],
                    mix={k: v for k, v in data["mix"].items() if k != "direct_ids"})

    def train_sft(self):
        self._job()
        data = read(self.train / "summary.json")
        if not data["examples"] or digest(self.train / "train.jsonl") != data["data_sha256"]:
            raise ValueError("训练集为空或内容已变更")
        epochs = self.cfg["training"]["epochs"]
        fit = self.backend.fit(self.folder, self.parent, self.seed)
        if fit["input_rows"] != data["examples"] or min(fit["train_rows"], fit["steps"]) < 1:
            raise ValueError("训练条数或步数异常")
        same_or_write(self.folder / "fit/weights.json", weights(adapter_path(self.root, self.number)))
        return dict(epochs=epochs, steps=fit["steps"], trained=fit["train_rows"],
                    supervised_tokens=fit["supervised_tokens"], mix=trained_mix(data["mix"], fit))

    def _validation(self, version):
        path = self.root / f"r{version:03d}" / "validation"
        return self.backend.collect(path, "validation", self.cfg["seed"], adapter_path(self.root, version))

    def _eligible(self, version, score):
        return version not in self.state["tested"] and meets(score, self.cfg["promotion"]["submit"])

    def evaluate_best(self):
        self._job()
        score = self._validation(self.best)
        return dict(total=score["total"], correct=len(score["correct"]),
                    eligible_for_acceptance=self._eligible(self.best, score))

    def _check_candidate(self):
        if weights(adapter_path(self.root, self.number)) != read(self.folder / "fit/weights.json"):
            raise ValueError("候选 LoRA 在训练后发生变化")

    def _decision(self, baseline, candidate=None):
        """送验资格属于本轮选定版本，候选未晋级时仍可能送验原 Best。"""
        decision = compare(baseline, candidate, self.cfg["promotion"]) if candidate is not None else {"promoted": False}
        version, score = (self.number, candidate) if decision["promoted"] else (self.best, baseline)
        return dict(decision, selected_version=version, eligible_for_acceptance=self._eligible(version, score))

    def evaluate_candidate(self):
        self._check_candidate()
        baseline = read(self.root / f"r{self.best:03d}" / "validation/summary.json")
        return self._decision(baseline, self._validation(self.number))

    def evaluate_acceptance(self):
        # 即使直接调用此方法，也只能验收原晋级规则选出的版本，不能指定模型或题单。
        self._job()
        cached = Loop(self.root, self.cfg, CommitBackend(self.cfg))
        baseline = cached._evaluate(self.best, "validation")
        candidate = None
        if read(self.train / "summary.json")["examples"]:
            self._check_candidate()
            candidate = cached._evaluate(self.number, "validation")
        decision = self._decision(baseline, candidate)
        if not decision["eligible_for_acceptance"]:
            raise ValueError("选定版本未达到送验线或已经验收过")
        version = decision["selected_version"]
        Loop(self.root, self.cfg, self.backend)._evaluate(version, "test")
        # 验收成绩仅供原控制器提交时使用，不回传分数或题号。
        return dict(evaluated=True, version=version)

    def commit_round(self):
        # 原控制器仍负责晋级、验收决定与停滞计数，所有训练和评测只允许读缓存。
        backend = CommitBackend(self.cfg)
        if read(self.train / "summary.json")["examples"]:
            self._check_candidate()
        Loop(self.root, self.cfg, backend)._round(self.state)
        return dict(best=self.state["best"], status=self.state["status"], stalls=self.state["stalls"])

    def merge(self):
        Loop(self.root, self.cfg)._finish(self.state)
        return dict(exported=True, best=self.state["best"])
