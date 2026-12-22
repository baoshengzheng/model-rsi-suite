"""单系列串行执行。每个工具在执行前落盘意图，成功后才解锁依赖它的工具。"""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
import sys

from rsi.common.locking import writer
from rsi.loop import files
from rsi.loop.controller import Loop
from rsi.loop.files import digest, read, write

from .shopping import ShoppingRound
from .teacher import needs_request
from .tools import available, schema, validate


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Session:
    def __init__(self, root, cfg, limit=0, teacher_key=None):
        self.root, self.cfg = root, cfg
        self.loop = Loop(root, cfg)
        self.limit, self.key = limit, teacher_key

    def refresh(self):
        if self.loop.file.exists():
            self.state = read(self.loop.file)
        else:
            self.state = dict(best=0, completed=0, stalls=0, status="ready")
        state = self.state
        # 验收通过后只剩合并。归入已验收的轮次，不新建一轮。
        self.number = state["completed"] + int(state["status"] != "accepted")
        self.path = self.root / f"r{self.number:03d}" / "agent.json"
        self.journal = read(self.path) if self.path.exists() else dict(events=[])

    def _verify_inputs(self, *, full):
        """每轮首次及恢复、提交时完整校验。轮内仍逐份核对内容摘要和底座元信息。"""
        protocol = self.root / "protocol.json"
        base = Path(self.cfg["base"])

        def stamp():
            # 新增可选的分词器、模板等文件也必须交给原框架重检。
            return dict(protocol=digest(protocol), files=sorted(p.name for p in base.iterdir() if p.is_file()))

        def metadata(name):
            stat = (base / name).stat()
            return [stat.st_size, stat.st_mtime_ns]

        checked = self.journal.get("input_check")
        if (not full and checked and self.loop.file.is_file() and protocol.is_file()
                and base.is_dir() and checked == stamp()):
            saved = read(protocol)
            inputs = saved["inputs"]
            if (saved["config"] == self.cfg
                    and all(metadata(name) == meta for name, meta in inputs["model"].items())
                    and {k: digest(p) for k, p in self.cfg["data"].items()} == inputs["datasets"]):
                # 每个 CLI 工具都是新进程。教师构造请求前仍要加载外部 Shopping 客户端。
                files.make_adapter(self.cfg)
                return

        # 旧轮次没有缓存，沿用上游的冻结、兼容和错误处理。
        self.state = self.loop._state()
        if read(protocol).get("inputs") and base.is_dir():
            self.journal["input_check"] = stamp()

    def history(self):
        recent = []
        end = self.state["completed"]
        for n in range(max(1, end - 2), end + 1):
            folder = self.root / f"r{n:03d}"
            record = read(folder / "decision.json")
            metrics = {k: record[k] for k in ("round", "best", "examples", "stalls", "decision")}
            if "trained_mix" in record:
                metrics["trained_mix"] = record["trained_mix"]
                metrics["epochs"] = read(folder / "fit/train-config.json")["epochs"]
            recent.append(metrics)
        return recent

    def _context(self):
        """工具依赖只看本轮。写操作必须在持锁后取得这份快照。"""
        self.refresh()
        state, journal = self.state, self.journal
        done = {e["tool"]: e["result"] for e in journal["events"] if "result" in e}
        selected = done.get("score_trajectories", {}).get("selected", 0)
        blocked = "diagnose" not in done and (selected > self.limit or (selected > 0 and not self.key))
        pending = journal.get("pending", {}).get("tool")
        if pending == "diagnose" and blocked:
            train = self.path.parent / "train"
            blocked = needs_request(train / "teacher", read(train / "selection.json")["items"])
        # 进程可能刚刚提交 state.json 就退出。已提交的动作不再重放。
        if pending == "commit_round" and state["completed"] == self.number:
            pending = None
        if pending == "merge" and state.get("final_model"):
            pending = None
        defaults = dict(epochs=self.cfg["training"]["epochs"], direct_success_ratio=self.cfg["direct_success_ratio"])
        return dict(registered=self.loop.file.exists(), round=self.number, best=state["best"], completed=state["completed"],
                    status=state["status"], stalls=state["stalls"], exported=bool(state.get("final_model")),
                    pending=pending, paused=journal.get("paused", False), teacher_blocked=blocked,
                    defaults=defaults, rules=self.cfg["promotion"], results=done)

    def view(self):
        # 只有对外回执带最近三轮的主评摘要，验收内容不返回给 Agent。
        view = self._context()
        return dict(view, available=available(view), history=self.history())

    def tools(self):
        return [schema(name) for name in available(self._context())]

    def analyze_failures(self):
        """人工查看当轮或最近已完成轮次的统计，不改变执行顺序。"""
        if "continue_trajectories" in self._context()["results"]:
            number = self.number
        else:
            number = self.state["completed"]
        if number < 1:
            raise ValueError("尚无已完成的纠正回放")
        train = self.root / f"r{number:03d}" / "train"
        return dict(round=number, counts=ShoppingRound.analyze_failures(train))

    def _step(self, name):
        stage = ShoppingRound(self.root, self.cfg, self.state, self.limit, self.key)
        with (self.root / "controller.log").open("a", encoding="utf-8") as log:
            with redirect_stdout(log), redirect_stderr(log):
                print(now(), self.number, name, flush=True)
                if name == "pause":
                    self.journal["paused"] = True
                    return dict(paused=True)
                return getattr(stage, name)()

    def _apply(self, view, name, args, *, retry=False):
        if retry:
            if not view["pending"]:
                raise ValueError("没有待恢复的工具")
            event = self.journal["pending"]
            name = event["tool"]
            args = dict(reason=event["reason"])
            view["pending"] = None
        reason, params = validate(view, name, {} if args is None else args)
        if retry and event["arguments"] != params:
            raise ValueError("中断前的执行参数与本次配置不一致")
        # 先验证调用，再登记系列，避免非法的首个工具创建冻结协议。
        self._verify_inputs(full=retry or name in ("commit_round", "merge"))
        if not retry:
            event = dict(tool=name, arguments=params, reason=reason, started=now())
            self.journal["pending"] = event
            write(self.path, self.journal)
        print(f"R{self.number:03d} | {name} | {params}", file=sys.stderr, flush=True)
        result = self._step(name)
        self.journal.pop("pending")
        self.journal["events"].append(dict(event, result=result, finished=now()))
        write(self.path, self.journal)
        return dict(round=self.number, tool=name, result=result)

    def resume(self):
        if self.journal.get("paused"):
            self.journal["paused"] = False
            self.journal["events"].append(dict(tool="resume", finished=now()))
            write(self.path, self.journal)
        elif self.state["status"] == "paused":
            self.state.update(stalls=0, status="ready")
            write(self.loop.file, self.state)
        else:
            raise ValueError("当前没有暂停的系列")

    def execute(self, command, *, name=None, args=None, expected_round=None):
        """一次请求最多提交一个工具。选择工具与控制轮数由外部 Agent 负责。"""
        if command not in ("call", "retry", "resume"):
            raise ValueError("仅支持 call、retry 和 resume，请按 Skill 逐一调用工具")
        if command == "call" and not name:
            raise ValueError("call 必须显式指定一个工具名")
        with writer(self.root):
            view = self._context()
            if expected_round is not None and self.number != expected_round:
                raise ValueError("轮次已改变，请重新读取状态")
            if not view["registered"] and command != "call":
                raise ValueError("系列尚未登记")
            if command == "resume":
                self._verify_inputs(full=True)
                self.resume()
                return self.view()
            receipt = self._apply(view, name, args, retry=command == "retry")
            # 提交后 round 可能已前移，回执始终属于刚完成的那一轮。
            return dict(self.view(), receipt=receipt)
