"""从 Skill 加载默认值并应用本次覆盖项，每次调用一个工具或执行只读查询。"""
import argparse
import json
import os
from pathlib import Path
import re
import sys

from rsi.loop.config import ROOT, _read
from rsi.loop.files import read

from .defaults import runtime_settings, skill_defaults
from .parameters import resolve_config
from .session import Session
from .teacher import LEGACY_ENDPOINT
from .trajectories import get_trajectories


AGENT_ROOT = Path(__file__).resolve().parents[1]


def take_teacher_key(settings):
    """只有当前控制进程使用凭据，不将凭据传给训练和评测子进程。"""
    name = settings.get("api_key_env", LEGACY_ENDPOINT["api_key_env"])
    key = os.environ.pop(name, "").strip()
    os.environ.pop("RSI_AGENT_API_KEY", None)
    os.environ.pop(LEGACY_ENDPOINT["api_key_env"], None)
    return key


def cli():
    parser = argparse.ArgumentParser(description="每次只执行一个由外部 Agent 指定的 Shopping 工具")
    parser.add_argument("command", choices=["params", "check", "status", "tools", "call",
                                            "retry", "resume", "trajectories", "analyze_failures"])
    parser.add_argument("tool", nargs="?")
    parser.add_argument("--series", help="实验名，默认沿用实验 YAML 的 series 或 Skill 的 runtime.series")
    parser.add_argument("--rounds", type=int, help="预览或检查本次计划新增的迭代轮数，仍由 Agent 逐步调用")
    parser.add_argument("--output-dir", type=Path,
                        help="实验输出父目录的绝对路径，每个实验保存到其中的同名子目录")
    parser.add_argument("--config", type=Path, help="上游格式的 Shopping 实验文件")
    parser.add_argument("--set", action="append", default=[], dest="overrides", metavar="KEY=VALUE",
                        help="新系列覆盖项，可重复，如 --set training.epochs=2")
    parser.add_argument("--direct-success-ratio", action="append", dest="overrides", metavar="RATIO",
                        type=lambda value: f"direct_success_ratio={value}",
                        help="兼容旧命令，等同 --set direct_success_ratio=比例")
    parser.add_argument("--args", default="{}", help="单步调用可选的 JSON 备注，仅允许 reason")
    parser.add_argument("--round", type=int, help="读取指定轮次的训练轨迹")
    parser.add_argument("--task-id", type=int, help="按训练任务 ID 取回一条轨迹")
    parser.add_argument("--offset", type=int, default=0, help="按题单顺序从第几个位置读取，从 0 开始")
    parser.add_argument("--limit", type=int, default=1, help="每页读取 1 到 20 条原始轨迹")
    parser.add_argument("--execute", action="store_true", help="允许实际执行工具")
    parser.add_argument("--allow-calls", type=int, default=0, help="每轮教师请求上限，按完整批次校验")
    parser.add_argument("--expected-round", type=int, help="拒绝来自其他轮次的过期调用")
    opt = parser.parse_args()
    # 直接调用 Python 时没有启动器，仍从项目 Skill 中读取。
    fd = os.environ.pop("RSI_SKILL_FD", None)
    if fd is None:
        defaults = skill_defaults()
    else:
        with os.fdopen(int(fd), encoding="utf-8") as stream:
            defaults = json.load(stream)
    runtime = runtime_settings(defaults)
    if opt.output_dir is None:
        opt.output_dir = Path(runtime["output_dir"])
    if opt.rounds is not None:
        if opt.command not in ("params", "check") or opt.rounds < 1:
            raise ValueError("--rounds 仅供 params 和 check 使用，需为正整数")
        runtime["rounds"] = opt.rounds
    if not opt.output_dir.is_absolute():
        raise ValueError("--output-dir 需要绝对路径")
    if opt.config is not None and not opt.config.is_absolute():
        raise ValueError("--config 需要绝对路径")
    # 实验名和训练参数共用同一次读取的 YAML，避免文件中途变化。
    experiment = None
    if opt.series is None:
        experiment = _read(opt.config) if opt.config else {}
        opt.series = experiment.get("series", runtime["series"])
    if not isinstance(opt.series, str):
        raise ValueError("系列名必须为字符串")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", opt.series):
        raise ValueError("系列名仅允许字母、数字、下划线、短横线，以字母或数字开头")
    if opt.allow_calls < 0:
        raise ValueError("教师额度需非负")
    cap = runtime["teacher_call_limit"]
    limit = opt.allow_calls if cap is None else min(cap, opt.allow_calls)
    if opt.command != "trajectories" and (opt.round is not None or opt.task_id is not None or opt.offset or opt.limit != 1):
        raise ValueError("轮次、任务 ID 和分页选项仅用于 trajectories 只读查询")
    if opt.command != "call" and opt.args != "{}":
        raise ValueError("只有 call 接受 --args")
    if bool(opt.tool) != (opt.command == "call"):
        raise ValueError("仅 call 需要工具名")
    base = opt.output_dir.resolve()
    root = base / opt.series
    if root.is_symlink() or root.is_relative_to(ROOT) or root.is_relative_to(AGENT_ROOT):
        raise ValueError("实验目录不能是软链接或位于项目源码中")
    if opt.command == "trajectories":
        if opt.overrides:
            raise ValueError("读取已有轨迹不接受训练参数")
        if opt.round is None or opt.round < 1:
            raise ValueError("请通过 --round 指定大于等于 1 的训练轮次")
        train = root / f"r{opt.round:03d}" / "train"
        return get_trajectories(train, task_id=opt.task_id, offset=opt.offset, limit=opt.limit)
    cfg = resolve_config(root, opt.config, opt.overrides, defaults=defaults, experiment=experiment)
    if opt.command in ("params", "check"):
        # 这是本次请求的目标快照。恢复时 Agent 沿用原目标，不在每个工具调用时重算。
        completed = read(root / "state.json")["completed"] if (root / "state.json").exists() else 0
        runtime.update(series=opt.series, output_dir=str(base), effective_calls=limit,
                       target_completed=completed + runtime["rounds"])
    if opt.command == "params":
        return dict(series=opt.series, series_dir=str(root), frozen=(root / "protocol.json").is_file(),
                    runtime=runtime, config=cfg)
    session = Session(root, cfg, limit, take_teacher_key(cfg["teacher"]))
    if opt.command == "check":
        session.loop.protocol()
        return dict(inputs_verified=True, series=opt.series, series_dir=str(root), runtime=runtime,
                    sizes=cfg["sizes"], training_epochs=cfg["training"]["epochs"],
                    teacher=cfg["teacher"]["model"], promotion=cfg["promotion"])
    if opt.command == "status":
        return session.view()
    if opt.command == "tools":
        return session.tools()
    if opt.command == "analyze_failures":
        return session.analyze_failures()
    if not opt.execute:
        raise ValueError("执行操作必须由操作者显式提供 --execute")
    return session.execute(opt.command, name=opt.tool, args=json.loads(opt.args),
                           expected_round=opt.expected_round)


if __name__ == "__main__":
    try:
        print(json.dumps(cli(), ensure_ascii=False, indent=2, allow_nan=False))
    except Exception as exc:
        print(json.dumps(dict(error=type(exc).__name__, message=str(exc)), ensure_ascii=False), file=sys.stderr)
        sys.exit(1)
