"""使用 bash scripts/server.sh loop shopping status 查看当前轮次。"""
import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

from rsi.common.distributed import check_source
from .controller import Backend, Loop, adapter_path, weights
from .config import DEFAULT, effective_config, load_experiment
from .files import RUNS, read, resolve
from .status import default_series, status


def probe_folder(parent, resume=None):
    """只有显式指定已保存的探测目录才能复用初采与教师回执。"""
    if resume is None:
        parent.mkdir(parents=True, exist_ok=True)
        return Path(mkdtemp(prefix="sample-", dir=parent))
    path = parent / resume
    if (not resume.startswith("sample-") or Path(resume).name != resume or path.is_symlink()
            or not (path / "job.json").is_file()):
        raise ValueError("请提供当前系列下已保存的 sample- 目录名")
    return path


def select_version(root, requested=None):
    """默认检查当前 Best。显式版本必须是已完成轮次的真实候选。"""
    path = root / "state.json"
    state = read(path) if path.is_file() else dict(completed=0, best=0, weights=None)
    version = state["best"] if requested is None else requested
    if not 0 <= version <= state["completed"]:
        raise ValueError("所选版本尚未完成")
    adapter = adapter_path(root, version)
    actual = weights(adapter)
    if version == state["best"] and actual != state["weights"]:
        raise ValueError("Best 权重与已提交的晋级记录不符")
    return version, adapter, state["completed"] + 1


def preview(loop, detailed):
    """完全只读。使用正式入口的配置、冻结协议和权重选择，不加载模型。"""
    protocol = loop.protocol()
    cfg = protocol["config"]
    resolve(cfg["client"])
    source = check_source()
    version, adapter, number = select_version(loop.root)
    report = dict(status="dry-run" if detailed else "checked", best=version, sizes=cfg["sizes"],
                  promotion=cfg["promotion"], registered=(loop.root / "state.json").exists())
    if detailed:
        folder = loop.root / f"r{number:03d}"
        report.update(config=cfg, adapter=str(adapter) if adapter else None,
                      verl_source=source, next_round=number, round_seed=(cfg["seed"] + number) % 2**32,
                      series_status=status(loop.root)["status"],
                      train_input=str(folder / "train/train.jsonl"), candidate=str(folder / "fit/adapter"),
                      optimizer="torch.optim.AdamW", steps="ceil(train_rows / global_batch) * epochs")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene")
    parser.add_argument("action", choices=("check", "dry-run", "status", "register", "probe", "run", "merge"))
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--series", help="Shopping 默认 teacher，其他场景默认 main")
    parser.add_argument("--direct-success-ratio", type=float, help="直接成功占最终训练条数的比例，默认 0")
    parser.add_argument("--allow-calls", type=int, default=0, help="仅 Shopping 训练或探测，每轮已授权的教师调用上限")
    parser.add_argument("--resume-probe", help="复用上次探测输出中的 sample- 目录名")
    parser.add_argument("--limit", type=int, help="仅 probe 使用，默认 1 道训练题")
    parser.add_argument("--version", type=int, help="仅 probe 使用，默认当前 Best，0 表示初始模型")
    end = parser.add_mutually_exclusive_group()
    end.add_argument("--rounds", type=int)
    end.add_argument("--until-stop", action="store_true")
    parser.add_argument("--resume-stalled", action="store_true", help="显式解除连续未晋级暂停")
    args = parser.parse_args()
    if args.resume_probe is not None and args.action != "probe":
        parser.error("--resume-probe 仅适用于 probe")
    try:
        cfg, configured_series = load_experiment(args.scene, args.config, direct_success_ratio=args.direct_success_ratio)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.series is None:
        args.series = configured_series or default_series(args.scene)
    if args.allow_calls < 0 or (args.allow_calls and (args.action not in ("run", "probe") or args.scene != "shopping")):
        parser.error("--allow-calls 仅适用于 Shopping run 或 probe，必须是非负整数")
    if args.direct_success_ratio is not None and (args.scene != "shopping" or args.action == "status"):
        parser.error("--direct-success-ratio 仅适用于 Shopping 的配置与运行命令")
    if not args.series.replace("-", "_").isidentifier():
        parser.error("系列名只能由字母、数字、下划线和短横线组成，以字母或下划线开头")
    if args.limit is not None and (args.action != "probe" or args.limit <= 0):
        parser.error("--limit 必须是正整数且仅适用于 probe")
    if args.version is not None and (args.action != "probe" or args.version < 0):
        parser.error("--version 仅适用于 probe，版本号不得为负数")
    if args.rounds is not None and args.rounds < 1:
        parser.error("--rounds 必须是正整数")
    if args.action != "run" and (args.rounds or args.until_stop or args.resume_stalled):
        parser.error("轮数和解除暂停选项仅适用于 run")
    root = RUNS / "iterative" / args.scene / args.series
    # 旧 main 已冻结，保留只读核验，拒绝用旧定位方式继续采集。
    if (args.scene == "shopping" and args.series == "main" and (root / "protocol.json").exists()
            and read(root / "protocol.json")["config"]["sampling"]["correction"] == "reference_prefix"):
        if args.action not in ("check", "dry-run", "status") or args.direct_success_ratio is not None:
            parser.error("旧 Shopping main 仅供查阅，请使用新的 teacher 系列")
        cfg = effective_config(read(root / "protocol.json")["config"])
    loop = Loop(root, cfg, backend=Backend(cfg, allow_calls=args.allow_calls))
    output = {"scene": args.scene, "root": str(root), "base": cfg["base"]}
    if args.action == "status":
        output.update(status(root))
    elif args.action in ("check", "dry-run"):
        output.update(preview(loop, args.action == "dry-run"))
    elif args.action == "register":
        loop.register()
        output.update(status(root))
    elif args.action == "merge":
        loop.merge()
        output.update(status(root))
    elif args.action == "probe":
        # 实际模型与环境，仅训练题小样本。没有晋级或验收副作用。
        loop.protocol()
        version, adapter, number = select_version(root, args.version)
        parent = RUNS / "probes" / args.scene / args.series
        dest = probe_folder(parent, args.resume_probe)
        saved_limit = read(dest / "job.json")["limit"] if args.resume_probe else 1
        print(f"探测目录 {dest} | 恢复时加 --resume-probe {dest.name}", flush=True)
        output.update(probe=str(dest), version=version, summary=loop.backend.collect(
            dest, "train", (cfg["seed"] + number) % 2**32, adapter, limit=args.limit or saved_limit))
    else:
        loop.run(None if args.until_stop else args.rounds or 1, args.resume_stalled)
        output.update(status(root))
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
