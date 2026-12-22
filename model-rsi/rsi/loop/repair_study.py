"""复用 R00 的训练错例。默认只训练教师纠正成功的样本，支持派生配比实验。"""
import argparse
from math import ceil
from pathlib import Path

import yaml

from rsi.common.locking import writer
from rsi.correction.failed_sources import select_sources
# 保留已有实验脚本的导入路径。
from rsi.correction.replay import replay as replay, replay_one as replay_one
from rsi.correction.teacher_requests import diagnose
from rsi.evaluation.promotion import compare, meets
from rsi.tasks.base import check_adapter
from .controller import Backend, Loop, log, same_or_write, weights
from .mixture import build_mix, ratio_value, trained_mix
from .files import ROOT, RUNS, digest, effective_config, make_adapter, read, tasks, write

CONFIG = ROOT / "configs/shopping_teacher.yaml"


def prepare(root, source, options):
    # 只认可当前已冻结的 R00 初采，禁止把上轮的纠正分支或评测题当成训练错例。
    original = effective_config(read(source / "protocol.json")["config"])
    if original["name"] != "shopping" or options["selection"] != "first_guard_free_failure":
        raise ValueError("请核对场景与选题方式")
    Loop(source, original).protocol()
    adapter = make_adapter(original)
    check_adapter(adapter, "teacher_step")
    manifest = select_sources(source, original, options["rounds"], adapter)
    if not manifest["items"]:
        raise ValueError("没有符合条件的历史错例")
    cfg = dict(original, training=dict(original["training"], epochs=options["training"]["epochs"]))
    # 原始初采参数与教师纠正参数分别留档。评测沿用原场景的解码设置，禁止纠正。
    protocol = dict(source=str(source), origin=digest(source / "protocol.json"), config=cfg,
                    settings=options, repair="teacher_step", train_only="repaired",
                    prompt=digest(ROOT / "rsi/correction/shopping_teacher.py"))
    same_or_write(root / "protocol.json", protocol)
    same_or_write(root / "selection.json", manifest)
    log(f"错例清单 | {manifest['counts']}")
    return cfg, manifest["items"]


def fit_and_score(root, source, cfg, seed, backend):
    sample = cached_training(root)
    mix = sample.get("mix", {})
    repaired = sample["counts"].get("repaired", 0)
    if repaired <= 0 or sample["examples"] != repaired + mix.get("direct", 0):
        raise ValueError("没有合格纠正数据或数据条数不符")
    if (root / "report.json").is_file():
        saved = read(root / "report.json")
        if (saved["phase"] != "complete" or saved["samples"] != sample["examples"]
                or saved["weights"] != weights(root / "fit/adapter")
                or saved["epochs"] != cfg["training"]["epochs"]):
            raise ValueError("已完成的实验报告与训练记录不符")
        log(f"已完成，复用 {saved['samples']} 条训练记录与双集评测 | {root}")
        return
    log(f"开始训练或恢复 | {sample['examples']} 条 | {cfg['training']['epochs']} 个 epoch | {root}")
    write(root / "status.json", dict(phase="fit", examples=sample["examples"]))
    fit = backend.fit(root, None, seed)
    epochs = cfg["training"]["epochs"]
    expected = epochs * ceil(fit["train_rows"] / cfg["training"]["global_batch"])
    if (fit["train_rows"] <= 0 or fit["input_rows"] != sample["examples"]
            or fit["epochs"] != epochs or fit["steps"] != expected):
        raise ValueError("训练量与预期不符")
    # 两个集合都测同一个最终候选。分数只写入实验报告，保持原系列的 Best 与停机状态。
    adapter = root / "fit/adapter"
    fingerprint = weights(adapter)
    results = {}
    for split in ("validation", "test"):
        write(root / "status.json", dict(phase=split, steps=fit["steps"]))
        summary = backend.collect(root / split, split, cfg["seed"], adapter)
        if weights(adapter) != fingerprint:
            raise ValueError("候选权重在评估期间变化")
        baseline = read(source / f"r000/{split}/summary.json")
        metric = compare(baseline, summary, cfg["promotion"])
        metric["score"] = summary["accuracy"]
        if split == "test":
            metric.pop("promoted")
            metric.pop("reasons")
            metric["passed"] = meets(summary, cfg["promotion"]["accept"])
        results[split] = metric
    result = dict(phase="complete", samples=sample["examples"], train_rows=fit["train_rows"],
                  epochs=epochs, steps=fit["steps"], weights=fingerprint, **results)
    if mix:
        result.update(mix={k: v for k, v in mix.items() if k != "direct_ids"}, trained_mix=trained_mix(mix, fit))
    same_or_write(root / "report.json", result)
    write(root / "status.json", result)
    log(f"纠正数据实验完成 | {result}")


def derive_training(original, root, options, ratio):
    """只读已完成的教师实验。派生目录没有 diagnose 阶段，也不重新调用学生。"""
    protocol = read(original / "protocol.json")
    source = Path(protocol["source"])
    if (protocol["repair"] != "teacher_step" or protocol["train_only"] != "repaired"
            or protocol["settings"] != options or digest(source / "protocol.json") != protocol["origin"]):
        raise ValueError("原实验配置或初采协议不一致")
    base = effective_config(read(source / "protocol.json")["config"])
    Loop(source, base).protocol()
    adapter = make_adapter(base)
    direct = {}
    manifest = select_sources(source, base, options["rounds"], adapter, direct=direct)
    if manifest != read(original / "selection.json"):
        raise ValueError("初采与教师错例来源不符")
    train = original / "train"
    stats = read(train / "summary.json")
    if (original / "fit/source.json").is_file() and read(original / "fit/source.json")["dataset"] != stats["data_sha256"]:
        raise ValueError("纠正数据与原训练输入不一致")
    if not stats["examples"]:
        raise ValueError("原实验没有可训练的纠正轨迹")
    cfg, seed = protocol["config"], options["training"]["seed"]
    same_or_write(root / "protocol.json", dict(source=str(original), repair="teacher_step",
                  protocol_sha256=digest(original / "protocol.json"), selection_sha256=digest(original / "selection.json"),
                  repaired_sha256=stats["data_sha256"], config=cfg, direct_success_ratio=ratio, seed=seed))
    out = root / "train"
    mixed = build_mix(train, out, direct, adapter, ratio, seed)
    same_or_write(out / "summary.json", dict(stats, **mixed))
    return cfg, source, seed


def experiment_path(original, name=None, ratio=None):
    """未传比例和显式 0 都复用原实验。显式名称允许按同一标识恢复派生实验。"""
    if name is not None:
        if not name.replace("-", "_").isidentifier():
            raise ValueError("实验名无效")
        root = original.with_name(name)
    elif ratio:
        # 兼容已有非零比例的目录，不因升级而重复训练。
        root = original.with_name(f"{original.name}-direct-{str(float(ratio)).replace('.', 'p')}")
    else:
        root = original
    if root == original:
        if ratio:
            raise ValueError("原实验只包含纠正数据，混合数据请使用其他实验名")
        return root, 0.0
    if (root / "protocol.json").is_file():
        saved = read(root / "protocol.json")
        if saved.get("source") != str(original) or "direct_success_ratio" not in saved:
            raise ValueError("该名称对应其他实验，禁止覆盖")
        if ratio is not None and ratio != saved["direct_success_ratio"]:
            raise ValueError("该实验比例已冻结，请更换实验名")
        ratio = saved["direct_success_ratio"]
    if ratio is None:
        raise ValueError("首次创建派生实验请明确指定 --direct-success-ratio")
    return root, ratio_value(ratio)


def cached_training(root):
    """核对训练摘要和来源。原实验的 0% 配比无需再次生成文件。"""
    sample = read(root / "train/summary.json")
    if digest(root / "train/train.jsonl") != sample["data_sha256"]:
        raise ValueError("已保存训练文件的摘要不符")
    source = root / "fit/source.json"
    if source.is_file() and read(source)["dataset"] != sample["data_sha256"]:
        raise ValueError("纠正数据与原训练输入不一致")
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "diagnose", "mix", "run", "status"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--allow-calls", type=int, default=0, help="仅 diagnose 使用，本实验含已发送的总上限")
    parser.add_argument("--experiment", help="派生实验名称，默认自动匹配已有比例目录")
    parser.add_argument("--direct-success-ratio", type=float, help="初采直接成功占最终样本条数的比例，默认 0")
    args = parser.parse_args()
    if args.allow_calls < 0 or (args.action != "diagnose" and args.allow_calls):
        parser.error("--allow-calls 只能用于 diagnose")
    if args.action in ("prepare", "diagnose") and (args.direct_success_ratio is not None or args.experiment is not None):
        parser.error("配比仅适用于 mix、run、status，不改变教师请求")
    options = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    for field in ("source", "experiment"):
        if not options[field].replace("-", "_").isidentifier():
            parser.error("实验或来源名称无效")
    original = RUNS / "studies/shopping" / options["experiment"]
    source = RUNS / "iterative/shopping" / options["source"]
    if (original / "protocol.json").is_file():
        # 旧协议记录的是迁移前的绝对路径。仅在指向同一目录时复用该写法。
        recorded = Path(read(original / "protocol.json")["source"])
        if recorded.resolve() == source.resolve():
            source = recorded
    try:
        ratio = None if args.direct_success_ratio is None else ratio_value(args.direct_success_ratio)
        root, ratio = experiment_path(original, args.experiment, ratio)
    except ValueError as exc:
        parser.error(str(exc))
    log(f"实验 {root} | 目标直接成功占比 {ratio:.2%}")
    if args.action == "status":
        for path in ("status.json", "teacher/progress.json", "train/progress.json", "train/summary.json", "fit/summary.json",
                     "validation/progress.json", "test/progress.json"):
            if (root / path).is_file():
                print(path, read(root / path))
        return
    if args.action == "mix" and root == original:
        sample = cached_training(root)
        log(f"复用原纠正数据 | {sample['examples']} 条 | {root / 'train/train.jsonl'}")
        return
    with writer(root):
        if root != original:
            cfg, source, seed = derive_training(original, root, options, ratio)
            if args.action == "run":
                fit_and_score(root, source, cfg, seed, Backend(cfg))
            return
        cfg, rows = prepare(root, source, options)
        if args.action == "prepare":
            return
        if args.action == "diagnose":
            pool = {t["task_id"]: t for t in tasks(cfg, "train")}
            diagnose(root / "teacher", options["teacher"], rows, source, pool, args.allow_calls)
            return
        if read(root / "teacher/summary.json")["total"] != len(rows):
            raise ValueError("未完成全部教师请求")
        backend = Backend(cfg)
        if not (root / "train/summary.json").exists():
            write(root / "status.json", dict(phase="replay"))
            backend._execute(root / "train", "rsi.loop.repair_worker", root)
        fit_and_score(root, source, cfg, options["training"]["seed"], backend)


if __name__ == "__main__":
    main()
