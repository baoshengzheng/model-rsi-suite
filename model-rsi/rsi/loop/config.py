"""新系列按层覆盖配置，旧协议只补齐其原有参数，不并入新的场景配置。"""
from hashlib import sha256
from pathlib import Path

import yaml

from rsi.correction.reference_prefix import make_strategy
from rsi.training.iterative import effective_training
from .mixture import ratio_value

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "configs/iterative.yaml"
SPLITS = ("train", "validation", "test")
SECTIONS = {"sampling", "promotion", "training", "environment", "data", "sizes", "teacher"}
FIELDS = SECTIONS | {"seed", "root", "base", "source", "adapter", "client", "direct_success_ratio"}


def effective_config(cfg):
    """历史协议中省略的默认项必须保持原值，包括旧 Countdown 客户端路径。"""
    sampling = dict(top_k=0, top_p=1.0, continuation_temperature=0.0, evaluation_temperature=0.0)
    sampling.update(cfg["sampling"])
    client = cfg["client"]
    if client == "rsi.loop.engine:CountdownClient":
        client = "rsi.tasks.countdown.inference:CountdownClient"
    return dict(cfg, client=client, sampling=sampling, training=effective_training(cfg["training"]))


def _read(path):
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"配置必须是键值映射 | {path}")
    return value


def _merge(cfg, layer, path):
    unknown = set(layer) - FIELDS
    if unknown:
        raise ValueError(f"未知配置字段 {sorted(unknown)} | {path}")
    for key, value in layer.items():
        if key == "teacher" and isinstance(value, str):
            # 引用相对于声明它的 YAML，禁止覆盖成旧实验的整份 settings。
            value = _read(path.parent / value)
        if key in SECTIONS:
            if not isinstance(value, dict):
                raise ValueError(f"{key} 必须为配置映射 | {path}")
            value = {**cfg.get(key, {}), **value}
        cfg[key] = value


def _keys(section, value, required):
    mismatch = set(value) ^ set(required)
    if mismatch:
        raise ValueError(f"{section} 配置字段不符 | {sorted(mismatch)}")


def _validate(cfg):
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**32:
        raise ValueError("seed 必须是无符号 32 位整数")
    for field in ("sizes", "data"):
        _keys(field, cfg[field], SPLITS)
    if any(type(v) is not int or v <= 0 for v in cfg["sizes"].values()):
        raise ValueError("三份题单的题数必须是正整数")
    p = cfg["promotion"]
    _keys("promotion", p, ("min_gain_pp", "min_retention", "submit", "accept", "stall_limit"))
    if not (0 <= p["min_retention"] <= 1 and 0 <= p["min_gain_pp"] <= 100
            and 0 <= p["submit"] <= 1 and 0 <= p["accept"] <= 1
            and type(p["stall_limit"]) is int and p["stall_limit"] >= 1):
        raise ValueError("晋级配置越界")
    s = cfg["sampling"]
    _keys("sampling", s, ("temperature", "correction", "top_p", "top_k",
                          "continuation_temperature", "evaluation_temperature"))
    if not (0 < s["temperature"] <= 2 and 0 <= s["continuation_temperature"] <= 2
            and 0 <= s["evaluation_temperature"] <= 2 and 0 < s["top_p"] <= 1
            and type(s["top_k"]) is int and s["top_k"] >= 0):
        raise ValueError("采样配置越界")
    if cfg["name"] == "shopping":
        if s["correction"] != "teacher_step":
            raise ValueError("新 Shopping 系列只允许教师首错定位和单步纠正")
        cfg["direct_success_ratio"] = ratio_value(cfg.get("direct_success_ratio", 0.0))
        teacher = cfg.get("teacher", {})
        _keys("teacher", teacher, ("model", "thinking", "concurrency", "max_tokens", "timeout"))
        if (not isinstance(teacher["model"], str) or not teacher["model"].strip()
                or teacher["thinking"] not in ("enabled", "disabled")
                or any(type(teacher[k]) is not int or teacher[k] <= 0
                       for k in ("concurrency", "max_tokens", "timeout"))):
            raise ValueError("teacher 模型、思考模式、并发或请求参数无效")
        cfg["teacher_prompt_sha256"] = sha256((ROOT / "rsi/correction/shopping_teacher.py").read_bytes()).hexdigest()
    elif s["correction"] == "teacher_step" or "teacher" in cfg or "direct_success_ratio" in cfg:
        raise ValueError("当前教师工具调用协议和样本配比仅支持 Shopping")
    make_strategy(s["correction"])


def load_experiment(name, path=DEFAULT, *, direct_success_ratio=None):
    """--config 既支持完整场景清单，也支持只写差异的单场景实验文件。"""
    path = Path(path)
    user = _read(path)
    if "scenes" in user:
        common, registry, experiment = user, path, {}
    else:
        common, registry, experiment = _read(DEFAULT), DEFAULT, user
        if experiment.pop("scene", None) != name:
            raise ValueError(f"实验配置的 scene 必须为 {name}")
    series = experiment.pop("series", None)
    if series is not None and (not isinstance(series, str) or not series.replace("-", "_").isidentifier()):
        raise ValueError("实验 series 名称无效")
    scenes = common.pop("scenes")
    if name not in scenes or not name.isidentifier():
        raise ValueError(f"未知场景 {name}，可选 {list(scenes)}")
    scene = scenes[name]
    scene_path = registry
    if isinstance(scene, str):
        scene_path = registry.parent / scene
        scene = _read(scene_path)
    cfg = {"name": name}
    _merge(cfg, common, registry)
    _merge(cfg, scene, scene_path)
    _merge(cfg, experiment, path)
    if direct_success_ratio is not None:
        cfg["direct_success_ratio"] = direct_success_ratio
    resources = {"root": cfg.get("root"), "base": cfg.get("base")}
    if "source" in cfg:
        resources["source"] = cfg["source"]
    resources.update({f"data.{k}": v for k, v in cfg.get("data", {}).items()})
    for key, value in resources.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} 必须是非空路径")
    root = (ROOT / cfg["root"]).resolve()
    cfg["base"] = str(root / cfg["base"])
    cfg["data"] = {k: str(root / v) for k, v in cfg.get("data", {}).items()}
    if cfg.get("source"):
        cfg["source"] = str(root / cfg["source"])
    try:
        cfg = effective_config(cfg)
        _validate(cfg)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"配置字段缺失或类型不符 | {exc}") from exc
    return cfg, series


def load_config(name, path=DEFAULT):
    return load_experiment(name, path)[0]
