"""把 Skill 参数转换为上游 Shopping 配置。预览只读，首个执行工具才冻结配置。"""
from copy import deepcopy
import json
import math
from pathlib import Path

from rsi.loop.config import ROOT, _merge, _read, _validate, effective_config
from rsi.loop.files import read

from .defaults import skill_defaults
from .teacher import LEGACY_ENDPOINT, validate_endpoint


RATIOS = {"direct_success_ratio", "sampling.top_p", "promotion.min_retention",
          "promotion.submit", "promotion.accept", "training.weight_decay"}
OPTIONAL = {"training.target_modules", "environment.observation_token_budget", "environment.context_window"}
RESOURCE_PATHS = ("root", "source", "base", "data.train", "data.validation", "data.test")

# 字段类型独立于 Skill 默认值。把温度从 0.6 改成 1 或把可选项设为 null 时，旧实验仍可恢复。
FIELD_TYPES = {
    **dict.fromkeys((*RESOURCE_PATHS, "adapter", "client", "teacher.provider", "teacher.base_url",
                     "teacher.api_key_env", "teacher.model", "teacher.thinking", "sampling.correction",
                     "environment.base_url", "training.format", "training.lr_scheduler", "training.attention"), str),
    **dict.fromkeys((*RATIOS, "sampling.temperature", "sampling.continuation_temperature",
                     "sampling.evaluation_temperature", "training.learning_rate", "training.lora_dropout",
                     "training.clip_grad", "promotion.min_gain_pp"), float),
    **dict.fromkeys(("seed", "sizes.train", "sizes.validation", "sizes.test", "teacher.concurrency",
                     "teacher.max_tokens", "teacher.timeout", "sampling.top_k", "environment.max_steps",
                     "environment.max_tokens", "environment.context_window", "environment.context_safety_margin",
                     "environment.observation_token_budget", "environment.observation_detail_token_budget",
                     "environment.observation_generic_token_budget", "environment.observation_search_top_k",
                     "training.epochs", "training.max_length", "training.global_batch", "training.micro_batch_size",
                     "training.nodes", "training.gpus_per_node", "training.lora_rank", "training.lora_alpha",
                     "training.warmup_steps", "promotion.stall_limit"), int),
    "training.gradient_checkpointing": bool,
    "training.target_modules": list,
    "training.betas": list,
}


def _overlay(cfg, path, experiment):
    """兼容原项目的单场景实验和完整 scenes 文件，教师引用相对声明文件解析。"""
    layer = _read(path) if experiment is None else experiment.copy()
    if "scenes" in layer:
        entry = layer.pop("scenes")["shopping"]
        _merge(cfg, layer, path)
        if isinstance(entry, str):
            path = path.parent / entry
            entry = _read(path)
        _merge(cfg, entry, path)
    else:
        if layer.pop("scene", None) != "shopping":
            raise ValueError("实验配置的 scene 必须是 shopping")
        layer.pop("series", None)
        _merge(cfg, layer, path)


def _fields(defaults):
    for name, value in defaults.items():
        if isinstance(value, dict):
            for field, default in value.items():
                yield f"{name}.{field}", default
        else:
            yield name, value


def _parse(key, raw):
    if not raw:
        raise ValueError(f"{key} 缺少值")
    if FIELD_TYPES[key] is str:
        return raw
    try:
        if key in RATIOS and raw.endswith("%"):
            return float(raw[:-1]) / 100
        # JSON 支持科学计数法、布尔值和列表，且不会把模型名、路径当作表达式执行。
        return json.loads(raw)
    except ValueError:
        raise ValueError(f"{key} 值无效，请使用数字、true/false 或 JSON 列表") from None


def _validate_types(cfg):
    for key, value in _fields(cfg):
        if key in ("name", "teacher_prompt_sha256"):
            continue
        if key not in FIELD_TYPES:
            raise ValueError(f"未知参数 {key}")
        if value is None and key in OPTIONAL:
            continue
        expected = FIELD_TYPES[key]
        if expected is float:
            valid = type(value) in (int, float) and math.isfinite(value)
        else:
            valid = type(value) is expected
        if not valid or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"{key} 的参数类型或值无效")
    env = cfg["environment"]
    for key, value in env.items():
        if key != "base_url" and value is not None and (value < 0 or (key in ("max_steps", "max_tokens") and value == 0)):
            raise ValueError(f"environment.{key} 数值越界")
    if env["context_window"] and env["context_window"] <= env["max_tokens"] + env["context_safety_margin"]:
        raise ValueError("context_window 必须大于 max_tokens 与 context_safety_margin 之和")
    if env["observation_token_budget"] and env["observation_token_budget"] < 64:
        raise ValueError("observation_token_budget 启用时不得小于 64")
    if cfg["training"]["format"] != "shopping":
        raise ValueError("当前 Skill 仅支持 Shopping 训练格式")


def _prepare_default_paths(cfg):
    """只让购物项目内的默认文件跟随 root 迁移，显式指定的绝对路径始终优先。"""
    project = Path(cfg["root"])
    for key in RESOURCE_PATHS:
        parent, _, field = key.rpartition(".")
        section = cfg[parent] if parent else cfg
        path = Path(section[field])
        if not path.is_absolute():
            raise ValueError(f"Skill 中的 {key} 需要绝对路径")
        if key != "root" and path.is_relative_to(project):
            section[field] = str(path.relative_to(project))


def resolve_config(root, config=None, overrides=None, *, defaults=None, experiment=None):
    defaults = skill_defaults() if defaults is None else deepcopy(defaults)
    # 实验名、轮数和启动路径属于这次调用，不参与上游训练协议比较。
    defaults.pop("runtime")
    if not LEGACY_ENDPOINT.keys() <= defaults["teacher"].keys():
        raise ValueError("第 7 节缺少教师服务配置")
    protocol = Path(root) / "protocol.json"
    saved = read(protocol)["config"] if protocol.exists() else None

    # 已登记系列默认从协议恢复，后续工具无须重复传首步参数。
    if saved is not None and config is None:
        cfg = deepcopy(saved)
    else:
        cfg = defaults
        _prepare_default_paths(cfg)
    try:
        if config is not None:
            _overlay(cfg, Path(config), experiment)
        seen = set()
        for assignment in overrides or ():
            key, separator, raw = assignment.partition("=")
            if not separator or key not in FIELD_TYPES:
                raise ValueError(f"未知参数或格式错误 {key}，请使用 --set 字段=值")
            if key in seen:
                raise ValueError(f"重复参数 {key}")
            if key in RESOURCE_PATHS and not Path(raw.strip()).is_absolute():
                raise ValueError(f"--set {key} 需要绝对路径")
            seen.add(key)
            parent, _, field = key.rpartition(".")
            target = cfg[parent] if parent else cfg
            target[field] = _parse(key, raw.strip())

        _validate_types(cfg)
        # 兼容上游 YAML 的相对路径。新实验记录绝对路径，旧协议按原样恢复。
        base = (ROOT / cfg["root"]).resolve()
        if saved is None:
            cfg["root"] = str(base)
        elif (ROOT / saved["root"]).resolve() == base:
            cfg["root"] = saved["root"]
        for name in ("source", "base"):
            cfg[name] = str(base / cfg[name])
        cfg["data"] = {name: str(base / path) for name, path in cfg["data"].items()}
        cfg = effective_config(dict(cfg, name="shopping"))
        # 上游仅接受原始五个教师字段。连接参数单独检查，随新实验一起冻结。
        teacher = cfg["teacher"]
        validate_endpoint(teacher)
        connection = {k: teacher.pop(k) for k in LEGACY_ENDPOINT if k in teacher}
        _validate(cfg)
        if saved is not None and "provider" not in saved["teacher"]:
            if {**LEGACY_ENDPOINT, **connection} != LEGACY_ENDPOINT:
                raise ValueError("该系列教师服务已冻结，请指定新系列")
        else:
            teacher.update(connection)
    except (TypeError, KeyError, OverflowError) as exc:
        raise ValueError(f"Shopping 参数错误 | {exc}") from exc

    if saved is not None and cfg != saved:
        raise ValueError("该系列配置已冻结，请沿用原参数或指定新系列")
    return cfg
