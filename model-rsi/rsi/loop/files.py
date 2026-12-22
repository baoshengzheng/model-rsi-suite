"""固定输入与原子落盘。三份题单只按 ID 查交集，评测永远不做修复。"""
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from rsi.correction.reference_prefix import make_strategy
from rsi.tasks.base import check_adapter
# 保留已有模块的导入路径，配置解析统一由 config 负责。
from .config import DEFAULT, ROOT, SPLITS, effective_config, load_config

# 训练、探测和独立实验共用源码目录旁的工作区。
RUNS = ROOT.parent / "rsi-workspace" / "runs"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    """每题一个提交点。中断后不会把半行 JSON 当作已完成。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def digest(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def resolve(spec):
    module, name = spec.split(":")
    return getattr(import_module(module), name)


def make_adapter(cfg):
    if cfg.get("source") and cfg["source"] not in sys.path:
        sys.path.insert(0, cfg["source"])
    strategy = make_strategy(cfg["sampling"]["correction"])
    adapter = resolve(cfg["adapter"])(cfg["environment"], strategy=strategy)
    check_adapter(adapter, cfg["sampling"]["correction"])
    return adapter


def tasks(cfg, split):
    with open(cfg["data"][split], encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def inputs(cfg):
    adapter = make_adapter(cfg)
    seen = set()
    hashes = {}
    for split in SPLITS:
        count = 0
        for task in tasks(cfg, split):
            key = str(task["task_id"])
            if key in seen or task["task_id"] is None:
                raise ValueError(f"{split} 出现空或重复 task_id")
            seen.add(key)
            if split == "train":
                adapter.validate_reference(task)
            count += 1
        if count != cfg["sizes"][split] or count < 1:
            raise ValueError(f"{split} 数量异常 {count}")
        hashes[split] = digest(cfg["data"][split])
    base = Path(cfg["base"])
    if not (base / "model.safetensors").is_file():
        raise FileNotFoundError(f"未找到完整底座 {base}")
    files = [base / n for n in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")]
    files += [p for p in (base / "chat_template.jinja", base / "processor_config.json") if p.exists()]
    # 大权重保持原地，运行间通过文件元信息识别替换，避免每题扫描数 GB。
    return {"datasets": hashes, "model": {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in files}}
