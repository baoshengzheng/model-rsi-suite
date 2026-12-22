"""将通过独立验收的 Best 导出为可单独加载的本地模型。"""
from pathlib import Path
from tempfile import TemporaryDirectory

from rsi.loop.files import digest, read, write


def _inventory(folder, multimodal):
    required = {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"}
    if multimodal:
        required.add("processor_config.json")
    files = {}
    for path in folder.rglob("*"):
        if path.is_symlink() or path.name in ("adapter_config.json", "adapter_model.safetensors"):
            raise ValueError(f"最终模型不能依赖外部链接或独立适配器 | {path}")
        if path.is_file() and path != folder / "merge_manifest.json":
            if not path.stat().st_size:
                raise ValueError(f"导出文件为空 | {path}")
            files[path.relative_to(folder).as_posix()] = digest(path)
    if missing := required - files.keys():
        raise ValueError(f"最终模型缺少文件 | {sorted(missing)}")
    return files


def publish(root, source, build):
    """只发布完整目录。进程在发布后、写回状态前退出时，重试可直接核对成品。"""
    target = root / "rsi-final-merged"
    multimodal = (Path(source["base"]) / "processor_config.json").is_file()
    if target.is_symlink():
        raise ValueError(f"拒绝覆盖链接 | {target}")
    if target.exists():
        if not (target / "merge_manifest.json").is_file():
            raise ValueError(f"已有目录缺少合并清单，拒绝覆盖 | {target}")
        manifest = read(target / "merge_manifest.json")
        if manifest["source"] != source or manifest["files"] != _inventory(target, multimodal):
            raise ValueError(f"已有模型来源或内容不符，拒绝覆盖 | {target}")
        return target

    with TemporaryDirectory(prefix=".merge-", dir=root) as tmp:
        stage = Path(tmp) / "model"
        build(stage)
        files = _inventory(stage, multimodal)
        write(stage / "merge_manifest.json", dict(source=source, files=files))
        stage.rename(target)
    return target


def merge_model(base, adapter, output):
    """在独立进程中用 CPU 合并，沿用推理阶段的模型类和 BF16 精度。"""
    import gc
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoModelForMultimodalLM, AutoProcessor, AutoTokenizer

    multimodal = (base / "processor_config.json").is_file()
    loader = AutoModelForMultimodalLM if multimodal else AutoModelForCausalLM
    tokenizer = AutoProcessor if multimodal else AutoTokenizer
    print(f"合并底座 {base} 和 LoRA {adapter}", flush=True)
    model = loader.from_pretrained(base, dtype=torch.bfloat16, local_files_only=True)
    tuned = PeftModel.from_pretrained(model, str(adapter), is_trainable=False, local_files_only=True)
    merged = tuned.merge_and_unload(safe_merge=True)
    # 与当前输入校验一致，Shopping 和 Countdown 均保存为单个 safetensors 文件。
    merged.save_pretrained(output, safe_serialization=True, max_shard_size="50GB")
    tokenizer.from_pretrained(base, local_files_only=True).save_pretrained(output)
    del merged, tuned, model
    gc.collect()

    # 发布前只从新目录重载。如果缺少权重，不能让随机初始化的参数进入成品。
    tokenizer.from_pretrained(output, local_files_only=True)
    _, info = loader.from_pretrained(
        output, dtype=torch.bfloat16, local_files_only=True, output_loading_info=True)
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(f"完整模型重新加载异常 | {key}: {info[key]}")
    print("完整模型与分词器已独立重载", flush=True)


if __name__ == "__main__":
    import sys
    merge_model(*map(Path, sys.argv[1:]))
