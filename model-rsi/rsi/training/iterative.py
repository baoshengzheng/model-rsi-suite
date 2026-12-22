"""跨场景轮次 SFT 入口。训练数据是当轮的 JSONL，不引入额外验证集。"""

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
import sys

from rsi.common.distributed import check_source, distributed_args


ROOT = Path(__file__).resolve().parents[2]


def default_targets(format_name):
    modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    if format_name == "shopping":
        # Qwen3.5 混合注意力层还包含 Gated DeltaNet 投影。
        modules += ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"]
    return modules


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class Settings:
    format: str
    max_length: int
    global_batch: int = 8
    epochs: int = 1
    learning_rate: float = 2e-5
    lora_rank: int = 16
    lora_alpha: int = 32
    gradient_checkpointing: bool = True
    target_modules: list[str] | None = None
    nodes: int = 1
    gpus_per_node: int = 1
    micro_batch_size: int = 1
    warmup_steps: int = 0
    lr_scheduler: str = "constant"
    weight_decay: float = 0.01
    betas: tuple[float, float] | list[float] = (0.9, 0.999)
    clip_grad: float = 1.0
    attention: str = "sdpa"
    lora_dropout: float = 0.0

    def __post_init__(self):
        for key in ("max_length", "global_batch", "micro_batch_size", "epochs", "lora_rank", "lora_alpha",
                    "nodes", "gpus_per_node"):
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} 必须为正整数")
        if not self.format or not isinstance(self.gradient_checkpointing, bool):
            raise ValueError("缺少场景或梯度检查点设置错误")
        if self.global_batch % (self.nodes * self.gpus_per_node * self.micro_batch_size):
            raise ValueError("global_batch 必须是总卡数与 micro_batch_size 乘积的整数倍")
        if type(self.warmup_steps) is not int or self.warmup_steps < 0:
            raise ValueError("warmup_steps 必须为非负整数")
        if self.lr_scheduler not in ("constant", "cosine"):
            raise ValueError("lr_scheduler 仅支持 constant 或 cosine")
        for key in ("learning_rate", "clip_grad"):
            value = getattr(self, key)
            if not _finite(value) or value <= 0:
                raise ValueError(f"{key} 必须为有限正数")
        if not _finite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay 必须为有限非负数")
        if (not isinstance(self.betas, (list, tuple)) or len(self.betas) != 2
                or not all(_finite(x) and 0 <= x < 1 for x in self.betas)):
            raise ValueError("betas 必须包含两个位于 [0, 1) 的数")
        if self.attention not in ("sdpa", "eager", "flash_attention_2"):
            raise ValueError("attention 仅支持 sdpa、eager 或 flash_attention_2")
        # 仓库版 FSDP 新建 LoRA 时使用 PEFT 默认值，不能静默忽略非零配置。
        if not _finite(self.lora_dropout) or self.lora_dropout != 0:
            raise ValueError("当前 verl FSDP 只支持 lora_dropout=0")
        if self.target_modules is not None and (
            not isinstance(self.target_modules, list) or not self.target_modules
            or not all(isinstance(name, str) and name.strip() for name in self.target_modules)
        ):
            raise ValueError("target_modules 必须是非空模块名列表")


def effective_training(raw: dict) -> dict:
    """预览、轮次快照和训练共用默认值，保证写入 JSON 再读回时字段一致。"""
    cfg = Settings(**raw)
    values = asdict(cfg)
    values["betas"] = list(cfg.betas)
    if cfg.target_modules is None:
        values["target_modules"] = default_targets(cfg.format)
    return values


def action_tokens(row, template, max_length):
    """按完整模板定位动作边界，保留上下文但只监督起点及后续 assistant。"""
    tokenizer = getattr(template, "tokenizer", template)
    messages = deepcopy(row["messages"])
    first = row.get("supervise_from_step", 1)
    turns = [i for i, msg in enumerate(messages) if msg["role"] == "assistant"]
    if type(first) is not int or not 1 <= first <= len(turns):
        raise ValueError("supervise_from_step 超出 assistant 范围")
    if "supervised_actions" in row and row["supervised_actions"] != len(turns) - first + 1:
        raise ValueError("监督动作计数与起点不匹配")

    # 原始 OpenAI 参数通常是 JSON 字符串，Qwen 模板需要对象。
    for msg in messages:
        for call in msg.get("tool_calls") or ():
            fn = call["function"]
            if isinstance(fn["arguments"], str):
                fn["arguments"] = json.loads(fn["arguments"])
            if not isinstance(fn["arguments"], dict):
                raise ValueError("工具参数必须能解析成对象")
            if msg.get("content") is None:
                msg["content"] = ""

    def messages_text(end, generate=False):
        return template.apply_chat_template(
            messages[:end], tools=row.get("tools") or None, tokenize=False, add_generation_prompt=generate
        )

    def encode(text):
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    ids = encode(messages_text(len(messages)))
    if len(ids) > max_length:
        return ids, None
    mask = [0] * len(ids)
    previous_end = 0
    for i in turns[first - 1:]:
        context = messages_text(i)
        generation_prompt = messages_text(i, generate=True)
        response = messages_text(i + 1)
        if not (generation_prompt.startswith(context) and response.startswith(context)):
            raise ValueError("模板改写了动作之前的上下文，无法保证监督边界")
        prefix, through = encode(generation_prompt), encode(response)
        # 部分模板对最后一条回复添加特殊标记，训练只取共同前缀之后的 token。
        start = len(os.path.commonprefix([prefix, through]))
        end = len(through)
        if not (previous_end <= start < end and start > 0 and ids[:end] == through):
            raise ValueError(f"无法定位第 {i + 1} 条消息的监督区间")
        mask[start:end] = [1] * (end - start)
        previous_end = end
    return ids, mask


class ActionDataset:
    """只在编码时检查掩码。超长整条隔离，避免截掉购买或终局动作。"""

    def __init__(self, data, template, settings):
        import torch

        if settings.format == "countdown":
            from rsi.tasks.countdown.prompt import TEMPLATE

            template.chat_template = TEMPLATE

        self.rows = []
        seen, overlength = set(), []
        supervised, longest = 0, 0
        with data.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                task = str(row["task_id"])
                if task in seen:
                    raise ValueError(f"当轮题目重复 task_id={task}")
                seen.add(task)
                try:
                    ids, mask = action_tokens(row, template, settings.max_length)
                except Exception as exc:
                    raise ValueError(f"task_id={task} 监督掩码构造失败") from exc
                if mask is None:
                    overlength.append({"task_id": row["task_id"], "tokens": len(ids)})
                    continue
                supervised += sum(mask)
                longest = max(longest, len(ids))
                self.rows.append(dict(input_ids=torch.tensor(ids), loss_mask=torch.tensor(mask),
                                      position_ids=torch.arange(len(ids))))
        self.report = dict(input_rows=len(seen), train_rows=len(self.rows), supervised_tokens=supervised,
                           max_length=settings.max_length, longest_sequence=longest, overlength=overlength)

    def audit(self, output):
        text = json.dumps(self.report, ensure_ascii=False)
        (output / "masks.json").write_text(text + "\n", encoding="utf-8")
        print(f"监督掩码检查完成 | {text}", flush=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if index is not None:
            return self.rows[index]
        # 多卡末批缺席的 rank 同步执行一个零损失占位，真实样本只计一次。
        import torch

        row = self.rows[0]
        return {**row, "loss_mask": torch.zeros_like(row["loss_mask"])}


class EpochSampler:
    """先全局打乱再按 rank 切分，用零监督占位使各卡的末批均可整分为微批。"""

    def __init__(self, size, rank, world_size, seed, micro_batch_size=1):
        self.size, self.rank, self.world_size = size, rank, world_size
        self.seed, self.epoch = seed, 0
        multiple = world_size * micro_batch_size
        self.padding = -size % multiple

    def __len__(self):
        return (self.size + self.padding) // self.world_size

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        indices = list(range(self.size))
        random.Random(self.seed + self.epoch).shuffle(indices)
        indices += [None] * self.padding
        return iter(indices[self.rank::self.world_size])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "data", "base", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--check-only", action="store_true", help="仅检查模板和掩码，不加载模型权重")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("--seed 需要 32 位无符号整数")
    cfg = Settings(**json.loads(args.config.read_text(encoding="utf-8")))
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "adapter").exists():
        raise FileExistsError(f"训练目录已有候选模型 {args.output}")

    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", WANDB_MODE="disabled")
    if args.check_only:
        from transformers import AutoProcessor, AutoTokenizer

        loader = AutoProcessor if (args.base / "processor_config.json").exists() else AutoTokenizer
        template = loader.from_pretrained(str(args.base), local_files_only=True)
        data = ActionDataset(args.data, template, cfg)
        data.audit(args.output)
        if not len(data):
            raise ValueError("没有可训练样本")
    elif args.worker:
        check_source()
        from rsi.training.iterative_worker import train

        train(args, cfg)
    else:
        # 每个节点只启动一个 torchrun，子进程始终使用仓库内的 verl。
        os.environ.update(PYTHONHASHSEED=str(args.seed), PYTHONDONTWRITEBYTECODE="1",
                          PYTHONPATH=os.pathsep.join((str(ROOT / "third_party/verl"), str(ROOT))))
        command = [sys.executable, "-m", "torch.distributed.run", *distributed_args(cfg.nodes, cfg.gpus_per_node),
                   "-m", "rsi.training.iterative", *sys.argv[1:], "--worker"]
        os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
