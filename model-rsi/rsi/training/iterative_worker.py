"""沿用仓库 verl 的 SFTTrainer、FSDP、优化器与 SFT loss，只替换数据和 LoRA 导出。"""

import json
from pathlib import Path
from tempfile import mkdtemp

import hydra
from omegaconf import OmegaConf
from safetensors.torch import save_file
import torch
import torch.distributed as dist
from transformers import set_seed

from verl.trainer.sft_trainer import SFTTrainer
from verl.utils.dataset.dataset_utils import SFTTensorCollator
from verl.utils.distributed import destroy_global_process_group, initialize_global_process_group
from verl.utils.fsdp_utils import collect_lora_params

from rsi.training.iterative import ROOT, ActionDataset, EpochSampler, default_targets


def trainer_config(args, cfg):
    config_dir = ROOT / "third_party/verl/verl/trainer/config"
    with hydra.initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = hydra.compose(config_name="sft_trainer_engine")
    with_path = str(args.adapter.resolve()) if args.adapter else None
    settings = {
        "model": dict(path=str(args.base.resolve()), lora_adapter_path=with_path,
                      lora_rank=cfg.lora_rank, lora_alpha=cfg.lora_alpha,
                      target_modules=cfg.target_modules or default_targets(cfg.format),
                      enable_gradient_checkpointing=cfg.gradient_checkpointing,
                      override_config={"attn_implementation": cfg.attention}, use_remove_padding=False,
                      # 长上下文按块算词表投影，避免分配整条轨迹的完整 logits。
                      use_fused_kernels=cfg.format == "shopping", fused_kernel_options={"impl_backend": "torch"}),
        "data": dict(train_files=str(args.data.resolve()), train_batch_size=cfg.global_batch,
                     num_workers=0, micro_batch_size_per_gpu=cfg.micro_batch_size, use_dynamic_bsz=False,
                     max_length=cfg.max_length, max_token_len_per_gpu=cfg.max_length),
        "optim": dict(lr=cfg.learning_rate, lr_warmup_steps=cfg.warmup_steps, lr_scheduler_type=cfg.lr_scheduler,
                      weight_decay=cfg.weight_decay, betas=list(cfg.betas), clip_grad=cfg.clip_grad),
        "engine": dict(seed=args.seed, use_torch_compile=False),
        "trainer": dict(seed=args.seed, nnodes=cfg.nodes, n_gpus_per_node=cfg.gpus_per_node,
                        total_epochs=cfg.epochs, logger=["console"], resume_mode="disable",
                        default_local_dir=str(args.output.resolve()), project_name="model-rsi",
                        experiment_name=cfg.format),
    }
    for section, entries in settings.items():
        for key, value in entries.items():
            OmegaConf.update(config, f"{section}.{key}", value, merge=False)
    return config


class AdapterCheckpoint:
    """跨轮只接续 Best 的 LoRA 权重，不延续旧轮的优化器和数据游标。"""

    def __init__(self, trainer):
        self.trainer = trainer

    def load_checkpoint(self):
        return 0

    def save_checkpoint(self, step):
        trainer = self.trainer
        module = trainer.engine.module
        weights = collect_lora_params(module, layered_summon=False, base_sync_done=True)
        if trainer.rank == 0:
            if not weights or not all(torch.isfinite(tensor).all() for tensor in weights.values()):
                raise RuntimeError("LoRA 参数缺失或含非有限值")
            out = Path(trainer.config.trainer.default_local_dir)
            stage = Path(mkdtemp(prefix=".adapter-", dir=out))
            peft_cfg = module.peft_config["default"]
            peft_cfg.inference_mode = True
            peft_cfg.save_pretrained(str(stage))
            save_file(weights, stage / "adapter_model.safetensors", metadata={"format": "pt"})
            summary = dict(**trainer.train_dataset.report, steps=step, epochs=trainer.config.trainer.total_epochs,
                           base=trainer.config.model.path, parent=trainer.config.model.lora_adapter_path,
                           seed=trainer.config.trainer.seed, adapter_tensors=len(weights))
            (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False) + "\n", encoding="utf-8")
            stage.rename(out / "adapter")
            print(f"LoRA 已导出 | steps={step} train_rows={len(trainer.train_dataset)} path={out / 'adapter'}",
                  flush=True)
        dist.barrier()


class IterativeTrainer(SFTTrainer):
    def __init__(self, args, settings):
        self.args = args
        self.settings = settings
        super().__init__(trainer_config(args, settings))

    def _build_dataset(self):
        self.val_dataset = None
        self.train_dataset = ActionDataset(self.args.data, self.model_config.get_processor(), self.settings)
        if self.rank == 0:
            self.train_dataset.audit(self.args.output)
        if not len(self.train_dataset):
            raise ValueError("没有可训练样本")

    def _build_dataloader(self):
        # 上游默认 drop_last=True。RSI 每轮样本量动态变化，最后一批也要参与训练。
        world = self.engine.get_data_parallel_size()
        self.train_sampler = EpochSampler(len(self.train_dataset), self.engine.get_data_parallel_rank(),
                                          world, self.args.seed, self.settings.micro_batch_size)
        self.global_batch_size = self.settings.global_batch
        self.train_dataloader = torch.utils.data.DataLoader(
            self.train_dataset, batch_size=self.global_batch_size // world, sampler=self.train_sampler,
            collate_fn=SFTTensorCollator(self.config.data.pad_mode), drop_last=False
        )
        self.val_dataloader = None

    def _build_ckpt_handler(self):
        self.ckpt_handler = AdapterCheckpoint(self)


def train(args, settings):
    initialize_global_process_group()
    try:
        set_seed(args.seed)
        trainer = IterativeTrainer(args, settings)
        trainer.fit()
    finally:
        destroy_global_process_group()
