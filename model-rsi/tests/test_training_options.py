"""仅检查生效配置和分批逻辑，不加载权重或初始化训练进程。"""
import json
import os
from argparse import Namespace
from pathlib import Path
import unittest
from unittest.mock import patch

from rsi.common.distributed import distributed_args
from rsi.training.iterative import EpochSampler, Settings, effective_training


class TrainingOptionsTests(unittest.TestCase):
    def test_preview_round_trips_with_defaults(self):
        shopping = effective_training(dict(format="shopping", max_length=24576))
        self.assertEqual(effective_training(json.loads(json.dumps(shopping))), shopping)
        self.assertEqual(shopping["micro_batch_size"], 1)
        self.assertEqual(shopping["lr_scheduler"], "constant")
        self.assertEqual(shopping["warmup_steps"], 0)
        self.assertEqual(shopping["lora_dropout"], 0)
        self.assertEqual(shopping["betas"], [0.9, 0.999])
        self.assertEqual(len(shopping["target_modules"]), 12)
        countdown = effective_training(dict(format="countdown", max_length=512))
        self.assertEqual(len(countdown["target_modules"]), 7)

    def test_reject_invalid_settings(self):
        for key, bad in (
            ("micro_batch_size", 3), ("warmup_steps", -1), ("lr_scheduler", "linear"),
            ("weight_decay", -0.1), ("betas", [1, 0.99]), ("betas", [True, 0.9]),
            ("clip_grad", float("nan")), ("lora_dropout", 0.1), ("attention", "invalid"),
            ("target_modules", "q_proj"), ("target_modules", []),
        ):
            with self.subTest(key=key, bad=bad), self.assertRaisesRegex(ValueError, key):
                Settings("shopping", 24576, **{key: bad})

    def test_real_verl_config_receives_overrides(self):
        from rsi.training.iterative_worker import trainer_config

        args = Namespace(seed=43, base=Path("base"), adapter=None, data=Path("data"), output=Path("out"))
        settings = Settings("shopping", 24576, warmup_steps=3, lr_scheduler="cosine",
                            micro_batch_size=2, weight_decay=0.03, betas=[0.8, 0.96],
                            clip_grad=0.75, attention="eager", target_modules=["q_proj"])
        cfg = trainer_config(args, settings)
        self.assertEqual(cfg.data.micro_batch_size_per_gpu, 2)
        self.assertEqual(cfg.model.override_config.attn_implementation, "eager")
        self.assertEqual(list(cfg.model.target_modules), ["q_proj"])
        self.assertEqual(cfg.optim.lr_warmup_steps, 3)
        self.assertEqual(cfg.optim.lr_scheduler_type, "cosine")
        self.assertEqual(cfg.optim.weight_decay, 0.03)
        self.assertEqual(cfg.optim.clip_grad, 0.75)
        self.assertEqual(list(cfg.optim.betas), [0.8, 0.96])

    def test_partial_global_batch_keeps_all_rows(self):
        for n in (1, 7, 8, 9, 27):
            ranks = [EpochSampler(n, r, 2, 43, micro_batch_size=2) for r in range(2)]
            self.assertEqual(len(ranks[0]) % 2, 0)
            rows = [i for step in zip(*ranks, strict=True) for i in step if i is not None]
            self.assertEqual(sorted(rows), list(range(n)))
            self.assertLess(len(ranks[0]) * 2 - n, 4)

    def test_torchrun_topology(self):
        self.assertIn("--standalone", distributed_args(1, 1))
        with patch.dict(os.environ, dict(NODE_RANK="1", MASTER_ADDR="node0", MASTER_PORT="29888")):
            options = distributed_args(2, 4)
            self.assertIn("--node-rank=1", options)
            self.assertIn("--master-addr=node0", options)
            self.assertIn("--master-port=29888", options)
