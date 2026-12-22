"""验证统一入口、历史隔离和协议兼容。仅操作临时目录和模拟对象。"""
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsi.loop.__main__ import preview, select_version
from rsi.loop.controller import Backend, Loop, adapter_path, weights
from rsi.loop.files import ROOT, effective_config, load_config, make_adapter, write
from rsi.tasks.base import TaskAdapter


class CurrentEntryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "main"

    def test_both_scenes_match_the_current_protocol(self):
        for scene in ("shopping", "countdown"):
            self.assertIsInstance(make_adapter(load_config(scene)), TaskAdapter)
        self.assertFalse({"rsi.core.controller", "rsi.budget", "rsi.registry", "rsi.deepseek_teacher",
                          "rsi.v2.config", "run_sft"} & sys.modules.keys())

    def test_previous_protocol_compares_effective_values_without_rewriting(self):
        cfg = load_config("countdown")
        old = deepcopy(cfg)
        old["client"] = "rsi.loop.engine:CountdownClient"
        old["sampling"] = dict(temperature=0.6, correction="reference_prefix")
        old["training"] = dict(format="countdown", max_length=512, global_batch=16,
                               epochs=1, learning_rate=3e-5, gpus_per_node=1, nodes=1,
                               lora_rank=16, lora_alpha=32)
        self.assertEqual(effective_config(old), cfg)
        path = self.root / "protocol.json"
        write(path, {"config": old, "inputs": {}})
        before = path.read_bytes()
        with patch("rsi.loop.controller.inputs", return_value={}):
            Loop(self.root, cfg).protocol()
            cfg["training"]["weight_decay"] = 0.05
            with self.assertRaisesRegex(ValueError, "续跑"):
                Loop(self.root, cfg).protocol()
        self.assertEqual(path.read_bytes(), before)

    def test_preview_cannot_collect_train_or_register(self):
        loop = Loop(self.root, load_config("shopping"))
        with (patch("rsi.loop.controller.inputs", return_value={}),
              patch.object(loop.backend, "_execute", side_effect=AssertionError("禁止启动进程"))):
            output = preview(loop, True)
        self.assertFalse(self.root.exists())
        self.assertEqual(output["status"], "dry-run")
        self.assertEqual(output["best"], 0)
        self.assertEqual(output["round_seed"], 43)
        self.assertEqual(output["config"]["training"]["max_length"], 24576)
        self.assertTrue(output["train_input"].endswith("r001/train/train.jsonl"))

    def test_original_resource_links_preserve_protocol_but_not_changed_inputs(self):
        actual = self.root.parent / "workspace"
        actual.mkdir()
        alias = self.root.parent / "previous"
        alias.symlink_to(actual, target_is_directory=True)
        cfg = load_config("countdown")
        cfg.update(root=str(actual), base=str(actual / "model"),
                   data={k: str(actual / k) for k in cfg["data"]})
        old = dict(cfg, root=str(alias), base=str(alias / "model"),
                   data={k: str(alias / k) for k in cfg["data"]})
        path = self.root / "protocol.json"
        write(path, {"config": old, "inputs": {"hash": "a"}})
        before = path.read_bytes()
        with patch("rsi.loop.controller.inputs", return_value={"hash": "a"}):
            Loop(self.root, cfg).protocol()
            with self.assertRaisesRegex(ValueError, "续跑"):
                Loop(self.root, dict(cfg, base=str(actual / "other"))).protocol()
        with patch("rsi.loop.controller.inputs", return_value={"hash": "b"}):
            with self.assertRaisesRegex(ValueError, "续跑"):
                Loop(self.root, cfg).protocol()
        self.assertEqual(path.read_bytes(), before)

    def test_resume_adapter_through_original_link(self):
        parent = self.root / "previous"
        alias = self.root / "link"
        write(parent / "adapter_config.json", {})
        write(parent / "adapter_model.safetensors", ["weight"])
        alias.symlink_to(parent, target_is_directory=True)
        cfg = load_config("countdown")
        write(self.root / "train/summary.json", dict(data_sha256="dataset"))
        fit = self.root / "fit"
        (fit / "adapter").mkdir(parents=True)
        summary = dict(seed=42, parent=str(parent), base=cfg["base"])
        write(fit / "summary.json", summary)
        self.assertEqual(Backend(cfg).fit(self.root, alias, 42), summary)
        write(fit / "summary.json", dict(summary, parent=None))
        with self.assertRaisesRegex(ValueError, "权重来源"):
            Backend(cfg).fit(self.root, alias, 42)

    def test_probe_defaults_to_best_and_checks_hash(self):
        adapter = adapter_path(self.root, 1)
        write(adapter / "adapter_config.json", {})
        write(adapter / "adapter_model.safetensors", ["example"])
        write(self.root / "state.json", dict(best=1, completed=2, weights=weights(adapter)))
        self.assertEqual(select_version(self.root), (1, adapter, 3))
        self.assertEqual(select_version(self.root, 0), (0, None, 3))
        with self.assertRaises(ValueError):
            select_version(self.root, 4)
        write(adapter / "adapter_model.safetensors", ["changed"])
        with self.assertRaisesRegex(ValueError, "Best"):
            select_version(self.root)

    def test_old_launchers_are_not_reachable_from_server_script(self):
        for args in (["history", "verify"], ["module", "scripts.checks.archive_legacy", "verify"],
                     ["v2", "formal", "revise-retention"], ["controller", "plan"],
                     ["module", "scripts.train.formal_train"], ["module", "scripts.teacher.formal_teacher"]):
            result = subprocess.run(["bash", "scripts/server.sh", *args], cwd=ROOT, capture_output=True)
            self.assertEqual(result.returncode, 2, args)
            self.assertIn(b"loop <scene>", result.stdout + result.stderr)
