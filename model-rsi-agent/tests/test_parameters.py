"""验证默认值、参数覆盖和旧实验恢复，测试不启动模型或网络请求。"""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsi.loop.config import DEFAULT, ROOT, load_experiment
from rsi.loop.controller import Loop
from rsi.loop.files import inputs, read, write
from rsi_agent.__main__ import cli, take_teacher_key
from rsi_agent.defaults import SKILL, runtime_settings, skill_defaults
from rsi_agent.parameters import resolve_config
from rsi_agent.session import Session
from rsi_agent.teacher import LEGACY_ENDPOINT


class TestParameters(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "series"
        self.config = Path(tmp.name) / "experiment.yaml"

    def test_preview_matches_upstream(self):
        upstream = load_experiment("shopping")[0]
        upstream["root"] = str((ROOT / upstream["root"]).resolve())
        upstream["teacher"].update(LEGACY_ENDPOINT)
        self.assertEqual(resolve_config(self.root, DEFAULT), upstream)
        # 换机器后资源可能不在上游默认目录，训练和评测参数仍要完全一致。
        preview = resolve_config(self.root)
        for key in ("root", "base", "source", "data"):
            preview.pop(key)
            upstream.pop(key)
        self.assertEqual(preview, upstream)
        self.assertFalse(self.root.exists())

    def test_skill_and_preview_paths_are_absolute(self):
        for cfg in (skill_defaults(), resolve_config(self.root)):
            for value in (cfg["root"], cfg["source"], cfg["base"], *cfg["data"].values()):
                self.assertTrue(Path(value).is_absolute(), value)

    def test_absolute_output_follows_series_for_preview_and_resume(self):
        options = ["--output-dir", str(self.root.parent), "--series", self.root.name]
        with patch("sys.argv", ["agent", "params", *options]):
            preview = cli()
        self.assertEqual(preview["series_dir"], str(self.root))
        self.assertFalse(self.root.exists())
        # 用正常登记流程生成协议和状态，跳过外部模型与题单读取。
        with patch("rsi.loop.controller.inputs", return_value={}):
            Loop(self.root, preview["config"]).register()
        with patch("sys.argv", ["agent", "status", *options]):
            self.assertTrue(cli()["registered"])
        with patch("sys.argv", ["agent", "params", *options]):
            self.assertTrue(cli()["frozen"])
        with patch("sys.argv", ["agent", "status", "--output-dir", str(self.root.parent / "other"),
                                "--series", self.root.name]):
            self.assertFalse(cli()["registered"])

    def test_reject_relative_cli_paths(self):
        for args in (["--output-dir", "runs"], ["--config", "trial.yaml"],
                     ["--set", "root=../project"], ["--set", "base=weights"],
                     ["--set", "data.train=train.jsonl"], ["--set", "source=src"]):
            with self.subTest(args=args), patch("sys.argv", ["agent", "params", *args]):
                with self.assertRaisesRegex(ValueError, "绝对路径"):
                    cli()

    def test_legacy_protocol_is_not_rewritten(self):
        old = load_experiment("shopping")[0]
        protocol = self.root / "protocol.json"
        write(protocol, {"config": old, "inputs": {}})
        before = protocol.read_bytes()
        self.assertEqual(resolve_config(self.root), old)
        self.assertEqual(resolve_config(self.root, DEFAULT), old)
        self.assertEqual(resolve_config(self.root, overrides=[f"root={(ROOT / old['root']).resolve()}"]), old)
        self.assertEqual(protocol.read_bytes(), before)

    def test_skill_defaults_do_not_change_parameter_types(self):
        defaults = skill_defaults()
        defaults["sampling"]["temperature"] = 1
        defaults["direct_success_ratio"] = 0
        defaults["environment"]["context_window"] = None
        defaults["training"]["target_modules"] = None
        cfg = resolve_config(self.root, defaults=defaults, overrides=[
            "sampling.temperature=0.7", "direct_success_ratio=20%", "environment.context_window=24576",
        ])
        self.assertEqual(cfg["sampling"]["temperature"], 0.7)
        self.assertEqual(cfg["direct_success_ratio"], 0.2)
        # 冻结协议中已有的小数、整数和列表不受当前默认值写法影响。
        frozen = resolve_config(self.root)
        write(self.root / "protocol.json", {"config": frozen, "inputs": {}})
        self.assertEqual(resolve_config(self.root, defaults=defaults), frozen)

    def test_cli_reuses_experiment_for_series_and_config(self):
        self.config.write_text("scene: shopping\nseries: snapshot\nseed: 17\n", encoding="utf-8")
        args = ["agent", "params", "--output-dir", str(self.root.parent), "--config", str(self.config)]
        with patch("sys.argv", args), patch("rsi_agent.parameters._read") as reread:
            preview = cli()
        reread.assert_not_called()
        self.assertEqual(preview["series"], "snapshot")
        self.assertEqual(preview["config"]["seed"], 17)

    def test_legacy_ratio_uses_the_same_overrides(self):
        args = ["agent", "params", "--output-dir", str(self.root.parent), "--set", "training.epochs=2"]
        legacy = ["--direct-success-ratio", "20%"]
        current = ["--set", "direct_success_ratio=20%"]
        with patch("sys.argv", args + legacy):
            cfg = cli()["config"]
        self.assertEqual((cfg["direct_success_ratio"], cfg["training"]["epochs"]), (0.2, 2))
        with patch("sys.argv", args + current):
            self.assertEqual(cli()["config"], cfg)
        with patch("sys.argv", args + legacy + current), self.assertRaisesRegex(ValueError, "重复参数"):
            cli()

    def test_all_defaults_have_inline_comments(self):
        body = SKILL.read_text(encoding="utf-8").split("# model-rsi-defaults\n")[1].split("```")[0]
        for line in body.splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                self.assertIn(" #", line, line)

    def test_reject_inline_secret_before_preview(self):
        path = self.root.parent / "SKILL.md"
        for field in ("api_key", "teacher:\n  api_key", "DEEPSEEK_API_KEY"):
            path.write_text("```yaml\n# model-rsi-defaults\nscene: shopping\n" +
                            field + ": secret-placeholder\n```\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "api_key_env") as error:
                skill_defaults(path)
            self.assertNotIn("secret-placeholder", str(error.exception))

    def test_runtime_defaults_and_cli_overrides(self):
        defaults = skill_defaults()
        defaults["runtime"].update(series="trial", output_dir=str(self.root), rounds=3, teacher_call_limit=4)
        with patch("rsi_agent.__main__.skill_defaults", return_value=defaults):
            with patch("sys.argv", ["agent", "params"]):
                result = cli()
            self.assertEqual(result["series_dir"], str(self.root / "trial"))
            self.assertEqual(result["runtime"]["target_completed"], 3)
            self.assertEqual(result["runtime"]["effective_calls"], 0)
            self.assertNotIn("runtime", result["config"])
            self.assertFalse(self.root.exists())
            write(self.root / "other/state.json", {"completed": 2})
            with patch("sys.argv", ["agent", "params", "--series", "other", "--rounds", "5",
                                    "--allow-calls", "9", "--set", "training.epochs=2"]):
                result = cli()
            self.assertEqual(result["runtime"]["target_completed"], 7)
            self.assertEqual(result["runtime"]["effective_calls"], 4)
            self.assertEqual(result["config"]["training"]["epochs"], 2)

    def test_invalid_runtime(self):
        for name, value in (("rounds", 0), ("teacher_call_limit", -1), ("teacher_call_limit", True),
                            ("output_dir", "relative"), ("api_key", "forbidden")):
            defaults = skill_defaults()
            defaults["runtime"][name] = value
            with self.subTest(name=name), self.assertRaises(ValueError):
                runtime_settings(defaults)
        with patch("sys.argv", ["agent", "params", "--rounds", "0"]), self.assertRaises(ValueError):
            cli()

    def test_custom_teacher_and_secret_isolation(self):
        overrides = ["teacher.provider=openai_compatible", "teacher.base_url=http://127.0.0.1:8000/v1",
                     "teacher.api_key_env=SHOP_API_KEY", "teacher.model=shop-teacher"]
        with patch.dict(os.environ, {"SHOP_API_KEY": "mock-value", "DEEPSEEK_API_KEY": "old-value"}):
            cfg = resolve_config(self.root, overrides=overrides)
            self.assertEqual(take_teacher_key(cfg["teacher"]), "mock-value")
            self.assertNotIn("SHOP_API_KEY", os.environ)
            self.assertNotIn("DEEPSEEK_API_KEY", os.environ)
            self.assertNotIn("mock-value", json.dumps(cfg))
        write(self.root / "protocol.json", {"config": cfg, "inputs": {}})
        self.assertEqual(resolve_config(self.root), cfg)
        with self.assertRaisesRegex(ValueError, "冻结"):
            resolve_config(self.root, overrides=["teacher.base_url=http://localhost:9333/v1"])

    def test_read_only_marked_skill_block(self):
        path = self.root.parent / "SKILL.md"
        block = "```yaml\n# model-rsi-defaults\nscene: shopping\nseed: 42\n```\n"
        path.write_text("---\nname: demo\n---\n~~~yaml\nseed: 88\n~~~\n" + block, encoding="utf-8")
        self.assertEqual(skill_defaults(path), {"seed": 42})
        for invalid in ("", block + block, block[:-4], block.replace("shopping", "other")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                path.write_text(invalid, encoding="utf-8")
                skill_defaults(path)

    def test_typed_overrides_take_precedence_over_yaml(self):
        self.config.write_text(
            "scene: shopping\nseed: 11\ntraining: {epochs: 5, lora_rank: 8}\ndirect_success_ratio: 0.1\n",
            encoding="utf-8")
        cfg = resolve_config(self.root, self.config, [
            "seed=12", "training.epochs=2", "training.learning_rate=1e-5", "direct_success_ratio=20%",
            "promotion.min_retention=80%", "teacher.thinking=disabled", "training.gradient_checkpointing=false",
            "training.betas=[0.9,0.97]", "environment.max_steps=40",
        ])
        training = cfg["training"]
        self.assertEqual((cfg["seed"], training["epochs"], training["lora_rank"]), (12, 2, 8))
        self.assertEqual(training["learning_rate"], 1e-5)
        self.assertIs(training["gradient_checkpointing"], False)
        self.assertEqual(training["betas"], [0.9, 0.97])
        self.assertEqual((cfg["direct_success_ratio"], cfg["promotion"]["min_retention"]), (0.2, 0.8))
        self.assertEqual((cfg["teacher"]["thinking"], cfg["environment"]["max_steps"]), ("disabled", 40))
        self.assertFalse(self.root.exists())

    def test_resource_paths_use_the_final_root(self):
        assets = self.root.parent / "external resources"
        model = self.root.parent / "independent model"
        train = self.root.parent / "training.jsonl"
        cfg = resolve_config(self.root, overrides=[
            f"base={model}", f"data.train={train}", f"root={assets}",
        ])
        self.assertEqual(Path(cfg["root"]), assets)
        self.assertEqual(Path(cfg["base"]), model)
        self.assertEqual(Path(cfg["source"]), assets / "src")
        self.assertEqual(Path(cfg["data"]["train"]), train)
        self.assertEqual(Path(cfg["data"]["validation"]), assets / "data/sft/validation.jsonl")
        self.assertEqual(Path(cfg["data"]["test"]), assets / "data/evaluation/tasks.jsonl")
        self.assertEqual(Path(resolve_config(self.root, overrides=[f"root={assets}"])["base"]),
                         assets / "outputs/models/sft-merged")
        self.assertFalse(assets.exists())
        self.assertFalse(self.root.exists())

    def test_original_registry_and_parameter_groups(self):
        settings = resolve_config(self.root, DEFAULT, [
            "sampling.temperature=0.7", "sampling.top_p=95%", "teacher.concurrency=6",
            "promotion.min_gain_pp=1.5", "promotion.submit=65%", "promotion.accept=75%",
            "training.nodes=2", "training.gpus_per_node=2", "training.target_modules=null",
            "environment.base_url=http://localhost:5701", "sizes.train=400",
        ])
        self.assertEqual(settings["sampling"]["top_p"], 0.95)
        self.assertEqual(settings["promotion"]["min_gain_pp"], 1.5)
        self.assertEqual(settings["training"]["nodes"], 2)
        self.assertIn("q_proj", settings["training"]["target_modules"])
        self.assertEqual(settings["environment"]["base_url"], "http://localhost:5701")
        self.assertEqual(settings["sizes"]["train"], 400)
        self.assertEqual(settings["teacher"]["concurrency"], 6)

    def test_reject_bad_or_untrusted_parameters(self):
        for params in (
            ["unknown=1"], ["training.epoch=2"], ["seed=1", "seed=2"], ["training.epochs"],
            ["allow_calls=1"], ["teacher.api_key=forbidden"], ["teacher.thinking=maybe"],
            ["training.epochs=true"], ["training.epochs=1.5"], ["training.gradient_checkpointing=1"],
            ["training.learning_rate=-1"], ["sampling.temperature=true"],
            ["direct_success_ratio=100%"], ["promotion.min_retention=101%"], ["environment.max_steps=0"],
            ["training.global_batch=7", "training.gpus_per_node=2"],
            ["environment.context_window=512"], ["environment.observation_token_budget=12"],
        ):
            with self.subTest(params=params), self.assertRaises(ValueError):
                resolve_config(self.root, overrides=params)
        self.config.write_text("scene: shopping\nteacher: {api_key: forbidden}\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            resolve_config(self.root, self.config)
        self.assertFalse(self.root.exists())

    def test_registered_series_uses_frozen_configuration(self):
        self.config.write_text("scene: shopping\nseed: 7\n", encoding="utf-8")
        frozen = resolve_config(self.root, self.config, ["training.epochs=2"])
        protocol = self.root / "protocol.json"
        write(protocol, {"config": frozen, "inputs": {}})
        original = protocol.read_bytes()
        # 实验文件事后被编辑，不影响无参数恢复，也不能改变已登记的系列。
        self.config.write_text("scene: shopping\nseed: 8\n", encoding="utf-8")
        self.assertEqual(resolve_config(self.root), frozen)
        self.assertEqual(resolve_config(self.root, overrides=["training.epochs=2"]), frozen)
        with self.assertRaises(ValueError):
            resolve_config(self.root, self.config, ["training.epochs=2"])
        with self.assertRaises(ValueError):
            resolve_config(self.root, overrides=["training.epochs=4"])
        self.assertEqual(protocol.read_bytes(), original)

    def test_verified_inputs_are_reused_only_while_unchanged(self):
        cfg = resolve_config(self.root)
        base = self.root.parent / "base"
        cfg["base"] = str(base)
        for name in ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"):
            write(base / name, {})
        for i, split in enumerate(("train", "validation", "test")):
            path = self.root.parent / f"{split}.jsonl"
            write(path, {"task_id": i})
            cfg["data"][split], cfg["sizes"][split] = str(path), 1

        adapter = self.enterContext(patch("rsi.loop.files.make_adapter"))
        verify = self.enterContext(patch("rsi.loop.controller.inputs", wraps=inputs))
        dispatch = self.enterContext(patch.object(Session, "_step", return_value={}))
        session = Session(self.root, cfg)
        session.execute("call", name="evaluate_best")
        self.assertEqual(verify.call_count, 1)
        journal = self.root / "r001/agent.json"
        original = read(journal)
        for split, name in enumerate(("train", "validation", "test")):
            path = Path(cfg["data"][name])
            write(path, {"task_id": 9})
            with self.subTest(split=name), self.assertRaises(ValueError):
                session.execute("call", name="sample")
            write(path, {"task_id": split})
        optional = base / "processor_config.json"
        write(optional, {})
        with self.assertRaises(ValueError):
            session.execute("call", name="sample")
        optional.unlink()
        self.assertEqual(read(journal), original)
        dispatch.assert_called_once()
        verify.reset_mock()
        adapter.reset_mock()
        Session(self.root, cfg).execute("call", name="sample")
        verify.assert_not_called()
        adapter.assert_called_once_with(cfg)
        write(base / "config.json", {"changed": True})
        with self.assertRaises(ValueError):
            session.execute("call", name="get_trajectories")
        verify.assert_called_once()
