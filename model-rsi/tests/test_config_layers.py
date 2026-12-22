"""正式配置和已冻结的历史实验必须独立。测试只在临时目录写入。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import yaml

from rsi.loop.__main__ import probe_folder
from rsi.loop.config import DEFAULT, effective_config, load_config, load_experiment
from rsi.loop.files import digest, write
from rsi.loop.repair_study import experiment_path, fit_and_score


class ConfigTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)
        self.path = self.temp / "experiment.yaml"

    def put(self, options):
        self.path.write_text(yaml.safe_dump(options), encoding="utf-8")
        return self.path

    def test_three_epochs_shopping_only(self):
        cfg = load_config("shopping")
        self.assertEqual(cfg["training"]["epochs"], 3)
        self.assertEqual(cfg["direct_success_ratio"], 0.0)
        self.assertEqual(cfg["sampling"]["correction"], "teacher_step")
        self.assertEqual(load_config("countdown")["training"]["epochs"], 1)
        old = dict(cfg, training=dict(cfg["training"], epochs=1), sampling={"temperature": 0.6,
                                                                         "correction": "reference_prefix"})
        self.assertEqual(effective_config(old)["training"]["epochs"], 1)

    def test_experiment_cli_and_teacher_override(self):
        path = self.put(dict(scene="shopping", series="test-20", teacher={"concurrency": 3},
                             direct_success_ratio=0.2, training={"epochs": 2}))
        cfg, name = load_experiment("shopping", path, direct_success_ratio=0.0)
        self.assertEqual((name, cfg["direct_success_ratio"]), ("test-20", 0.0))
        self.assertEqual(cfg["teacher"]["concurrency"], 3)
        self.assertIn("model", cfg["teacher"])
        self.assertEqual(cfg["training"]["epochs"], 2)
        self.assertEqual(load_config("shopping", path)["direct_success_ratio"], 0.2)

    def test_explicit_resource_paths_use_only_scene_and_experiment(self):
        shared = self.temp / "shared"
        override = self.put(dict(scene="shopping", root=str(shared), base=str(self.temp / "model"),
                                 data={"train": str(self.temp / "tasks.jsonl")}))
        cfg = load_config("shopping", override)
        self.assertEqual(cfg["source"], str(shared / "src"))
        self.assertEqual(cfg["base"], str(self.temp / "model"))
        self.assertEqual(cfg["data"]["train"], str(self.temp / "tasks.jsonl"))
        self.assertEqual(cfg["data"]["test"], str(shared / "data/evaluation/tasks.jsonl"))
        for bad in ({"base": None}, {"data": {"test": ""}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                load_config("shopping", self.put(dict(scene="shopping", **bad)))

    def test_scene_overrides_common_and_uses_its_own_teacher_file(self):
        common = yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))
        scene = yaml.safe_load((DEFAULT.parent / common["scenes"]["shopping"]).read_text(encoding="utf-8"))
        teacher = dict(load_config("shopping")["teacher"], concurrency=5)
        (self.temp / "model.yaml").write_text(yaml.safe_dump(teacher), encoding="utf-8")
        scene.update(teacher="model.yaml", direct_success_ratio=0.25)
        common.update(scenes={"shopping": scene}, direct_success_ratio=0.8)
        cfg = load_config("shopping", self.put(common))
        self.assertEqual(cfg["teacher"], teacher)
        self.assertEqual(cfg["direct_success_ratio"], 0.25)

    def test_unknown_options_invalid_ratio_and_wrong_scene_fail_early(self):
        for changes in [dict(scene="countdown"), dict(direct_sucess_ratio=0.3),
                        dict(teacher={"concurency": 2}), dict(teacher={"concurrency": 0}),
                        dict(training={"epoch": 5}), dict(direct_success_ratio=True),
                        dict(promotion={"unknown": 1}), dict(sampling={"correction": "reference_prefix"})]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                load_config("shopping", self.put({"scene": "shopping", **changes}))

    def test_explicit_zero_and_omitted_use_the_same_original(self):
        root = self.temp / "old"
        self.assertEqual(experiment_path(root), experiment_path(root, ratio=0.0))
        self.assertEqual(experiment_path(root, ratio=0.2)[0], self.temp / "old-direct-0p2")
        named, ratio = experiment_path(root, "mixed", 0.2)
        write(named / "protocol.json", dict(source=str(root), direct_success_ratio=ratio))
        self.assertEqual(experiment_path(root, "mixed"), (named, ratio))
        with self.assertRaisesRegex(ValueError, "冻结"):
            experiment_path(root, "mixed", 0.1)
        with self.assertRaises(ValueError):
            experiment_path(root, "../other", 0.1)

    def test_complete_cache_skips_fit_and_scoring(self):
        root = self.temp / "old"
        write(root / "train/train.jsonl", {"task_id": 8})
        write(root / "train/summary.json", dict(examples=1, counts={"repaired": 1},
              data_sha256=digest(root / "train/train.jsonl")))
        write(root / "report.json", dict(phase="complete", samples=1, epochs=3, weights={"model": "A"}))
        backend = Mock()
        with patch("rsi.loop.repair_study.weights", return_value={"model": "A"}):
            fit_and_score(root, root, {"training": {"epochs": 3}}, 42, backend)
        self.assertFalse(backend.mock_calls)
        self.assertFalse((root / "status.json").exists())
        write(root / "train/train.jsonl", {"task_id": 9})
        with self.assertRaisesRegex(ValueError, "摘要"):
            fit_and_score(root, root, {"training": {"epochs": 3}}, 42, backend)

    def test_resume_probe_requires_an_existing_job(self):
        dest = probe_folder(self.temp)
        with self.assertRaises(ValueError):
            probe_folder(self.temp, dest.name)
        write(dest / "job.json", {"limit": 2})
        self.assertEqual(probe_folder(self.temp, dest.name), dest)
        with self.assertRaises(ValueError):
            probe_folder(self.temp, "sample-other/../" + dest.name)
