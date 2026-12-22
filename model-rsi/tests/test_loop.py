"""用微型假环境跑完整多轮决策。测试不加载真实模型、题目或服务。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsi.loop.controller import Backend, Loop, compare, weights
from rsi.loop.status import status
from rsi.loop.engine import collect
from rsi.loop.files import inputs, load_config, read, write


class DummyTask:
    def __init__(self, config, *, strategy=None):
        self.sampled = []
        self.repaired = []

    @staticmethod
    def validate_reference(task):
        if not task.get("solution"):
            raise ValueError("缺少参考")

    @staticmethod
    def question(task):
        return {"task_id": task["task_id"]}

    def sample(self, task, client):
        assert "solution" not in task and client in ("greedy", "sample")
        key = task["task_id"]
        self.sampled.append((key, client))
        return dict(task_id=key, trajectory_id=str(key), success=key == 0)

    def repair(self, task, trace, client):
        assert client == "greedy"
        key = task["task_id"]
        self.repaired.append(key)
        return dict(task_id=key, source_trajectory_id=str(key), corrected_step=2, supervise_from_step=2,
                    success=key == 1, terminal_correction=True)

    @staticmethod
    def supervision(trace):
        return dict(task_id=trace["task_id"], supervised_actions=1,
                    supervise_from_step=trace.get("supervise_from_step", 1))

    @staticmethod
    def success(trace):
        return trace["success"]

    @staticmethod
    def infrastructure_error(trace):
        return None


class Policy:
    @staticmethod
    def for_repair(seed):
        return "greedy"

    @staticmethod
    def start(seed, train):
        return "sample" if train else "greedy"


class FakeGPU:
    def __init__(self, validation, acceptance):
        self.validation = validation
        self.acceptance = iter(acceptance)
        self.tested = []
        self.parents = []
        self.sample_seeds = []
        self.merged = []

    def collect(self, path, split, seed, adapter):
        version = int(path.parent.name[1:])
        if split == "train":
            self.sample_seeds.append(seed)
            return dict(total=3, counts={"direct": 3}, examples=3, terminal_corrections=0, supervised_actions=3)
        if split == "test":
            self.tested.append(version)
            score = next(self.acceptance)
            write(path / "job.json", dict(split="test", limit=None, weights=weights(adapter),
                                          adapter=str(adapter) if adapter else None))
            write(path / "summary.json", dict(split="test", total=200, correct=list(range(score))))
        else:
            score = self.validation[version]
        return dict(total=200, correct=list(range(score)))

    def fit(self, folder, parent, seed):
        self.parents.append(parent)
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            write(folder / "fit/adapter" / name, [seed])
        return dict(input_rows=3, train_rows=3, steps=1, supervised_tokens=12)

    def merge(self, root, adapter, output):
        self.merged.append(adapter)
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
            write(output / name, {"dummy": True})


class LoopTests(unittest.TestCase):
    def setUp(self):
        # 避免模拟轮次的日志与正式运行混淆。
        self.enterContext(patch("rsi.loop.controller.log"))
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = load_config("countdown")
        self.cfg["adapter"] = f"{__name__}:DummyTask"
        self.cfg["base"] = str(self.root)
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
            write(self.root / name, {})
        for i, split in enumerate(("train", "validation", "test")):
            file = self.root / f"{split}.jsonl"
            rows = [{"task_id": k, "solution": ["ref"]} for k in range(3)] if not i else [{"task_id": i+3}]
            if split == "test":
                rows = [{"task_id": k} for k in range(5, 205)]
            self.cfg["sizes"][split] = len(rows)
            file.write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.cfg["data"][split] = str(file)

    def test_per_task_and_resume(self):
        adapter = DummyTask({})
        path = self.root / "collect"
        result = collect(self.cfg, "train", path, 17, adapter, Policy())
        self.assertEqual(result["counts"], {"direct": 1, "repaired": 1, "failed": 1})
        self.assertEqual(result["terminal_corrections"], 1)
        self.assertEqual(result["initial_accuracy"], 1 / 3)
        self.assertEqual(result["accepted_rate"], 2 / 3)
        self.assertEqual(result["repair_success_rate"], 0.5)
        repaired = read(path / "tasks/00001/result.json")
        self.assertFalse(repaired["initial_success"])
        self.assertTrue(repaired["accepted"])
        data = [json.loads(s) for s in (path / "train.jsonl").read_text().splitlines()]
        self.assertEqual([d["supervise_from_step"] for d in data], [1, 2])
        # 模拟写完分支、尚未发布该题收据时中断。
        (path / "tasks/00001/result.json").unlink()
        self.assertEqual(result, collect(self.cfg, "train", path, 17, adapter, Policy()))
        self.assertEqual(adapter.sampled, [(i, "sample") for i in range(3)])
        self.assertEqual(adapter.repaired, [1, 2])

    def test_eval_never_repairs_and_no_sample_on_infra_error(self):
        adapter = DummyTask({})
        report = collect(self.cfg, "validation", self.root / "eval", 7, adapter, Policy())
        self.assertEqual(report["correct"], [])
        self.assertEqual(adapter.sampled, [(4, "greedy")])
        self.assertFalse(adapter.repaired)
        with patch.object(adapter, "infrastructure_error", return_value="timeout"), self.assertRaises(RuntimeError):
            collect(self.cfg, "train", self.root / "broken", 7, adapter, Policy())
        self.assertFalse((self.root / "broken/summary.json").exists())
        self.assertFalse(adapter.repaired)

    def test_data_overlap_and_protocol(self):
        loop = Loop(self.root, self.cfg)
        loop.register()
        write(Path(self.cfg["data"]["test"]), {"task_id": 4})
        with self.assertRaisesRegex(ValueError, "重复"):
            inputs(self.cfg)
        Path(self.cfg["data"]["test"]).write_text(
            "".join(json.dumps({"task_id": k}) + "\n" for k in range(10, 210)))
        with self.assertRaisesRegex(ValueError, "续跑"):
            loop.register()

    def test_no_reference(self):
        write(Path(self.cfg["data"]["train"]), {"task_id": 1})
        with self.assertRaisesRegex(ValueError, "缺少参考"):
            inputs(self.cfg)

    def test_paired_thresholds(self):
        rules = self.cfg["promotion"]
        best = {"total": 200, "correct": list(range(100))}
        # 净增 4 题，保持 50 题恰好晋级；只保持 49 题不得晋级。
        for start, expected in [(50, True), (51, False)]:
            candidate = dict(total=200, correct=list(range(start, start + 104)))
            self.assertEqual(compare(best, candidate, rules)["promoted"], expected)
        self.assertFalse(compare(best, dict(total=200, correct=list(range(103))), rules)["promoted"])
        self.assertFalse(compare(best, best, dict(rules, min_gain_pp=0))["promoted"])

    def test_rejected_test_returns_to_best_and_accepts_new_version(self):
        gpu = FakeGPU([116, 120, 121, 124], [139, 140])
        loop = Loop(self.root, self.cfg, gpu)
        self.assertEqual(loop.run(1)["status"], "ready")
        self.assertFalse(gpu.merged)
        with self.assertRaisesRegex(ValueError, "验收"):
            loop.merge()
        state = loop.run(None)
        self.assertEqual(state["status"], "accepted")
        self.assertEqual(state["best"], 3)
        self.assertEqual(gpu.tested, [1, 3])
        self.assertEqual(gpu.parents, [None] + [self.root / "r001/fit/adapter"] * 2)
        self.assertEqual(gpu.sample_seeds, [43, 44, 45])
        self.assertEqual(loop.run(1)["completed"], 3)
        self.assertEqual(gpu.merged, [self.root / "r003/fit/adapter"])
        target = self.root / "rsi-final-merged"
        self.assertEqual(state["final_model"], str(target))
        self.assertEqual(read(target / "merge_manifest.json")["source"]["best"], 3)

    def test_merge_retry_preserves_accepted_decision_and_never_resamples(self):
        gpu = FakeGPU([110, 120], [140])
        loop = Loop(self.root, self.cfg, gpu)
        with patch.object(gpu, "merge", side_effect=RuntimeError("disk full")), self.assertRaises(RuntimeError):
            loop.run(1)
        current = status(self.root)
        self.assertEqual((current["status"], current["phase"], current["best"]), ("accepted", "merge", 1))
        self.assertIn("disk full", current["merge_error"])
        self.assertFalse((self.root / "rsi-final-merged").exists())
        decision = self.root / "r001/decision.json"
        before = decision.read_bytes()
        state = loop.merge()
        self.assertNotIn("merge_error", state)
        self.assertEqual(state["phase"], "idle")
        self.assertEqual(loop.merge(), state)
        self.assertEqual(decision.read_bytes(), before)
        self.assertEqual((gpu.sample_seeds, gpu.tested, len(gpu.merged)), ([43], [1], 1))

    def test_accepted_base_does_not_merge_rejected_candidate(self):
        gpu = FakeGPU([125, 110], [150])
        state = Loop(self.root, self.cfg, gpu).run(1)
        self.assertEqual((state["best"], state["final_model"]), (0, self.cfg["base"]))
        self.assertFalse(gpu.merged)
        self.assertFalse((self.root / "rsi-final-merged").exists())

    def test_changed_output_or_adapter_cannot_be_reused(self):
        gpu = FakeGPU([110, 120], [140])
        loop = Loop(self.root, self.cfg, gpu)
        target = Path(loop.run(1)["final_model"])
        write(target / "model.safetensors", {"changed": True})
        with self.assertRaisesRegex(ValueError, "拒绝覆盖"):
            loop.merge()
        self.assertEqual(read(target / "model.safetensors"), {"changed": True})
        write(self.root / "r001/fit/adapter/adapter_model.safetensors", [999])
        with self.assertRaisesRegex(ValueError, "权重"):
            loop.run(1)
        self.assertEqual(len(gpu.merged), 1)

    def test_four_stalls_pause_and_explicit_resume(self):
        gpu = FakeGPU([120] * 5 + [125], [130, 142])
        loop = Loop(self.root, self.cfg, gpu)
        state = loop.run(None)
        self.assertEqual((state["status"], state["completed"], state["stalls"]), ("paused", 4, 4))
        self.assertEqual(gpu.tested, [0])
        self.assertEqual(loop.run(1)["completed"], 4)
        self.assertEqual(loop.run(1, resume_stalled=True)["status"], "accepted")
        self.assertEqual(gpu.tested, [0, 5])

    def test_training_interrupted_does_not_count_as_stall(self):
        gpu = FakeGPU([102, 116], [])
        loop = Loop(self.root, self.cfg, gpu)
        with patch.object(gpu, "fit", side_effect=RuntimeError("test interruption")), self.assertRaises(RuntimeError):
            loop.run(1)
        saved = read(loop.file)
        self.assertEqual((saved["status"], saved["phase"], saved["stalls"]), ("interrupted", "fit", 0))
        self.assertEqual(loop.run(1)["best"], 1)
        self.assertEqual(gpu.sample_seeds, [43, 43])

    def test_do_not_reuse_scores_for_changed_weights(self):
        dest, adapter = self.root / "validation", self.root / "adapter"
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            write(adapter / name, ["old"])
        write(dest / "summary.json", dict(total=1, split="validation", correct=[]))
        backend = Backend(self.cfg)
        backend.collect(dest, "validation", 1, adapter)
        write(adapter / "adapter_model.safetensors", ["new-weights"])
        with self.assertRaisesRegex(ValueError, "续跑"):
            backend.collect(dest, "validation", 1, adapter)
